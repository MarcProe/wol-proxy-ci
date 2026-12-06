# wol-proxy
# SPDX-License-Identifier: MIT
"""
wol-proxy — generic Wake-on-LAN wake-on-demand reverse proxy for
OpenAI-compatible LLM backends (Ollama, Unsloth Studio, llama.cpp, vLLM).

Behavior:
  * GET <models_path>            -> served from cache if backend is down
  * POST inference paths         -> ensure backend is up (WOL if needed),
                                    optionally load the requested model,
                                    then forward (SSE streaming supported)
  * everything else              -> plain reverse proxy

Configuration: exclusively via environment variables / .env (see .env.example).
No backend-specific code: model listing, load endpoint and load body are
configurable, response shapes /v1/models (OpenAI) and /api/tags (Ollama) are
both understood.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import socket
import time
from pathlib import Path
from typing import Any, Optional

from aiohttp import ClientSession, ClientTimeout, TCPConnector, web
from dotenv import load_dotenv

load_dotenv()

log = logging.getLogger("wol-proxy")

# ---------------------------------------------------------------------------
# Config (env only)
# ---------------------------------------------------------------------------

LISTEN_HOST = os.getenv("LISTEN_HOST", "0.0.0.0")
LISTEN_PORT = int(os.getenv("LISTEN_PORT", "18888"))

BACKEND_URL = os.getenv("BACKEND_URL", "").rstrip("/")
if not BACKEND_URL:
    raise SystemExit("BACKEND_URL must be set (see .env.example)")

_auth = os.getenv("BACKEND_AUTH_HEADER", "").strip()
BACKEND_HEADERS: dict[str, str] = {}
if _auth:
    if ":" in _auth:
        # full header form, e.g. "Authorization: Bearer sk-unsloth-..."
        k, v = _auth.split(":", 1)
        BACKEND_HEADERS[k.strip()] = v.strip()
    else:
        # bare key: Unsloth expects "Authorization: Bearer <key>"
        BACKEND_HEADERS["Authorization"] = "Bearer " + _auth

MODELS_PATH = os.getenv("MODELS_PATH", "/v1/models")

TARGET_MAC = os.getenv("TARGET_MAC", "").strip().lower()
WOL_BROADCAST = os.getenv("WOL_BROADCAST", "255.255.255.255")
WOL_PORT = int(os.getenv("WOL_PORT", "9"))
WOL_BIND_IP = os.getenv("WOL_BIND_IP", "").strip() or None
WOL_INTERVAL_S = float(os.getenv("WOL_INTERVAL_S", "5"))

BOOT_TIMEOUT_S = float(os.getenv("BOOT_TIMEOUT_S", "300"))
LOAD_TIMEOUT_S = float(os.getenv("LOAD_TIMEOUT_S", "600"))
POLL_INTERVAL_S = float(os.getenv("POLL_INTERVAL_S", "2"))
REQUEST_TIMEOUT_S = float(os.getenv("REQUEST_TIMEOUT_S", "900"))

LOAD_ENABLED = os.getenv("LOAD_ENABLED", "false").lower() in ("1", "true", "yes")
LOAD_ENDPOINT = os.getenv("LOAD_ENDPOINT", "/api/inference/load")
LOAD_BODY_TEMPLATE = os.getenv("LOAD_BODY_TEMPLATE", '{"model_path":"{model}","max_seq_length":0}')

MODELS_CACHE_FILE = os.getenv("MODELS_CACHE_FILE", "").strip()
CACHE_REFRESH_S = float(os.getenv("CACHE_REFRESH_S", "60"))

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

# Paths that trigger wake/load logic (everything under /v1/ except models,
# plus common non-OpenAI inference paths). Everything else is proxied plainly.
INFERENCE_PREFIXES = ("/v1/", "/api/generate", "/api/chat", "/api/show", "/generate")
MODELS_PATHS = {MODELS_PATH, "/api/tags"}

# ---------------------------------------------------------------------------
# WOL
# ---------------------------------------------------------------------------

def send_wol(mac: str, broadcast: str = WOL_BROADCAST, port: int = WOL_PORT,
             bind_ip: Optional[str] = WOL_BIND_IP) -> None:
    """Send a Wake-on-LAN magic packet (102 bytes) as UDP broadcast."""
    if not re.fullmatch(r"([0-9a-f]{2}[:-]?){5}[0-9a-f]{2}", mac):
        raise ValueError(f"invalid MAC: {mac!r}")
    mac_bytes = bytes.fromhex(mac.replace(":", "").replace("-", ""))
    magic = b"\xff" * 6 + mac_bytes * 16
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        if bind_ip:
            s.bind((bind_ip, 0))  # send from the correct LAN interface
        s.sendto(magic, (broadcast, port))
    finally:
        s.close()
    log.info("WOL magic packet sent -> %s (%s:%d, bind=%s)", mac, broadcast, port, bind_ip or "auto")

# ---------------------------------------------------------------------------
# Backend reachability
# ---------------------------------------------------------------------------

def _backend_host_port() -> tuple[str, int]:
    m = re.match(r"https?://([^:/]+)(?::(\d+))?", BACKEND_URL)
    if not m:
        raise SystemExit(f"cannot parse BACKEND_URL={BACKEND_URL!r}")
    return m.group(1), int(m.group(2) or (443 if BACKEND_URL.startswith("https") else 80))


def backend_port_open(timeout: float = 2.0) -> bool:
    host, port = _backend_host_port()
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False

# ---------------------------------------------------------------------------
# Models list + cache
# ---------------------------------------------------------------------------

_models_cache: Optional[dict[str, Any]] = None  # raw backend JSON
_models_cache_lock = asyncio.Lock()
_last_cache_refresh = 0.0


def _extract_model_ids(payload: Any) -> list[str]:
    """Understand OpenAI ({'data':[{'id':..}]}) and Ollama ({'models':[{'name':..}]})."""
    ids: list[str] = []
    if isinstance(payload, dict):
        if isinstance(payload.get("data"), list):
            ids += [str(m.get("id")) for m in payload["data"] if isinstance(m, dict) and m.get("id")]
        if isinstance(payload.get("models"), list):
            ids += [str(m.get("name") or m.get("model")) for m in payload["models"]
                    if isinstance(m, dict) and (m.get("name") or m.get("model"))]
    return ids


async def fetch_models(session: ClientSession) -> Optional[dict[str, Any]]:
    try:
        async with session.get(BACKEND_URL + MODELS_PATH, headers=BACKEND_HEADERS,
                               timeout=ClientTimeout(total=10)) as r:
            if r.status == 200:
                return await r.json(content_type=None)
            else:
                body = (await r.text())[:200]
                log.warning("fetch_models: backend %s -> HTTP %s: %s",
                            MODELS_PATH, r.status, body)
    except Exception as e:
        log.debug("fetch_models failed: %s", e)
    return None


async def get_cached_models(session: ClientSession) -> dict[str, Any]:
    """Return cached models payload; refresh from backend if it is up."""
    global _models_cache, _last_cache_refresh
    async with _models_cache_lock:
        now = time.monotonic()
        if _models_cache is None and MODELS_CACHE_FILE and Path(MODELS_CACHE_FILE).exists():
            try:
                _models_cache = json.loads(Path(MODELS_CACHE_FILE).read_text())
            except Exception:
                pass
        if backend_port_open() and now - _last_cache_refresh > CACHE_REFRESH_S:
            payload = await fetch_models(session)
            if payload is not None:
                _models_cache = payload
                _last_cache_refresh = now
                if MODELS_CACHE_FILE:
                    try:
                        Path(MODELS_CACHE_FILE).parent.mkdir(parents=True, exist_ok=True)
                        Path(MODELS_CACHE_FILE).write_text(json.dumps(payload))
                    except Exception as e:
                        log.warning("could not write cache file: %s", e)
        if _models_cache is not None:
            return _models_cache
        # never been reachable: empty list (Open WebUI shows "no models" but stays up)
        return {"object": "list", "data": []}


def model_is_listed(payload: dict[str, Any], model: str) -> bool:
    ids = _extract_model_ids(payload)
    if not ids:
        return False
    # exact match or repo match ignoring quant suffix (repo:Q4_K_M vs repo)
    base = model.split(":")[0]
    return model in ids or any(i == model or i.split(":")[0] == base for i in ids)

# ---------------------------------------------------------------------------
# Wake + wait + load
# ---------------------------------------------------------------------------

_wake_lock = asyncio.Lock()  # one wake sequence at a time


async def ensure_backend_up(session: ClientSession) -> None:
    """Send WOL if the backend port is closed and wait until it answers."""
    if backend_port_open():
        return
    async with _wake_lock:
        if backend_port_open():
            return
        if not TARGET_MAC:
            raise web.HTTPServiceUnavailable(text="backend down and TARGET_MAC not configured")
        deadline = time.monotonic() + BOOT_TIMEOUT_S
        while time.monotonic() < deadline:
            try:
                send_wol(TARGET_MAC)
            except Exception as e:
                log.error("WOL send failed: %s", e)
            for _ in range(int(WOL_INTERVAL_S / POLL_INTERVAL_S) or 1):
                await asyncio.sleep(POLL_INTERVAL_S)
                if backend_port_open():
                    log.info("backend is up after WOL")
                    return
        raise web.HTTPGatewayTimeout(text=f"backend did not come up within {BOOT_TIMEOUT_S:.0f}s after WOL")


async def ensure_model_loaded(session: ClientSession, model: str) -> None:
    """If LOAD_ENABLED: make sure `model` is listed; if not, call load endpoint."""
    payload = await get_cached_models(session)
    if model_is_listed(payload, model):
        return
    if not LOAD_ENABLED:
        # let the backend answer (it may auto-load or return a meaningful error)
        log.info("model %r not listed and LOAD_ENABLED=false -> forwarding anyway", model)
        return
    body = LOAD_BODY_TEMPLATE.replace("{model}", model)
    log.info("requesting explicit load of %r via %s", model, LOAD_ENDPOINT)
    try:
        async with session.post(BACKEND_URL + LOAD_ENDPOINT, data=body.encode(),
                                headers={"Content-Type": "application/json", **BACKEND_HEADERS},
                                timeout=ClientTimeout(total=REQUEST_TIMEOUT_S)) as r:
            if r.status not in (200, 201, 202):
                log.warning("load endpoint returned %s: %s", r.status, (await r.text())[:300])
    except Exception as e:
        log.warning("load request failed (continuing, backend may still load): %s", e)
    deadline = time.monotonic() + LOAD_TIMEOUT_S
    while time.monotonic() < deadline:
        await asyncio.sleep(POLL_INTERVAL_S)
        payload = await fetch_models(session)
        if payload is not None:
            async with _models_cache_lock:
                _models_cache = payload
            if model_is_listed(payload, model):
                log.info("model %r is loaded", model)
                return
    raise web.HTTPGatewayTimeout(text=f"model {model!r} not loaded within {LOAD_TIMEOUT_S:.0f}s")

# ---------------------------------------------------------------------------
# Proxy handlers
# ---------------------------------------------------------------------------

HOP_BY_HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
              "te", "trailer", "transfer-encoding", "upgrade", "host", "content-length"}

SESSION_KEY = web.AppKey("session", ClientSession)


async def proxy_request(request: web.Request) -> web.StreamResponse:
    session: ClientSession = request.app[SESSION_KEY]
    path = request.path
    is_models = path in MODELS_PATHS or path.rstrip("/") in MODELS_PATHS
    is_inference = (not is_models) and any(path.startswith(p) for p in INFERENCE_PREFIXES) \
        and request.method == "POST"

    if is_models:
        payload = await get_cached_models(session)
        return web.json_response(payload)

    if is_inference:
        await ensure_backend_up(session)
        try:
            body = await request.json()
        except Exception:
            body = {}
        model = str(body.get("model", "")) if isinstance(body, dict) else ""
        if model:
            await ensure_model_loaded(session, model)

    # forward everything (incl. inference) to the backend
    url = BACKEND_URL + path + ("?" + request.query_string if request.query_string else "")
    headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP_BY_HOP}
    headers.update(BACKEND_HEADERS)
    data = await request.read()
    timeout = ClientTimeout(total=REQUEST_TIMEOUT_S, sock_read=REQUEST_TIMEOUT_S)
    try:
        resp = await session.request(request.method, url, headers=headers, data=data,
                                     timeout=timeout, allow_redirects=False)
    except asyncio.TimeoutError:
        raise web.HTTPGatewayTimeout(text="backend request timed out")
    except Exception as e:
        log.error("backend request failed: %s", e)
        raise web.HTTPBadGateway(text=f"backend unreachable: {e}")

    out_headers = {k: v for k, v in resp.headers.items() if k.lower() not in HOP_BY_HOP}
    out = web.StreamResponse(status=resp.status, headers=out_headers)
    await out.prepare(request)
    async for chunk in resp.content.iter_any():
        await out.write(chunk)
    await out.write_eof()
    return out


async def health(request: web.Request) -> web.Response:
    up = backend_port_open()
    return web.json_response({
        "ok": True,
        "backend": BACKEND_URL,
        "backend_up": up,
        "wol_target": TARGET_MAC or None,
        "load_enabled": LOAD_ENABLED,
        "models_cached": _models_cache is not None,
    })


async def on_startup(app: web.Application) -> None:
    connector = TCPConnector(limit=100, ssl=False)
    app[SESSION_KEY] = ClientSession(connector=connector)


async def on_cleanup(app: web.Application) -> None:
    await app[SESSION_KEY].close()


def main() -> None:
    app = web.Application()
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_get("/healthz", health)
    app.router.add_route("*", "/{path:.*}", proxy_request)
    log.info("wol-proxy listening on %s:%d -> %s (models=%s, load=%s%s)",
             LISTEN_HOST, LISTEN_PORT, BACKEND_URL, MODELS_PATH, LOAD_ENABLED, LOAD_ENDPOINT)
    web.run_app(app, host=LISTEN_HOST, port=LISTEN_PORT, print=None)


if __name__ == "__main__":
    main()
