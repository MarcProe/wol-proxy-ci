# Tests for wol-proxy
# Unit tests (no network): WOL packet, model-list parsing, model matching, env config.
# Integration tests: real aiohttp backend stub + real proxy handlers on localhost;
# WOL is intercepted via monkeypatched send_wol so no broadcast leaves the host.

import asyncio
import json
import os
import socket
import sys
from pathlib import Path
from unittest import mock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ---------------------------------------------------------------------------
# Helpers: fresh module import with a given env
# ---------------------------------------------------------------------------

def import_proxy(env: dict):
    """(Re)import wol_proxy with a controlled environment."""
    for k in list(os.environ):
        if k.startswith(("LISTEN_", "BACKEND_", "MODELS_", "TARGET_", "WOL_",
                         "BOOT_", "LOAD_", "POLL_", "REQUEST_", "CACHE_", "LOG_")):
            os.environ.pop(k, None)
    os.environ.update(env)
    import importlib
    import wol_proxy
    importlib.reload(wol_proxy)
    return wol_proxy


BASE_ENV = {
    "BACKEND_URL": "http://127.0.0.1:59999",  # nothing there by default
    "TARGET_MAC": "bc:bf:2e:71:9a:1b",
    "WOL_BROADCAST": "127.255.255.255",
    "WOL_PORT": "9",
    "WOL_BIND_IP": "",
    "BOOT_TIMEOUT_S": "3",
    "LOAD_TIMEOUT_S": "3",
    "POLL_INTERVAL_S": "0.05",
    "REQUEST_TIMEOUT_S": "10",
    "LOAD_ENABLED": "false",
    "LOAD_ENDPOINT": "/api/inference/load",
    "LOAD_BODY_TEMPLATE": '{"model_path":"{model}","max_seq_length":0}',
    "MODELS_CACHE_FILE": "",
    "CACHE_REFRESH_S": "0",
    "LISTEN_PORT": "18888",
    "LOG_LEVEL": "WARNING",
}


# ---------------------------------------------------------------------------
# Unit: WOL magic packet
# ---------------------------------------------------------------------------

def test_send_wol_builds_correct_magic_packet():
    wp = import_proxy(BASE_ENV)
    captured = {}

    class FakeSock:
        def setsockopt(self, *a): pass
        def bind(self, addr): captured["bind"] = addr
        def sendto(self, data, addr): captured["data"] = data; captured["addr"] = addr
        def close(self): pass

    with mock.patch.object(socket, "socket", return_value=FakeSock()):
        wp.send_wol("bc:bf:2e:71:9a:1b", broadcast="10.5.5.255", port=9, bind_ip="10.5.5.216")
    assert captured["addr"] == ("10.5.5.255", 9)
    assert captured["bind"] == ("10.5.5.216", 0)
    data = captured["data"]
    assert len(data) == 102
    assert data[:6] == b"\xff" * 6
    assert data[6:] == bytes.fromhex("bcbf2e719a1b") * 16


def test_send_wol_rejects_bad_mac():
    wp = import_proxy(BASE_ENV)
    with pytest.raises(ValueError):
        wp.send_wol("not-a-mac")


# ---------------------------------------------------------------------------
# Unit: model list parsing / matching
# ---------------------------------------------------------------------------

def test_extract_model_ids_openai_and_ollama_shapes():
    wp = import_proxy(BASE_ENV)
    openai = {"object": "list", "data": [{"id": "unsloth/Qwen3-GGUF:Q4_K_M"}, {"id": "llama3"}]}
    ollama = {"models": [{"name": "qwen3:latest"}, {"model": "llama3"}]}
    assert wp._extract_model_ids(openai) == ["unsloth/Qwen3-GGUF:Q4_K_M", "llama3"]
    assert wp._extract_model_ids(ollama) == ["qwen3:latest", "llama3"]
    assert wp._extract_model_ids({}) == []
    assert wp._extract_model_ids(None) == []


def test_model_is_listed_matches_quant_suffix_and_repo():
    wp = import_proxy(BASE_ENV)
    payload = {"object": "list", "data": [{"id": "unsloth/Qwen3-8B-GGUF:UD-Q4_K_XL"}]}
    assert wp.model_is_listed(payload, "unsloth/Qwen3-8B-GGUF:UD-Q4_K_XL")
    assert wp.model_is_listed(payload, "unsloth/Qwen3-8B-GGUF")          # repo match
    assert not wp.model_is_listed(payload, "unsloth/Other-GGUF")
    assert not wp.model_is_listed({"data": []}, "anything")


# ---------------------------------------------------------------------------
# Unit: config from env
# ---------------------------------------------------------------------------

def test_backend_url_required():
    env = dict(BASE_ENV)
    env.pop("BACKEND_URL")
    with pytest.raises(SystemExit):
        import_proxy(env)


def test_auth_header_parsed():
    env = dict(BASE_ENV)
    env["BACKEND_AUTH_HEADER"] = "Authorization: Bearer sk-test-123"
    wp = import_proxy(env)
    assert wp.BACKEND_HEADERS == {"Authorization": "Bearer sk-test-123"}


def test_bare_api_key_gets_bearer_prefix():
    # Unsloth expects "Authorization: Bearer sk-unsloth-..." — a bare key in
    # .env must be wrapped automatically (regression: models list came back
    # 401/empty because the raw key was sent without the Bearer scheme).
    env = dict(BASE_ENV)
    env["BACKEND_AUTH_HEADER"] = "sk-unsloth-abcdef0123456789"
    wp = import_proxy(env)
    assert wp.BACKEND_HEADERS == {"Authorization": "Bearer sk-unsloth-abcdef0123456789"}


def test_backend_host_port_parsing():
    wp = import_proxy(BASE_ENV)
    assert wp._backend_host_port() == ("127.0.0.1", 59999)
    env = dict(BASE_ENV); env["BACKEND_URL"] = "http://100.115.242.86:8888"
    wp2 = import_proxy(env)
    assert wp2._backend_host_port() == ("100.115.242.86", 8888)


def test_backend_port_open_false_when_nothing_listens():
    wp = import_proxy(BASE_ENV)  # 127.0.0.1:59999 closed
    assert wp.backend_port_open(timeout=0.5) is False


# ---------------------------------------------------------------------------
# Integration: fake backend + proxy app
# ---------------------------------------------------------------------------

class FakeBackend:
    """Minimal OpenAI-ish backend: /v1/models, /api/inference/load, /v1/chat/completions (SSE)."""

    def __init__(self):
        self.model_list = {"object": "list", "data": []}
        self.loaded: list[str] = []
        self.load_calls: list[dict] = []
        self.chat_calls = 0

    async def handle_models(self, req):
        return web.json_response(self.model_list)

    async def load(self, req):
        body = await req.json()
        self.load_calls.append(body)
        model = body.get("model_path") or body.get("model")
        self.loaded.append(model)
        self.model_list = {"object": "list", "data": [{"id": m} for m in self.loaded]}
        return web.json_response({"status": "loaded", "model": model})

    async def chat(self, req):
        self.chat_calls += 1
        await req.json()
        if not self.loaded:
            return web.json_response({"error": {"message": "No model loaded."}}, status=400)
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await resp.prepare(req)
        for chunk in ({"choices": [{"delta": {"content": "Hel"}}]},
                      {"choices": [{"delta": {"content": "lo"}}]}):
            await resp.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp

    async def root(self, req):
        return web.json_response({"ok": True})

    def app(self):
        app = web.Application()
        app.router.add_get("/v1/models", self.handle_models)
        app.router.add_post("/api/inference/load", self.load)
        app.router.add_post("/v1/chat/completions", self.chat)
        app.router.add_get("/", self.root)
        return app


def build_proxy_app(wp) -> web.Application:
    app = web.Application()
    app.on_startup.append(wp.on_startup)
    app.on_cleanup.append(wp.on_cleanup)
    app.router.add_get("/healthz", wp.health)
    app.router.add_route("*", "/{path:.*}", wp.proxy_request)
    return app


async def start_backend(backend: FakeBackend):
    server = TestServer(backend.app())
    client = TestClient(server)
    await client.start_server()
    return client, server.port


async def start_proxy(wp) -> TestClient:
    client = TestClient(TestServer(build_proxy_app(wp)))
    await client.start_server()
    return client


@pytest.mark.asyncio
async def test_models_served_from_backend_and_cached_when_backend_down(monkeypatch):
    wp = import_proxy(BASE_ENV)
    backend = FakeBackend()
    backend.model_list = {"object": "list", "data": [{"id": "unsloth/Qwen3-GGUF:Q4_K_M"}]}
    bc, port = await start_backend(backend)
    wp.BACKEND_URL = f"http://127.0.0.1:{port}"
    monkeypatch.setattr(wp, "_backend_host_port", lambda: ("127.0.0.1", port))
    monkeypatch.setattr(wp, "backend_port_open", lambda timeout=2.0: True)
    client = await start_proxy(wp)
    try:
        r = await client.get("/v1/models")
        assert r.status == 200
        assert (await r.json())["data"][0]["id"] == "unsloth/Qwen3-GGUF:Q4_K_M"
        # backend down -> cache still served
        await bc.close()
        monkeypatch.setattr(wp, "backend_port_open", lambda timeout=2.0: False)
        r = await client.get("/v1/models")
        assert r.status == 200
        assert (await r.json())["data"][0]["id"] == "unsloth/Qwen3-GGUF:Q4_K_M"
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_inference_triggers_wol_then_load_then_streams(monkeypatch):
    env = dict(BASE_ENV)
    env["LOAD_ENABLED"] = "true"
    env["LOAD_TIMEOUT_S"] = "10"
    env["BOOT_TIMEOUT_S"] = "10"
    wp = import_proxy(env)

    backend = FakeBackend()
    bc, port = await start_backend(backend)
    wp.BACKEND_URL = f"http://127.0.0.1:{port}"
    monkeypatch.setattr(wp, "_backend_host_port", lambda: ("127.0.0.1", port))

    wol_calls: list[str] = []
    monkeypatch.setattr(wp, "send_wol", lambda mac: wol_calls.append(mac))

    state = {"up": False}
    monkeypatch.setattr(wp, "backend_port_open", lambda timeout=2.0: state["up"])

    async def wake_soon():
        await asyncio.sleep(0.3)
        state["up"] = True  # WOL "worked"
    asyncio.get_running_loop().create_task(wake_soon())

    client = await start_proxy(wp)
    try:
        r = await client.post("/v1/chat/completions",
                              json={"model": "unsloth/Qwen3-GGUF:Q4_K_M",
                                    "messages": [{"role": "user", "content": "hi"}]})
        assert r.status == 200
        text = await r.text()
        assert "Hel" in text and "lo" in text and "[DONE]" in text
        assert wol_calls and wol_calls[0] == "bc:bf:2e:71:9a:1b"
        assert backend.load_calls and backend.load_calls[0]["model_path"] == "unsloth/Qwen3-GGUF:Q4_K_M"
        assert backend.chat_calls == 1
    finally:
        await client.close()
        await bc.close()


@pytest.mark.asyncio
async def test_inference_when_backend_up_skips_wol_and_load_if_model_loaded(monkeypatch):
    env = dict(BASE_ENV)
    env["LOAD_ENABLED"] = "true"
    wp = import_proxy(env)

    backend = FakeBackend()
    backend.loaded = ["unsloth/Qwen3-GGUF:Q4_K_M"]
    backend.model_list = {"object": "list", "data": [{"id": "unsloth/Qwen3-GGUF:Q4_K_M"}]}
    bc, port = await start_backend(backend)
    wp.BACKEND_URL = f"http://127.0.0.1:{port}"
    monkeypatch.setattr(wp, "_backend_host_port", lambda: ("127.0.0.1", port))
    monkeypatch.setattr(wp, "backend_port_open", lambda timeout=2.0: True)

    wol_calls: list[str] = []
    monkeypatch.setattr(wp, "send_wol", lambda mac: wol_calls.append(mac))

    client = await start_proxy(wp)
    try:
        r = await client.post("/v1/chat/completions",
                              json={"model": "unsloth/Qwen3-GGUF:Q4_K_M", "messages": []})
        assert r.status == 200
        assert wol_calls == []
        assert backend.load_calls == []  # already loaded -> no explicit load
        assert backend.chat_calls == 1
    finally:
        await client.close()
        await bc.close()


@pytest.mark.asyncio
async def test_boot_timeout_returns_504(monkeypatch):
    env = dict(BASE_ENV)
    env["BOOT_TIMEOUT_S"] = "0.5"
    env["POLL_INTERVAL_S"] = "0.05"
    env["WOL_INTERVAL_S"] = "0.1"
    wp = import_proxy(env)
    monkeypatch.setattr(wp, "backend_port_open", lambda timeout=2.0: False)
    monkeypatch.setattr(wp, "send_wol", lambda mac: None)

    client = await start_proxy(wp)
    try:
        r = await client.post("/v1/chat/completions", json={"model": "x", "messages": []})
        assert r.status == 504
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_healthz(monkeypatch):
    wp = import_proxy(BASE_ENV)
    monkeypatch.setattr(wp, "backend_port_open", lambda timeout=2.0: False)
    client = await start_proxy(wp)
    try:
        r = await client.get("/healthz")
        assert r.status == 200
        data = await r.json()
        assert data["ok"] is True and data["backend_up"] is False
        assert data["wol_target"] == "bc:bf:2e:71:9a:1b"
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_plain_passthrough_of_non_inference_get():
    wp = import_proxy(BASE_ENV)
    backend = FakeBackend()
    bc, port = await start_backend(backend)
    wp.BACKEND_URL = f"http://127.0.0.1:{port}"
    client = await start_proxy(wp)
    try:
        r = await client.get("/")
        assert r.status == 200
        assert (await r.json())["ok"] is True
    finally:
        await client.close()
        await bc.close()
