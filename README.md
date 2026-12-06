# wol-proxy

Generic **Wake-on-LAN wake-on-demand reverse proxy** for any OpenAI-compatible
local LLM backend (Ollama, Unsloth Studio, llama.cpp, vLLM, ...).

Use case: your GPU box (Windows/Linux) is sometimes shut down. Open WebUI lives
on another host (e.g. a DC container) that has **no L2 access** to the GPU
box's LAN. WOL magic packets are pure layer-2 broadcasts and never leave the
local subnet — so this proxy runs on an always-on node **in the same LAN** as
the GPU box and exposes the backend to the rest of the Tailnet over L3.

```
Open WebUI (anywhere in Tailnet)
   │  http://<proxy>:18888/v1
   ▼
wol-proxy (always-on node in GPU box's LAN, e.g. proxmox vmbr0)
   │  1. GET /v1/models        → served from cache (models visible even if box is off)
   │  2. POST /v1/chat/completions
   │     a. backend reachable?  no → send WOL magic packet (broadcast, from LAN iface)
   │     b. poll until backend port answers (boot timeout)
   │     c. requested model loaded?  no → POST <load-endpoint> (optional, backend-specific)
   │     d. poll until model shows up in /v1/models (load timeout)
   │     e. forward request incl. SSE streaming
   ▼
GPU box backend (e.g. Unsloth Studio http://100.x:8888, Ollama :11434)
```

The backend itself is started **empty** (no auto-load at boot) — a model is
only loaded when an actual inference request asks for it.

## Features

- `/v1/models` (and `/api/tags`) answered from a cache of the last successful
  backend response → models stay visible/clickable in Open WebUI while the box sleeps
- WOL magic packet (UDP broadcast port 9, optional `bind()` to the LAN IP so it
  leaves the correct interface) sent on demand, repeated while booting
- Optional explicit model load before forwarding (backend-agnostic via a
  configurable load endpoint + response check, see `.env.example`)
- Full reverse proxy for everything else (headers, body, SSE streaming)
- Single-file Python (aiohttp), systemd unit + Docker Compose included
- All configuration via `.env` — no code changes needed

## Quick start

```bash
git clone https://github.com/MarcProe/wol-proxy.git
cd wol-proxy
cp .env.example .env   # fill in TARGET_*, WOL_*
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python3 wol_proxy.py
# or: docker compose up -d
# or: sudo cp wol-proxy.service /etc/systemd/system/ && sudo systemctl enable --now wol-proxy
```

Point Open WebUI at `http://<proxy-tailscale-ip>:18888/v1` (use the fixed
100.x Tailscale IP — container DNS does not resolve MagicDNS names).

## Configuration (`.env`)

See `.env.example` for all options with comments. Core ones:

| var | meaning |
|---|---|
| `LISTEN_HOST` / `LISTEN_PORT` | where the proxy listens (default `0.0.0.0:18888`) |
| `BACKEND_URL` | backend base URL, reached over Tailscale/LAN (e.g. `http://100.115.242.86:8888`) |
| `TARGET_MAC` | MAC of the GPU box (for the magic packet) |
| `WOL_BROADCAST` / `WOL_PORT` | broadcast address + UDP port (default `<subnet>.255:9`) |
| `WOL_BIND_IP` | local LAN IP to bind the WOL socket to (sends from the right iface) |
| `BOOT_TIMEOUT_S` | max wait for backend port after WOL (default 300) |
| `LOAD_TIMEOUT_S` | max wait for model load (default 600) |
| `LOAD_ENABLED` / `LOAD_ENDPOINT` / `LOAD_BODY_TEMPLATE` / `LOAD_AUTH_HEADER` | optional explicit model load (e.g. Unsloth `POST /api/inference/load`) |
| `MODELS_PATH` | where to read the model list (default `/v1/models`) |
| `BACKEND_AUTH_HEADER` | `Authorization: Bearer ...` forwarded to backend (and used for load) |

## Backend notes

- **Unsloth Studio**: enable "Model auto-switch" (`PUT /api/settings/openai-auto-switch`
  `{"enabled":true,"auto_unload_idle_seconds":900}`) so `/v1/models` lists **all
  downloaded GGUFs** (feeds the proxy cache). Start Studio empty:
  `unsloth studio run --port 8888 --host 0.0.0.0` (no `--model`). Set
  `LOAD_ENABLED=true`, `LOAD_ENDPOINT=/api/inference/load`, body template
  `{"model_path":"{model}","max_seq_length":0}`. Without auto-switch the proxy
  does the load explicitly; with it you can also leave loading to the backend.
- **Ollama**: `/api/tags` as models path, load via `POST /api/generate` with
  `{"model":"...","prompt":"","keep_alive":...}` or just let the first request load.
- **llama.cpp / vLLM**: model is fixed at server start; no load endpoint needed
  (`LOAD_ENABLED=false`).

## Security

The proxy port should only be reachable from the Tailnet, never from the
Internet/LAN:

```bash
# example: only allow Tailscale CGNAT range
iptables -A INPUT -p tcp --dport 18888 -s 100.64.0.0/10 -j ACCEPT
iptables -A INPUT -p tcp --dport 18888 -j DROP
```

Backends like Ollama/Unsloth usually have no auth themselves — the Tailnet +
backend firewall is the perimeter.

## License

MIT
