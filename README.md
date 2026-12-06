# wol-proxy
Generic WOL wake-on-demand proxy for OpenAI-compatible backends (Ollama, Unsloth, llama.cpp). Caches /v1/models; on inference requests sends a WOL magic packet from the same L2 segment, waits for the backend, optionally loads the requested model, then streams through. Config via .env.
