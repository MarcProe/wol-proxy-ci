#!/usr/bin/env bash
# wol-proxy setup helper (run as root on the deployment host, e.g. proxmox)
set -euo pipefail

TARGET_DIR="${TARGET_DIR:-/opt/wol-proxy}"
VENV="$TARGET_DIR/.venv"

echo "==> installing to $TARGET_DIR"
mkdir -p "$TARGET_DIR" /var/lib/wol-proxy
cp -r wol_proxy.py requirements.txt .env.example "$TARGET_DIR/"
[ -f "$TARGET_DIR/.env" ] || cp "$TARGET_DIR/.env.example" "$TARGET_DIR/.env"

python3 -m venv "$VENV"
"$VENV/bin/pip" install -q -r "$TARGET_DIR/requirements.txt"

cp wol-proxy.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable wol-proxy

echo "==> done. Now edit $TARGET_DIR/.env (BACKEND_URL, TARGET_MAC, WOL_BIND_IP, ...),"
echo "    then: systemctl start wol-proxy   |   check: curl http://localhost:18888/healthz"
