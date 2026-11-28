#!/usr/bin/env bash
# ==============================================================================
# lakeFS server launcher (local KV + local blockstore under .lakefs/server/)
# ==============================================================================
# First start: generates an encryption secret, sets up the admin user with the
# credentials from LAKEFS_ACCESS_KEY_ID / LAKEFS_SECRET_ACCESS_KEY (defaults
# match lakefs_versioning.py / .lakectl.yaml), and creates the repository.
# ==============================================================================
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "${PROJECT_DIR}"

LAKEFS_BIN="${LAKEFS_BIN:-$(command -v lakefs || echo "${HOME}/.local/bin/lakefs")}"
CONFIG="${PROJECT_DIR}/lakefs_server.yaml"
STATE_DIR="${PROJECT_DIR}/.lakefs/server"
ENDPOINT="${LAKEFS_ENDPOINT:-http://127.0.0.1:8020/api/v1}"
ACCESS_KEY="${LAKEFS_ACCESS_KEY_ID:-AKIAIOSFOLQUICKSTART}"
SECRET_KEY="${LAKEFS_SECRET_ACCESS_KEY:-wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY}"

if [ ! -x "${LAKEFS_BIN}" ]; then
  echo "lakeFS binary not found. Install: brew install lakefs  (or https://docs.lakefs.io/)"; exit 1
fi

mkdir -p "${STATE_DIR}"
if [ ! -f "${STATE_DIR}/secret" ]; then
  (umask 077; openssl rand -hex 32 > "${STATE_DIR}/secret")
fi
export LAKEFS_AUTH_ENCRYPT_SECRET_KEY="$(cat "${STATE_DIR}/secret")"

if [ ! -f "${STATE_DIR}/.setup_done" ]; then
  echo "Initializing lakeFS (admin user + credentials)..."
  "${LAKEFS_BIN}" setup --config "${CONFIG}" --user-name admin \
    --access-key-id "${ACCESS_KEY}" --secret-access-key "${SECRET_KEY}" > /dev/null
  touch "${STATE_DIR}/.setup_done"
fi

echo "================================================================================"
echo "lakeFS server:  ${ENDPOINT%/api/v1}   (UI login: access key ${ACCESS_KEY})"
echo "data:           ${STATE_DIR}"
echo "================================================================================"
exec "${LAKEFS_BIN}" run --config "${CONFIG}"
