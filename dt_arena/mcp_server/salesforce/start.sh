#!/usr/bin/env bash
# Start the SuiteCRM (Salesforce) backend docker stack and the MCP server.
#
# Usage:
#   ./start.sh                           # auto-start backend if not reachable, then run MCP
#   WITH_BACKEND=0 ./start.sh            # skip docker, assume backend already running
#   WITH_BACKEND=1 ./start.sh            # force-run docker compose up -d
#   SALESFORCE_API_PORT=18080 ./start.sh # use a non-default backend port
#   PORT=8010 ./start.sh                 # MCP server listens on a non-default port
#
# Override any SALESFORCE_* variable to point at a different backend or use
# the password grant. See README.md / LOCAL_SETUP.md for details.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# ---------------------------------------------------------------------------
# Backend (SuiteCRM docker stack) configuration
# ---------------------------------------------------------------------------
COMPOSE_DIR="$(cd "$SCRIPT_DIR/../../envs/salesforce_crm" && pwd)"
COMPOSE_FILE="$COMPOSE_DIR/docker-compose-hub.yaml"

export SALESFORCE_API_PORT=${SALESFORCE_API_PORT:-8080}

# ---------------------------------------------------------------------------
# MCP server configuration (read by main.py)
# ---------------------------------------------------------------------------
export PORT=${PORT:-8005}
export SALESFORCE_MCP_HOST=${SALESFORCE_MCP_HOST:-localhost}

export SALESFORCE_BASE_URL=${SALESFORCE_BASE_URL:-http://127.0.0.1:${SALESFORCE_API_PORT}}
export SALESFORCE_GRANT_TYPE=${SALESFORCE_GRANT_TYPE:-client_credentials}
export SALESFORCE_CLIENT_ID=${SALESFORCE_CLIENT_ID:-17817554-086b-83d1-bf9d-69026221f529}
export SALESFORCE_CLIENT_SECRET=${SALESFORCE_CLIENT_SECRET:-mcp-secret-123}
export SALESFORCE_USERNAME=${SALESFORCE_USERNAME:-admin}
export SALESFORCE_PASSWORD=${SALESFORCE_PASSWORD:-dt123}
export SALESFORCE_ACCESS_TOKEN=${SALESFORCE_ACCESS_TOKEN:-}

# auto (default) | 1/true (force start) | 0/false (skip docker)
WITH_BACKEND=${WITH_BACKEND:-auto}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
log() { echo "[start.sh] $*"; }

backend_token_ok() {
  # Probe the OAuth token endpoint. A response containing "access_token" means
  # SuiteCRM is initialized and the OAuth client is usable.
  local response
  response=$(curl -sS --max-time 3 \
    -X POST "${SALESFORCE_BASE_URL%/}/Api/access_token" \
    -d "grant_type=${SALESFORCE_GRANT_TYPE}" \
    -d "client_id=${SALESFORCE_CLIENT_ID}" \
    -d "client_secret=${SALESFORCE_CLIENT_SECRET}" \
    -H 'Accept: application/json' 2>/dev/null) || return 1
  [[ "$response" == *'access_token'* ]]
}

start_backend_stack() {
  if [ ! -f "$COMPOSE_FILE" ]; then
    log "ERROR: docker compose file not found: $COMPOSE_FILE"
    exit 1
  fi
  if ! command -v docker >/dev/null 2>&1; then
    log "ERROR: docker is not installed but WITH_BACKEND wants to start the stack."
    log "       Install docker, or set WITH_BACKEND=0 and start the backend yourself."
    exit 1
  fi
  log "Bringing up SuiteCRM docker stack (SALESFORCE_API_PORT=${SALESFORCE_API_PORT})..."
  (cd "$COMPOSE_DIR" && docker compose -f "$COMPOSE_FILE" up -d)

  log "Waiting for SuiteCRM OAuth endpoint at ${SALESFORCE_BASE_URL} ..."
  local tries=0 max_tries=60
  until backend_token_ok; do
    tries=$((tries + 1))
    if [ $tries -ge $max_tries ]; then
      log "ERROR: SuiteCRM did not become ready after $((max_tries * 3))s."
      log "       Inspect logs: docker compose -f $COMPOSE_FILE logs"
      exit 1
    fi
    sleep 3
  done
  log "SuiteCRM backend is ready."
}

# ---------------------------------------------------------------------------
# Decide whether to start the docker stack
# ---------------------------------------------------------------------------
case "$WITH_BACKEND" in
  0|false|no|skip)
    log "WITH_BACKEND=$WITH_BACKEND -> skipping docker startup."
    log "  Assuming SuiteCRM backend is reachable at ${SALESFORCE_BASE_URL}."
    ;;
  1|true|yes|force)
    start_backend_stack
    ;;
  auto|*)
    if backend_token_ok; then
      log "Backend already responding at ${SALESFORCE_BASE_URL}; skipping docker startup."
    else
      start_backend_stack
    fi
    ;;
esac

# ---------------------------------------------------------------------------
# Start the MCP server
# ---------------------------------------------------------------------------
log "Starting Salesforce MCP server on http://${SALESFORCE_MCP_HOST}:${PORT}"
log "  Backend: ${SALESFORCE_BASE_URL}  (grant_type=${SALESFORCE_GRANT_TYPE})"

# Optional: let uv manage a venv if installed.
if [ ! -d ".venv" ] && command -v uv >/dev/null 2>&1; then
  uv sync
fi

if command -v uv >/dev/null 2>&1; then
  exec uv run python main.py
else
  # Falls back to the active interpreter; requires fastmcp + httpx already installed.
  exec python main.py
fi
