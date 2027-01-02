#!/bin/bash
set -e

PORT=${PORT:-8090}
DEBUG_MODE=${DEBUG_MODE:-false}
UVICORN_TIMEOUT_GRACEFUL_SHUTDOWN=${UVICORN_TIMEOUT_GRACEFUL_SHUTDOWN:-5}

# Runtime auth misconfiguration is surfaced in the Ragtime admin UI instead of
# blocking startup. Guarded routes reject all requests until a token is set.
if [ "$DEBUG_MODE" != "true" ] && [ -z "${RUNTIME_AUTH_TOKEN:-}" ] && [ -z "${RUNTIME_MANAGER_AUTH_TOKEN:-}" ]; then
	echo "WARNING: RUNTIME_AUTH_TOKEN is not set. All runtime API requests will be rejected until it is configured (generate with: openssl rand -base64 32)." >&2
fi

if [ "$DEBUG_MODE" = "true" ]; then
	python3 - "$PORT" <<'PY'
import socket
import sys

port = sys.argv[1]
if not port.isascii() or not port.isdecimal() or not 1 <= int(port) <= 65535:
    sys.exit("Invalid development listener port")
try:
    with socket.socket() as listener:
        listener.bind(("0.0.0.0", int(port)))
except OSError as error:
    sys.exit(f"Development listener port {port} unavailable: {error}")
PY
	UVICORN_CMD=(
		uvicorn runtime.main:app
		--host 0.0.0.0
		--port "$PORT"
		--reload
		--timeout-graceful-shutdown "$UVICORN_TIMEOUT_GRACEFUL_SHUTDOWN"
		--reload-dir /runtime/runtime
		--reload-exclude "runtime/**/__pycache__/*"
	)
	exec "${UVICORN_CMD[@]}"
fi

exec uvicorn runtime.main:app --host 0.0.0.0 --port "$PORT"
