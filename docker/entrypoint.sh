#!/bin/bash
# ====================================
# Ragtime RAG API Entrypoint
# ====================================

set -e

# Set Logger prefix
LOG_PREFIX="ragtime.entrypoint"

# Source functions helper
if [ -f "/docker-scripts/functions.sh" ]; then
    source "/docker-scripts/functions.sh"
elif [ -f "./docker/scripts/functions.sh" ]; then
    source "./docker/scripts/functions.sh"
fi

PORT=${PORT:-8000}
API_PORT=${API_PORT:-8001}
DEBUG_MODE=${DEBUG_MODE:-false}
ENABLE_HTTPS=${ENABLE_HTTPS:-false}
INDEX_DATA_PATH=${INDEX_DATA_PATH:-/data}
UVICORN_TIMEOUT_GRACEFUL_SHUTDOWN=${UVICORN_TIMEOUT_GRACEFUL_SHUTDOWN:-5}

# Claude Code CLI state (login) lives in CLAUDE_CONFIG_DIR. Keep it private;
# failure is non-fatal so startup continues without a persisted login.
if [ -n "$CLAUDE_CONFIG_DIR" ]; then
    if ! mkdir -p "$CLAUDE_CONFIG_DIR" || ! chmod 700 "$CLAUDE_CONFIG_DIR"; then
        log "WARNING" "Could not prepare CLAUDE_CONFIG_DIR=$CLAUDE_CONFIG_DIR; Claude Code login may not persist."
    fi
fi

if [ -z "$PYTHON_BIN" ]; then
    if [ -x "/opt/venv/bin/python" ]; then
        PYTHON_BIN="/opt/venv/bin/python"
    else
        PYTHON_BIN="$(command -v python3 || command -v python)"
    fi
fi

# CPU baseline preflight.
#
# NumPy 2.x and other wheels in the default ("main") image are built with the
# x86_64-v2 baseline (SSE3 + SSSE3 + SSE4.1 + SSE4.2 + POPCNT). On hosts that
# lack any of those flags, `import numpy` aborts deep in the FastAPI startup
# and the operator sees an opaque traceback. Detect the mismatch up front and
# fail fast with an actionable message pointing at the `legacy` image tag.
cpu_baseline_preflight() {
    # Only meaningful on x86_64 Linux hosts that expose /proc/cpuinfo flags.
    local arch
    arch="$(uname -m 2>/dev/null || echo unknown)"
    if [ "$arch" != "x86_64" ] && [ "$arch" != "amd64" ]; then
        return 0
    fi
    local cpuinfo="${RAGTIME_CPUINFO_PATH:-/proc/cpuinfo}"
    if [ ! -r "$cpuinfo" ]; then
        return 0
    fi

    local flags
    flags="$(awk -F': ' '/^flags[[:space:]]*:/ {print $2; exit}' "$cpuinfo" 2>/dev/null || true)"
    if [ -z "$flags" ]; then
        return 0
    fi

    # Linux reports SSE3 as `pni` in /proc/cpuinfo; SSE4.1/SSE4.2 use `sse4_1`/`sse4_2`.
    local required="pni ssse3 sse4_1 sse4_2 popcnt"
    local missing=""
    local flag
    for flag in $required; do
        case " $flags " in
            *" $flag "*) ;;
            *) missing="${missing}${missing:+ }${flag}" ;;
        esac
    done

    if [ -z "$missing" ]; then
        return 0
    fi

    local is_legacy="${RAGTIME_LEGACY_CPU:-0}"
    if [ "$is_legacy" = "1" ]; then
        # Legacy build ships numpy<2 wheels with SSE2 baseline; still warn so
        # operators know they are on the legacy path.
        log "WARNING" "Host CPU is missing X86_V2 features (${missing}); running legacy CPU build."
        return 0
    fi

    log "ERROR" "Host CPU is missing X86_V2 features required by this image: ${missing}"
    echo ""
    echo "This image is built with the x86_64-v2 baseline (NumPy 2.x and other"
    echo "wheels require SSE3, SSSE3, SSE4.1, SSE4.2, and POPCNT). Your host"
    echo "CPU does not advertise these flags, so the API will crash during"
    echo "startup with 'NumPy was built with baseline optimizations (X86_V2)'."
    echo "(On Linux, SSE3 is reported as the 'pni' CPU flag.)"
    echo ""
    echo "Use the legacy image instead, e.g. in docker-compose.yml:"
    echo "  image: hub.docker.visnovsky.us/library/ragtime:legacy"
    echo "or for a branch build: ragtime:legacy-<branch>"
    echo ""
    echo "If you must run an unsupported configuration, set"
    echo "RAGTIME_SKIP_CPU_PREFLIGHT=1 (not recommended; startup will still"
    echo "abort once NumPy is imported)."
    if [ "${RAGTIME_SKIP_CPU_PREFLIGHT:-0}" = "1" ]; then
        log "WARNING" "RAGTIME_SKIP_CPU_PREFLIGHT=1 set; continuing despite incompatible CPU."
        return 0
    fi
    exit 1
}

cpu_baseline_preflight

if [ "$DEBUG_MODE" = "true" ]; then
    log "WARNING" "Running in DEBUG mode"
    python3 - "$PORT" "$API_PORT" "${RAGTIME_DEV_VITE_PORT:-$API_PORT}" "${RAGTIME_DEV_PUBLIC_PORT:-$API_PORT}" <<'PY'
import socket
import sys

ports = sys.argv[1:]
if any(not port.isascii() or not port.isdecimal() or not 1 <= int(port) <= 65535 for port in ports):
    sys.exit("Invalid development listener port")
if int(ports[0]) == int(ports[1]):
    sys.exit("Development listener ports must be distinct")
if int(ports[1]) != int(ports[2]):
    sys.exit("Development Vite health port must match API_PORT")
for port in ports[:2]:
    try:
        with socket.socket() as listener:
            listener.bind(("0.0.0.0", int(port)))
    except OSError as error:
        sys.exit(f"Development listener port {port} unavailable: {error}")
PY
fi

# Security check: Require API_KEY in production
if [ "$DEBUG_MODE" != "true" ] && [ -z "$API_KEY" ]; then
    log "ERROR" "API_KEY must be set."
    echo ""
    echo "The OpenAI-compatible API endpoint requires authentication to prevent"
    echo "unauthorized access to your LLM (which may incur costs) and tools."
    echo ""
    echo "Generate a secure key with: openssl rand -base64 32"
    echo "Add to your .env file: API_KEY=<your-key>"
    exit 1
fi

# Runtime auth misconfiguration (missing/legacy RUNTIME_AUTH_TOKEN) is
# surfaced as an admin security warning in the UI instead of blocking startup.
if [ "$DEBUG_MODE" != "true" ] && [ -z "${RUNTIME_AUTH_TOKEN:-}" ] && [ -z "${RUNTIME_MANAGER_AUTH_TOKEN:-}" ]; then
    log "WARN" "RUNTIME_AUTH_TOKEN is not set. User Space runtime features will be unavailable until it is configured (generate with: openssl rand -base64 32)."
fi

# HTTPS setup: Generate self-signed certificate if needed
SSL_CERT_FILE=${SSL_CERT_FILE:-$INDEX_DATA_PATH/ssl/server.crt}
SSL_KEY_FILE=${SSL_KEY_FILE:-$INDEX_DATA_PATH/ssl/server.key}

if [ "$ENABLE_HTTPS" = "true" ]; then
    log "INFO" "HTTPS enabled"

    # Check if certificates exist, generate if not
    if [ ! -f "$SSL_CERT_FILE" ] || [ ! -f "$SSL_KEY_FILE" ]; then
        log "INFO" "Generating self-signed SSL certificate..."
        mkdir -p "$(dirname "$SSL_CERT_FILE")"

        HOSTNAME=$(hostname)
        openssl req -x509 -newkey rsa:4096 \
            -keyout "$SSL_KEY_FILE" \
            -out "$SSL_CERT_FILE" \
            -days 365 \
            -nodes \
            -subj "/CN=$HOSTNAME/O=Ragtime/OU=Self-Signed" \
            -addext "subjectAltName=DNS:localhost,DNS:$HOSTNAME,IP:127.0.0.1" \
            2>/dev/null

        log "INFO" "Self-signed certificate generated: $SSL_CERT_FILE"
        log "WARNING" "Browsers will show security warnings for self-signed certificates."
        echo "For production, use a reverse proxy with proper SSL certificates."
    else
        log "INFO" "Using existing SSL certificate: $SSL_CERT_FILE"
    fi

    # Auto-enable SESSION_COOKIE_SECURE when using HTTPS
    export SESSION_COOKIE_SECURE=true
    echo ""
fi

# Generate Prisma client and run migrations
cd /ragtime
if [ "$DEBUG_MODE" = "true" ]; then
    "$PYTHON_BIN" -m prisma generate || {
        log "ERROR" "Prisma client generation failed"
        exit 1
    }
    # Dev mode: use migrations (same as production) to preserve pgvector columns
    # Note: We can't use "db push" because it drops vector columns not in Prisma schema
    if [ -n "$DATABASE_URL" ]; then
        "$PYTHON_BIN" -m prisma migrate deploy || {
            log "ERROR" "Migration failed; refusing to start"
            exit 1
        }
    fi
else
    # Production mode: apply migrations safely
    if [ -n "$DATABASE_URL" ]; then
        log "INFO" "Applying database migrations..."
        "$PYTHON_BIN" -m prisma migrate deploy 2>&1 || {
            log "ERROR" "Migration failed; refusing to start with a potentially incompatible database schema"
            exit 1
        }
    fi
fi

# Apply pgvector optimizations (autovacuum, probes, etc.)
if [ -x "/docker-scripts/init-pgvector.sh" ]; then
    /docker-scripts/init-pgvector.sh 2>&1 || {
        log "WARNING" "pgvector optimization script failed (non-fatal)"
    }
fi

# Determine protocol based on HTTPS setting
if [ "$ENABLE_HTTPS" = "true" ]; then
    PROTOCOL="https"
else
    PROTOCOL="http"
fi

# Print startup banner and URLs
print_banner() {
    local ui_port=$1
    local api_port=$2
    local bind_protocol=${3:-$PROTOCOL}

    # ASCII Banner
    if [ -t 1 ]; then
        term_width=$(tput cols 2>/dev/null || echo 0)
    else
        term_width=0
    fi
    banner_lines=(
        "    ____              __  _                "
        "   / __ \____ _____ _/ /_(_)___ ___  ___   "
        "  / /_/ / __ \`/ __ \`/ __/ / __ \`__ \/ _ \  "
        " / _, _/ /_/ / /_/ / /_/ / / / / / /  __/  "
        "/_/ |_|\__,_/\__, /\__/_/_/ /_/ /_/\___/   "
        "            /____/                         "
    )

    echo ""
    for line in "${banner_lines[@]}"; do
        msg=$(printf "%*s\n" $(((${#line} + term_width) / 2)) "$line")
        log "NOTICE" "$msg"
    done
    echo ""

    local external_base_url=${EXTERNAL_BASE_URL%/}
    local external_url api_docs_url
    if [ -n "$external_base_url" ]; then
        external_url="$external_base_url"
        api_docs_url="$external_base_url/docs"
    else
        external_url="not configured (EXTERNAL_BASE_URL)"
        api_docs_url="/docs"
    fi

    if [ -n "${RAGTIME_DEV_VITE_PORT:-}" ]; then
        log "NOTICE" "${GREEN}  ➜  UI Bind:  $bind_protocol://0.0.0.0:$ui_port${NC}"
        log "NOTICE" "${GREEN}  ➜  Public:   $bind_protocol://localhost:${RAGTIME_DEV_PUBLIC_PORT:-$ui_port}${NC}"
        log "NOTICE" "${GREEN}  ➜  API Bind: $bind_protocol://0.0.0.0:$api_port (internal)${NC}"
        log "NOTICE" "${GREEN}  ➜  External: $external_url${NC}"
        log "NOTICE" "${GREEN}  ➜  API Docs: $api_docs_url${NC}"
    elif [ "$ui_port" = "$api_port" ]; then
        # Production: single port serves both UI and API
        log "NOTICE" "${GREEN}  ➜  Bind:     $bind_protocol://0.0.0.0:$api_port${NC}"
        log "NOTICE" "${GREEN}  ➜  External: $external_url${NC}"
        log "NOTICE" "${GREEN}  ➜  API Docs: $api_docs_url${NC}"
    else
        # Development: separate ports for UI (Vite) and API (uvicorn)
        log "NOTICE" "${GREEN}  ➜  UI Bind:  $bind_protocol://0.0.0.0:$ui_port${NC}"
        log "NOTICE" "${GREEN}  ➜  API Bind: $bind_protocol://0.0.0.0:$api_port${NC}"
        log "NOTICE" "${GREEN}  ➜  External: $external_url${NC}"
        log "NOTICE" "${GREEN}  ➜  API Docs: $api_docs_url${NC}"
    fi
    echo ""

    # Security warnings
    local warnings=()

    if [ -z "$API_KEY" ]; then
        warnings+=("API_KEY is not set. The OpenAI-compatible API endpoint is unprotected.")
    fi

    if [ "${ALLOWED_ORIGINS:-*}" = "*" ]; then
        warnings+=("ALLOWED_ORIGINS=* allows requests from any origin. Consider restricting to specific domains.")
    fi

    if [ "${SESSION_COOKIE_SECURE:-false}" != "true" ] && [ "$ENABLE_HTTPS" != "true" ]; then
        warnings+=("SESSION_COOKIE_SECURE=false and ENABLE_HTTPS=false. Credentials and API keys will be transmitted in plaintext.")
    fi

    if [ ${#warnings[@]} -gt 0 ]; then
        term_width=$(tput cols 2>/dev/null || echo 80)
        log "NOTICE" "${YELLOW}$(printf '=%.0s' $(seq 1 $term_width))${NC}"
        log "NOTICE" "${YELLOW}SECURITY WARNINGS${NC}"
        log "NOTICE" "${YELLOW}$(printf '=%.0s' $(seq 1 $term_width))${NC}"
        for warning in "${warnings[@]}"; do
            log "NOTICE" "${YELLOW}  ⚠️  ${warning}${NC}"
        done
        echo ""
    fi
}

frontend_lock_checksum() {
    local lock_file=$1

    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$lock_file" | awk '{print $1}'
        return 0
    fi

    shasum -a 256 "$lock_file" | awk '{print $1}'
}

sync_frontend_dependencies() {
    local frontend_dir=${1:-/ragtime/ragtime/frontend}
    local lock_file="$frontend_dir/package-lock.json"
    local node_bin_dir="$frontend_dir/node_modules/.bin"
    local stamp_path="$frontend_dir/node_modules/.package-lock.sha256"
    local current_checksum
    current_checksum="$(frontend_lock_checksum "$lock_file")"

    if [ ! -d "$node_bin_dir" ] || [ ! -f "$stamp_path" ] || [ "$(cat "$stamp_path")" != "$current_checksum" ]; then
        log "INFO" "Installing frontend dependencies..."
        (cd "$frontend_dir" && npm ci --loglevel=error)
        mkdir -p "$(dirname "$stamp_path")"
        printf '%s\n' "$current_checksum" > "$stamp_path"
    fi
}

# Start services based on mode
if [ "$DEBUG_MODE" = "true" ]; then
    # Development mode with hot-reload
    # Start uvicorn (Python backend) on PORT (8000)
    # Start Vite (UI) on API_PORT (8001)

    # Install frontend dependencies when the named volume is missing or stale.
    sync_frontend_dependencies "/ragtime/ragtime/frontend"

    cd /ragtime

    # Build uvicorn command with optional SSL
    # Use custom logging config for consistent formatting
    UVICORN_CMD=(
        uvicorn ragtime.main:app
        --host 0.0.0.0
        --port "$PORT"
        --reload
        --timeout-graceful-shutdown "$UVICORN_TIMEOUT_GRACEFUL_SHUTDOWN"
        --reload-dir /ragtime/ragtime
        --reload-exclude "ragtime/frontend"
        --reload-exclude "ragtime/frontend/**"
        --reload-exclude "ragtime/frontend/node_modules"
        --reload-exclude "ragtime/frontend/node_modules/**"
        --reload-exclude "ragtime/frontend/dist"
        --reload-exclude "ragtime/frontend/dist/**"
        --reload-exclude "ragtime/frontend/.vite"
        --reload-exclude "ragtime/frontend/.vite/**"
        --reload-exclude "ragtime/frontend/node_modules/.vite-temp"
        --reload-exclude "ragtime/frontend/node_modules/.vite-temp/**"
        --reload-exclude "ragtime/**/__pycache__/*"
        --log-config /ragtime/ragtime/core/logging_config.json
    )
    if [ "$ENABLE_HTTPS" = "true" ]; then
        UVICORN_CMD+=(--ssl-keyfile="$SSL_KEY_FILE" --ssl-certfile="$SSL_CERT_FILE")
    fi

    "${UVICORN_CMD[@]}" &
    backend_pid=$!
    frontend_pid=""
    cleanup_dev_children() {
        [ -z "$frontend_pid" ] || kill "$frontend_pid" 2>/dev/null || true
        kill "$backend_pid" 2>/dev/null || true
        [ -z "$frontend_pid" ] || wait "$frontend_pid" 2>/dev/null || true
        wait "$backend_pid" 2>/dev/null || true
    }
    trap cleanup_dev_children EXIT
    trap 'exit 143' TERM
    trap 'exit 130' INT

    # Bound both the number of attempts and each health request.
    log "INFO" "Waiting for backend to be ready on port $PORT..."
    timeout=30
    while true; do
        if ! kill -0 "$backend_pid" 2>/dev/null; then
            log "ERROR" "Backend exited before becoming ready."
            exit 1
        fi
        if curl -fsS -k --max-time 2 "$PROTOCOL://localhost:$PORT/health" >/dev/null && kill -0 "$backend_pid" 2>/dev/null; then
            break
        fi
        sleep 1
        timeout=$((timeout - 1))
        if [ "$timeout" -le 0 ]; then
            log "ERROR" "Timed out waiting for backend to start."
            exit 1
        fi
    done

    print_banner "$API_PORT" "$PORT"

    cd /ragtime/ragtime/frontend
    # Pass SSL env vars to Vite
    # Use --silent (npm) and --logLevel warn (vite) to suppress duplicate startup logs since we print our own banner
    ENABLE_HTTPS=$ENABLE_HTTPS SSL_CERT_FILE=$SSL_CERT_FILE SSL_KEY_FILE=$SSL_KEY_FILE npm run dev --silent -- --host 0.0.0.0 --logLevel warn &
    frontend_pid=$!
    while kill -0 "$backend_pid" 2>/dev/null && kill -0 "$frontend_pid" 2>/dev/null; do
        sleep 1
    done
    if ! kill -0 "$backend_pid" 2>/dev/null; then
        log "ERROR" "Backend exited after startup."
        wait "$backend_pid" || exit $?
        exit 1
    fi
    wait "$frontend_pid"
else
    # Production mode - print banner then start server
    print_banner 8000 8000 http
    exec "$@"
fi
