#!/usr/bin/env bash
# Thin launcher for the "Build & Open Desktop App (Dev)" task.
# GUI-launched shells (VS Code, OpenChamber) often miss developer tool
# directories, so extend PATH before locating Python 3.12+ or uv.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
home="${HOME:-}"

prepend_path() {
  local dir="$1"
  if [ -z "$dir" ] || [ ! -d "$dir" ]; then
    return 0
  fi
  case ":${PATH}:" in
    *":${dir}:"*) return 0 ;;
  esac
  PATH="${dir}:${PATH}"
}

# Listed in priority order; prepended in reverse so the first entry wins.
tool_dirs=(
  "${home}/.cargo/bin"
  "${home}/.local/bin"
  "/opt/homebrew/bin"
  "/usr/local/bin"
  "${home}/.volta/bin"
  "${home}/.local/share/mise/shims"
  "${home}/.asdf/shims"
  "${home}/.fnm/aliases/default/bin"
)
for ((i = ${#tool_dirs[@]} - 1; i >= 0; i--)); do
  prepend_path "${tool_dirs[i]}"
done

if ! command -v npm >/dev/null 2>&1 && [ -d "${home}/.nvm/versions/node" ]; then
  nvm_latest="$(ls -1 "${home}/.nvm/versions/node" 2>/dev/null | sort -V | tail -n 1 || true)"
  if [ -n "$nvm_latest" ]; then
    prepend_path "${home}/.nvm/versions/node/${nvm_latest}/bin"
  fi
fi

python_bin=""
for candidate in python3.12 python3.13 python3.14 python3; do
  if command -v "$candidate" >/dev/null 2>&1 &&
    "$candidate" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)' >/dev/null 2>&1; then
    python_bin="$(command -v "$candidate")"
    break
  fi
done

if [ -n "$python_bin" ]; then
  exec "$python_bin" "$script_dir/dev_desktop.py" ${@+"$@"}
fi

if command -v uv >/dev/null 2>&1; then
  exec uv run --no-project --python ">=3.12" "$script_dir/dev_desktop.py" ${@+"$@"}
fi

echo "Error: Python 3.12 or newer (or uv) is required to build Ragtime Desktop." >&2
exit 2
