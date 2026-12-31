#!/usr/bin/env bash
set -euo pipefail

checkout="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$checkout"
python_bin="$(command -v python3.12 || true)"
if [ -z "$python_bin" ]; then
  echo "Error: python3.12 was not found on PATH." >&2
  exit 1
fi
venv_python="$checkout/.venv/bin/python"
if [ ! -x "$venv_python" ]; then
  "$python_bin" -m venv "$checkout/.venv"
elif ! "$venv_python" -c 'import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 12) else 1)'; then
  echo "Error: .venv exists but is not Python 3.12. Remove .venv and rerun." >&2
  exit 1
fi
"$venv_python" -m ensurepip --upgrade
"$venv_python" -m pip install --upgrade pip setuptools wheel
"$venv_python" -m pip install -e "$checkout[app,runtime,test]"
PATH="$checkout/.venv/bin:$PATH" "$venv_python" -m prisma generate
