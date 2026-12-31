#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 1 ]; then
  echo "Usage: bash scripts/dev-stack.sh {start|stop|restart|rebuild|down}" >&2
  exit 2
fi
case "$1" in
  start|stop|restart|rebuild|down) ;;
  *) echo "Invalid action: $1" >&2; exit 2 ;;
esac

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
checkout="$(cd "$script_dir/.." && pwd -P)"
exec bash "$script_dir/switch-dev-worktree.sh" --action "$1" "$checkout"
