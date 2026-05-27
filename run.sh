#!/usr/bin/env bash
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi
if [[ ! -x .venv/bin/ik-mtp-formatter ]]; then
  echo "Missing local installation. Run ./install.sh first." >&2
  exit 1
fi
if [[ $# -eq 0 ]]; then
  set -- tui
fi
exec .venv/bin/ik-mtp-formatter "$@"
