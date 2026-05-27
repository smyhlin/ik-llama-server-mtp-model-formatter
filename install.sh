#!/usr/bin/env bash
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

CLEAR=0
if [[ "${1:-}" == "--clear" ]]; then
  CLEAR=1
  shift
fi
if [[ $# -gt 0 ]]; then
  echo "Unknown argument(s): $*" >&2
  exit 2
fi

UV_BIN="$(command -v uv || true)"
if [[ -z "$UV_BIN" ]] && command -v curl >/dev/null 2>&1; then
  echo "Installing uv for fast isolated Python setup..."
  curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh
  UV_BIN="$(command -v uv || true)"
  [[ -x "$HOME/.local/bin/uv" ]] && UV_BIN="$HOME/.local/bin/uv"
fi

if [[ "$CLEAR" -eq 1 ]]; then
  # Converter environments are cheap to rebuild; clear them together with the app
  # environment so a prior interrupted/failed conversion cannot poison the next run.
  rm -rf work/.venvs/ik-gguf-converter "$HOME/.cache/ik-mtp-formatter/venvs/converter"
fi

if [[ -n "$UV_BIN" ]]; then
  VENV_MODE=(--allow-existing)
  [[ "$CLEAR" -eq 1 ]] && VENV_MODE=(--clear)
  "$UV_BIN" venv "${VENV_MODE[@]}" --python python3 .venv
  "$UV_BIN" pip install --link-mode copy --python .venv/bin/python -e .
else
  echo "uv unavailable; falling back to stdlib venv + pip." >&2
  if [[ "$CLEAR" -eq 1 ]]; then
    rm -rf .venv
  fi
  python3 -m venv .venv
  # shellcheck disable=SC1091
  source .venv/bin/activate
  python -m pip install --upgrade pip wheel setuptools
  python -m pip install -e .
fi
printf '\nInstalled. Start the terminal UI with:\n  ./run.sh\n\n'
