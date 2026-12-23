#!/usr/bin/env bash
# run.sh [serve.py options]: one FlashRT model server on one GPU (serve.py in this directory), in the envs/flashrt
# environment. Needs the setup of this node: scripts/playground_setup.sh --server-only --flashrt.
# Env: FLASHRT_PYTHON (envs/flashrt/.venv/bin/python), FLASHRT_SOURCES (.cache/flashrt), MODELS_DIR (.cache/models).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
ENV_FILE=${PLAYGROUND_ENV:-$ROOT/playground.env}
if [[ -f $ENV_FILE ]]; then
  # From the playground the paths and FlashRT switches arrive resolved. The file is still read for its other
  # settings, then those values are put back: here the file may expand against an older tmux server's variables.
  resolved=""
  if [[ ${FLASHRT_ENV_LOADED:-0} == 1 ]]; then
    resolved=$(declare -p MODELS_DIR FLASHRT_SOURCES FLASHRT_PYTHON "${!FRT_@}" 2>/dev/null || true)
  fi
  set -a +u; source "$ENV_FILE"; set +a -u
  eval "$resolved"
fi
PYTHON=${FLASHRT_PYTHON:-$ROOT/envs/flashrt/.venv/bin/python}
[ -x "$PYTHON" ] || { echo "serve_flashrt: FLASHRT_PYTHON=$PYTHON not found. Run scripts/playground_setup.sh --server-only --flashrt on this node." >&2; exit 1; }
exec env -u VIRTUAL_ENV "$PYTHON" "$HERE/serve.py" "$@"
