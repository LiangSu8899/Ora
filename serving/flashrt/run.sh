#!/usr/bin/env bash
# run.sh [serve.py options]: one FlashRT model server on one GPU (serve.py in this directory), in the envs/flashrt
# environment. Needs the setup of this node: scripts/playground_setup.sh --server-only --flashrt.
# Env: FLASHRT_PYTHON (envs/flashrt/.venv/bin/python), FLASHRT_SOURCES (.cache/flashrt), MODELS_DIR (.cache/models).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
ENV_FILE=${PLAYGROUND_ENV:-$ROOT/playground.env}
if [[ -f $ENV_FILE ]]; then set -a; source "$ENV_FILE"; set +a; fi
PYTHON=${FLASHRT_PYTHON:-$ROOT/envs/flashrt/.venv/bin/python}
[ -x "$PYTHON" ] || { echo "serve_flashrt: FLASHRT_PYTHON=$PYTHON not found. Run scripts/playground_setup.sh --server-only --flashrt on this node." >&2; exit 1; }
exec env -u VIRTUAL_ENV "$PYTHON" "$HERE/serve.py" "$@"
