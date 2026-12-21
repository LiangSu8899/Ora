#!/usr/bin/env bash
# The sources of the FlashRT engine, next to its Python environment (envs/flashrt, `uv sync`):
#   1. FlashRT and FlashRT-Nexus at the commits of sources.env, in $FLASHRT_SOURCES (default .cache/flashrt);
#   2. FlashRT's hybrid kernel library for each GPU architecture of this node that it serves Ora on
#      (FlashRT-Nexus examples/ora_robot/targets.py: sm120, sm110, sm90, sm80), built with the node's CUDA 13 toolkit;
#      for sm110 (Jetson AGX Thor) also the CUTLASS headers its fused GEMMs are written on, at the commit of sources.env.
# Idempotent: a checkout at the pinned commit and a library built from it are kept. Called by
# scripts/playground_setup.sh --flashrt; serving/flashrt/serve.py starts the server from these checkouts.
#
# Env: FLASHRT_SOURCES · NVCC (default: nvcc on PATH, $CUDA_HOME/bin/nvcc, /usr/local/cuda/bin/nvcc)
#      · FLASHRT_LIBRARIES ("sm120 sm90 sm80": build these instead of the node's; a build host without the GPUs)
#      · CUTLASS_DIR (sm110: an existing CUTLASS v4.4.2 checkout instead of fetching one)
#      · FLASHRT_PYTHON (envs/flashrt/.venv/bin/python) · JOBS (compilers at a time)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OM=$(cd "$HERE/../.." && pwd)
# shellcheck source=/dev/null
. "$HERE/sources.env"
SRC=${FLASHRT_SOURCES:-$OM/.cache/flashrt}
PYTHON=${FLASHRT_PYTHON:-$HERE/.venv/bin/python}
fail() { echo "flashrt install: $*" >&2; exit 1; }
[ -x "$PYTHON" ] || fail "$PYTHON not found (uv sync --project envs/flashrt, or scripts/playground_setup.sh --flashrt)"

checkout() {  # checkout <name> <url> <commit>
  local dir=$SRC/$1 url=$2 rev=$3
  if [ "$(git -C "$dir" rev-parse HEAD 2>/dev/null || true)" = "$rev" ]; then echo "$1: at ${rev:0:12}"; return; fi
  mkdir -p "$dir"
  [ -d "$dir/.git" ] || git -C "$dir" init -q
  git -C "$dir" fetch -q --depth 1 "$url" "$rev" || fail "cannot fetch $1 $rev from $url"
  git -C "$dir" checkout -q --detach FETCH_HEAD
  echo "$1: checked out ${rev:0:12}"
}
checkout FlashRT "$FLASHRT_URL" "$FLASHRT_REV"
checkout FlashRT-Nexus "$FLASHRT_NEXUS_URL" "$FLASHRT_NEXUS_REV"

# the libraries this node needs: one per supported GPU architecture present
libraries=${FLASHRT_LIBRARIES:-}
if [ -z "$libraries" ]; then
  capabilities=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | sort -u) ||
    fail "no GPU visible (nvidia-smi); on a build host name the libraries: FLASHRT_LIBRARIES=\"sm120 sm90 sm80\""
  for capability in $capabilities; do
    if row=$("$PYTHON" "$SRC/FlashRT-Nexus/examples/ora_robot/targets.py" "$capability" 2>/dev/null); then
      libraries="$libraries ${row%% *}"
    else
      echo "SM $capability: FlashRT has no Ora program for it (skipped)"
    fi
  done
fi
libraries=$(echo "$libraries" | tr ' ' '\n' | sort -u | tr '\n' ' ')
[ -n "${libraries// /}" ] || fail "none of this node's GPUs is one FlashRT serves Ora on (serving/flashrt/README.md)"

nvcc=${NVCC:-$(command -v nvcc || true)}
[ -n "$nvcc" ] || for candidate in "${CUDA_HOME:-/nonexistent}/bin/nvcc" /usr/local/cuda/bin/nvcc; do
  if [ -x "$candidate" ]; then nvcc=$candidate; break; fi
done
[ -n "$nvcc" ] && [ -x "$nvcc" ] || fail "nvcc not found: the kernel library is compiled on the node and needs the CUDA 13 toolkit (set NVCC or CUDA_HOME)"
release=$("$nvcc" --version | sed -n 's/.*release \([0-9]*\)\..*/\1/p')
[ "${release:-0}" -ge 13 ] || fail "$nvcc is CUDA ${release:-?}; the library links the CUDA 13 runtime of this environment's PyTorch"

build_env=()
if [[ " $libraries " == *" sm110 "* ]]; then
  # Thor: CUTLASS headers, and the cuBLAS this environment's PyTorch loads (its wheel) rather than the toolkit's
  if [ -z "${CUTLASS_DIR:-}" ]; then checkout cutlass "$CUTLASS_URL" "$CUTLASS_REV"; CUTLASS_DIR=$SRC/cutlass; fi
  build_env+=("CUTLASS_DIR=$CUTLASS_DIR")
  wheel=$("$PYTHON" -c "import importlib.util as u, pathlib; s = u.find_spec('nvidia'); print(next((str(pathlib.Path(p) / 'cu13') for p in (s.submodule_search_locations if s else []) if (pathlib.Path(p) / 'cu13/include/cublasLt.h').is_file()), ''))")
  [ -z "$wheel" ] || build_env+=("CUBLAS_ROOT=$wheel")
fi
# the CUDA runtime the library is linked to is found through its run path: the toolkit's lib64, or (sm110) the
# PyTorch wheel's own cuBLAS. In the server PyTorch has loaded the same libraries before the kernel library.
[[ " ${build_env[*]-} " == *" CUBLAS_ROOT="* ]] || build_env+=("LD_RUN_PATH=$(dirname "$(dirname "$(realpath "$nvcc")")")/lib64")
for library in $libraries; do
  script=$SRC/FlashRT/csrc/hybrid_$library/build.sh
  [ -f "$script" ] || fail "FlashRT ${FLASHRT_REV:0:12} has no csrc/hybrid_$library"
  out=$SRC/FlashRT/flash_rt/libflashrt_hybrid_$library.so stamp=$SRC/build/$library/.built
  if [ -f "$out" ] && [ "$(cat "$stamp" 2>/dev/null || true)" = "$FLASHRT_REV $release" ]; then echo "$library: built"; continue; fi
  echo "$library: building with $nvcc (CUDA $release) ..."
  mkdir -p "$SRC/build/$library"
  env NVCC="$nvcc" OBJDIR="$SRC/build/$library" ${build_env[@]+"${build_env[@]}"} bash "$script" > "$SRC/build/$library/build.log" 2>&1 ||
    { tail -20 "$SRC/build/$library/build.log" >&2; fail "building libflashrt_hybrid_$library.so failed ($SRC/build/$library/build.log)"; }
  echo "$FLASHRT_REV $release" > "$stamp"
  echo "$library: $out"
done
PYTHONPATH=$OM:$SRC/FlashRT:$SRC/FlashRT-Nexus "$PYTHON" -c "
import flash_rt, flashrt_nexus.fleet, torch
import ora.inference.streaming
print('flashrt engine ok: torch', torch.__version__, 'CUDA', torch.version.cuda)"
