#!/usr/bin/env bash
# Build locally; no precompiled libraries or model weights are downloaded here.
# The pinned llama.cpp checkout receives exactly one reviewed source patch
# (patches/gemma4-dense-only.patch); anything else in its tree is an error.
set -euo pipefail
PROJECT=$(cd "$(dirname "$0")/.." && pwd)
MODE=${1:-cpu}
RUNTIME=${2:-"$PROJECT/.runtime"}
PIN=56354d960f6da37d0de1d52f3cc5254b24298423
PATCH="$PROJECT/patches/gemma4-dense-only.patch"
BRIDGE="$PROJECT/openchoice/llamacpp_bridge.cpp"
[[ "$MODE" == cpu || "$MODE" == cuda ]] || { echo 'Usage: build_llamacpp.sh [cpu|cuda] [runtime-dir]' >&2; exit 2; }
[[ $(uname -s) == Linux ]] || { echo 'Only Linux builds have been verified.' >&2; exit 2; }
[[ -f "$PATCH" ]] || { echo "Missing $PATCH" >&2; exit 1; }
mkdir -p "$RUNTIME"
RUNTIME=$(cd "$RUNTIME" && pwd)
SOURCE="$RUNTIME/llama.cpp"
if [[ ! -d "$SOURCE/.git" ]]; then
    git clone --filter=blob:none --no-checkout https://github.com/ggml-org/llama.cpp.git "$SOURCE"
    git -C "$SOURCE" checkout --detach "$PIN"
elif [[ $(git -C "$SOURCE" rev-parse HEAD 2>/dev/null || true) != "$PIN" ]]; then
    # Re-pin an older checkout only when it carries no local edits at all.
    [[ -z $(git -C "$SOURCE" status --porcelain --untracked-files=no 2>/dev/null || true) ]] \
        || { echo 'llama.cpp source has local modifications; refusing to re-pin' >&2; exit 1; }
    git -C "$SOURCE" fetch --filter=blob:none origin "$PIN" 2>/dev/null || git -C "$SOURCE" fetch origin
    git -C "$SOURCE" checkout --detach "$PIN"
fi
[[ $(git -C "$SOURCE" rev-parse HEAD) == "$PIN" ]] || { echo 'Unexpected llama.cpp revision' >&2; exit 1; }

# Idempotent patch: apply on a clean tree, accept an already-applied tree, and
# then require the tree diff to be byte-identical to the reviewed patch.
if [[ -z $(git -C "$SOURCE" status --porcelain --untracked-files=no) ]]; then
    git -C "$SOURCE" apply --check "$PATCH"
    git -C "$SOURCE" apply "$PATCH"
    echo "Applied $(basename "$PATCH")"
elif git -C "$SOURCE" apply --reverse --check "$PATCH" 2>/dev/null; then
    echo "$(basename "$PATCH") already applied"
else
    echo 'llama.cpp source has local modifications other than the reviewed patch' >&2
    exit 1
fi
PATCH_SHA=$(sha256sum "$PATCH" | cut -d' ' -f1)
TREE_SHA=$(git -C "$SOURCE" diff | sha256sum | cut -d' ' -f1)
[[ "$TREE_SHA" == "$PATCH_SHA" ]] || { echo 'Patched llama.cpp tree differs from the reviewed patch' >&2; exit 1; }

NATIVE=ON
DISPATCH=OFF
if [[ "${PORTABLE:-0}" == 1 ]]; then
    NATIVE=OFF
    DISPATCH=ON
fi
FLAGS=(-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE="$NATIVE" -DGGML_BLAS=OFF
       -DGGML_BACKEND_DL="$DISPATCH" -DGGML_CPU_ALL_VARIANTS="$DISPATCH"
       -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON -DGGML_CCACHE=OFF -DLLAMA_BUILD_TESTS=OFF
       -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF)
# uv supplies pinned CMake when installed; fall back to system cmake/python3 on Colab/CI hosts.
if command -v uv >/dev/null 2>&1 && [[ "${USE_SYSTEM_TOOLS:-0}" != 1 ]]; then
    CMAKE=(uv run --frozen --project "$PROJECT" --group build cmake)
    PY=(uv run --project "$PROJECT" python)
else
    CMAKE=(cmake)
    PY=(python3)
fi
CUDA_FLAGS=()
if [[ -n "${CUDA_ARCH:-}" ]]; then
    CUDA_FLAGS+=(-DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH")
fi
if [[ "${FAST_CUDA:-0}" == 1 ]]; then
    CUDA_FLAGS+=(-DGGML_CUDA_FA=OFF)
fi
KINDS=(cpu)
if [[ "$MODE" == cuda ]]; then
    if [[ "${CUDA_ONLY:-0}" == 1 ]]; then
        KINDS=(cuda)
    else
        KINDS+=(cuda)
    fi
fi
TARGETS=(llama mtmd)
if [[ "${BRIDGE_ONLY:-0}" != 1 ]]; then
    TARGETS+=(llama-quantize llama-imatrix)
fi
GEN_FLAGS=()
if command -v ninja >/dev/null 2>&1; then
    GEN_FLAGS+=(-G Ninja)
fi
for KIND in "${KINDS[@]}"; do
    CUDA=OFF
    EXTRA=()
    if [[ "$KIND" == cuda ]]; then
        CUDA=ON
        EXTRA=("${CUDA_FLAGS[@]}")
    fi
    BACKEND_DIR=
    [[ "$DISPATCH" == ON ]] && BACKEND_DIR="$SOURCE/build-$KIND/bin"
    "${CMAKE[@]}" "${GEN_FLAGS[@]}" -S "$SOURCE" -B "$SOURCE/build-$KIND" "${FLAGS[@]}" \
        -DGGML_CUDA="$CUDA" -DGGML_BACKEND_DIR="$BACKEND_DIR" "${EXTRA[@]}"
    "${CMAKE[@]}" --build "$SOURCE/build-$KIND" --target "${TARGETS[@]}" \
        --parallel "${BUILD_JOBS:-4}"
    "${CXX:-c++}" -O3 -std=c++17 -fPIC -shared -Wall -Wextra "$BRIDGE" \
        -I"$SOURCE/include" -I"$SOURCE/ggml/include" -I"$SOURCE/tools/mtmd" \
        -L"$SOURCE/build-$KIND/bin" -Wl,-rpath,"\$ORIGIN/llama.cpp/build-$KIND/bin" \
        -lllama -lmtmd -lggml -lggml-base -o "$RUNTIME/llamacpp-bridge-$KIND.so.tmp"
    mv "$RUNTIME/llamacpp-bridge-$KIND.so.tmp" "$RUNTIME/llamacpp-bridge-$KIND.so"
done
"${PY[@]}" - "$RUNTIME" "$PIN" "$BRIDGE" "$PATCH" "$MODE" <<'PY'
import hashlib, json, sys
from pathlib import Path
root, commit, source, patch, mode = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5]
(root / 'build.json').write_text(json.dumps({
    'llama_commit': commit,
    'bridge_source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
    'bridge_abi': 2,
    'patches': [patch.name],
    'patch_sha256': hashlib.sha256(patch.read_bytes()).hexdigest(),
    'mode': mode,
}, indent=2) + '\n')
print(f'Built {root}; serve with python -m openchoice.server --model ./OpenChoice-9B-GGUF')
PY
