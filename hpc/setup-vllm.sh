#!/usr/bin/env bash
# Allocate a workspace on the HPC frontend, download the model, build the
# SM120 vLLM image there, and write setup.env for the Slurm scripts.

set -euo pipefail

if (( $# != 1 )); then
    echo "Usage: bash hpc/setup-vllm.sh WORKSPACE_NAME" >&2
    exit 2
fi

name="$1"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

allocate=/apps/hpc-workspace/1.6.2/bin/ws_allocate
[[ -x "$allocate" ]] || allocate="$(command -v ws_allocate)" || { echo "ws_allocate not found" >&2; exit 2; }

for tool in hf apptainer git; do
    command -v "$tool" >/dev/null || { echo "$tool not found" >&2; exit 2; }
done

out=$("$allocate" "$name" 30) || { echo "$out" >&2; exit 2; }
ws=$(grep -m1 -o '/anvme/workspace/[^ ]*' <<< "$out")
[[ -n "$ws" ]] || { echo "workspace allocation failed" >&2; exit 2; }
cd "$ws"

hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 --local-dir "$ws/model"

mkdir -p "$ws/build"
cp "$here/apptainer-dsv41-sm120.def" "$here/build-dsv41-sif.sh" "$ws/build/"
(cd "$ws/build" && bash ./build-dsv41-sif.sh)

mv "$ws/build/vllm-moet-dsv41-sm120.sif" "$ws/vllm.sif"
mkdir -p "$ws/cache"/{home,xdg,torch_extensions,flashinfer,triton,hf,deep_gemm}

cat > "$ws/setup.env" <<EOF
MODEL_DIR=$ws/model
VLLM_SIF=$ws/vllm.sif
CACHE_DIR=$ws/cache
EOF

echo "export SETUP_ENV=$ws/setup.env"
