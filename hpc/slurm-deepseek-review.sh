#!/bin/bash -l
#SBATCH --job-name=deepseek-review
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=rtxpro6k
#SBATCH --gres=gpu:rtxpro6k:4
#SBATCH --cpus-per-task=128
#SBATCH --time=23:50:00
#SBATCH --output=review-%j.out

set -euo pipefail

if (( $# != 4 )); then
    echo "Usage: sbatch hpc/slurm-deepseek-review.sh PAPER_DIR OUTPUT_DIR CONFIG_FILE IMAGE_SIF" >&2
    exit 2
fi
source "${SETUP_ENV:?set SETUP_ENV to the file written by hpc/setup-vllm.sh}"

paper="$1"
name="$(basename "$paper")"
output="$2"
config="$3"
image="$4"
overlay="${output%/}.img"

mkdir -p -- "$output"
[[ -f "$overlay" ]] || apptainer overlay create --size 10240 "$overlay"

setsid apptainer exec --nv \
    --bind "$MODEL_DIR:/model:ro" \
    --bind "$CACHE_DIR:/cache" \
    "$VLLM_SIF" \
    env HF_HOME=/cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
        VLLM_ENGINE_READY_TIMEOUT_S=3600 \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        HOME=/cache/home XDG_CACHE_HOME=/cache/xdg \
        TORCH_HOME=/cache/xdg/torch TORCH_EXTENSIONS_DIR=/cache/torch_extensions \
        FLASHINFER_CACHE_DIR=/cache/flashinfer TRITON_CACHE_DIR=/cache/triton \
        TORCH_CUDA_ARCH_LIST=12.0a \
    vllm serve /model \
        --host 127.0.0.1 --port 8000 \
        --served-model-name deepseek-v4.1-flash \
        --tensor-parallel-size 4 --max-model-len 1048576 \
        --max-num-batched-tokens 4096 --max-num-seqs 8 \
        --tokenizer-mode deepseek_v41 \
        --enable-auto-tool-choice --tool-call-parser deepseek_v41 \
        --reasoning-parser deepseek_v41 \
        --attention-config '{"backend":"FLASHINFER_MLA_SPARSE_DSV41","indexer_kv_dtype":"fp8"}' \
        --kv-cache-dtype fp8_ds_mla \
        --engram-config '{"cpu_offload":true}' \
        --mm-encoder-tp-mode data \
        --limit-mm-per-prompt '{"image": 8}' \
        --speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"block","enable_adaptive_verification":false}' \
        --safetensors-load-strategy prefetch \
        --enable-expert-parallel --enable-flashinfer-autotune \
        --gpu-memory-utilization 0.92 \
        --max-cudagraph-capture-size 64 \
        --api-key EMPTY &
vllm_pid=$!
trap 'kill -TERM -- "-$vllm_pid" 2>/dev/null || true' EXIT

for _ in $(seq 1 720); do
    curl -sf --noproxy '*' --max-time 10 -H "Authorization: Bearer EMPTY" http://127.0.0.1:8000/v1/models >/dev/null && break
    kill -0 "$vllm_pid" 2>/dev/null || { echo "vLLM exited" >&2; exit 1; }
    sleep 10
done
curl -sf --noproxy '*' --max-time 10 -H "Authorization: Bearer EMPTY" http://127.0.0.1:8000/v1/models >/dev/null || { echo "vLLM did not start" >&2; exit 1; }

export OPENAI_API_BASE=http://127.0.0.1:8000/v1
export OPENAI_API_KEY=EMPTY
export REVIEW_MAX_MODEL_LEN=1048576
export REVIEW_TARGET_PROMPT_TOKENS=900000
export REVIEW_OBS_MAX_CHARS=24000
export REVIEW_JOB_DEADLINE=$(( $(date +%s) + 23 * 3600 ))

export http_proxy=http://proxy.nhr.fau.de:80 https_proxy=http://proxy.nhr.fau.de:80
export HTTP_PROXY="$http_proxy" HTTPS_PROXY="$https_proxy"
export NO_PROXY=localhost,127.0.0.1,::1 no_proxy=localhost,127.0.0.1,::1

export REVIEW_TOKENIZER_PATH=/model
(
    ulimit -S -d 12582912 2>/dev/null || true
    echo 900 > /proc/self/oom_score_adj 2>/dev/null || true
    exec apptainer exec --overlay "$overlay" \
        --bind "$paper:/inputs/$name:ro" --bind "$output:/outputs:rw" \
        --bind "$config:/config.yaml:ro" --bind "$MODEL_DIR:/model:ro" \
        --pwd /outputs "$image" \
        openauditowl run --paper "/inputs/$name" --output /outputs --config /config.yaml --resume
)
