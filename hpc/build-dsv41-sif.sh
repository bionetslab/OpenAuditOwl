#!/usr/bin/env bash
# Build the SM120-fixed vLLM image (stock vLLM cannot start V4.1-Flash)
# Usage:
#   apptainer pull base.sif docker://vllm/vllm-openai@sha256:a8d84c552462d1c60da4d7fc97f8f8f48a8fbfbf6820f73477fa0efe2571bf9d
#   ./build-dsv41-sif.sh
#
# Result: ./vllm-moet-dsv41-sm120.sif  (point the launcher at it via VLLM_SIF)
set -euo pipefail

MOET_REPO="${MOET_REPO:-https://github.com/kacper-daftcode/vLLM-Moet.git}"
MOET_SHA="${MOET_SHA:-main}"
BASE_DIGEST="${BASE_DIGEST:-sha256:a8d84c552462d1c60da4d7fc97f8f8f48a8fbfbf6820f73477fa0efe2571bf9d}"
BASE_SIF="${BASE_SIF:-base.sif}"
OUT="${OUT:-vllm-moet-dsv41-sm120.sif}"
src="vllm-moet"
def="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/apptainer-dsv41-sm120.def"

if [[ ! -d "$src/.git" ]]; then
  git clone --filter=blob:none "$MOET_REPO" "$src"
fi
git -C "$src" fetch --all --quiet
git -C "$src" checkout --quiet "$MOET_SHA"
echo "vllm-moet at $(git -C "$src" rev-parse --short HEAD)"
if [[ ! -f "$def" ]]; then
  echo "Missing $def." >&2
  exit 2
fi

command -v apptainer >/dev/null 2>&1 || { echo "Need apptainer" >&2; exit 2; }
if [[ ! -f "$BASE_SIF" ]]; then
  echo "Pulling base image -> $BASE_SIF"
  apptainer pull "$BASE_SIF" "docker://vllm/vllm-openai@${BASE_DIGEST}"
fi
apptainer build --force --fakeroot "$OUT" "$def"

echo
echo "Built: $OUT"
