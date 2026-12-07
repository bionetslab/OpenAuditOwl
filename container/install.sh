#!/usr/bin/env bash
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive
apt-get update

# common build- and fetchtools
apt-get install -y --no-install-recommends \
    bash ca-certificates curl git ripgrep file procps less \
    build-essential cmake pkg-config \
    wget unzip bzip2 xz-utils \
    zlib1g-dev libbz2-dev liblzma-dev libcurl4-openssl-dev libssl-dev libgomp1
rm -rf /var/lib/apt/lists/*

pip install --no-cache-dir uv
uv sync --locked --no-dev --no-editable --no-cache --project /opt/openauditowl --python /usr/local/bin/python3

# common packages
uv pip install --python /opt/openauditowl/.venv/bin/python --no-cache \
    numpy scipy pandas scikit-learn matplotlib seaborn statsmodels pingouin \
    tqdm requests pyyaml joblib h5py networkx natsort loguru pillow \
    biopython pysam pyfaidx scikit-image opencv-python-headless \
    scanpy anndata zarr transformers sentencepiece tiktoken

# needed so the agent can run pip install ...
uv pip install --python /opt/openauditowl/.venv/bin/python --no-cache pip setuptools wheel

# conda-forge + bioconda so the agent can install non-Python tools without root
MINIFORGE_VERSION=25.3.0-3
curl -fsSL -o /tmp/miniforge.sh \
    "https://github.com/conda-forge/miniforge/releases/download/${MINIFORGE_VERSION}/Miniforge3-${MINIFORGE_VERSION}-Linux-x86_64.sh"
bash /tmp/miniforge.sh -b -p /opt/miniforge
rm -f /tmp/miniforge.sh
/opt/miniforge/bin/conda config --system --set channel_priority flexible
/opt/miniforge/bin/conda config --system --add channels conda-forge
/opt/miniforge/bin/conda config --system --add channels bioconda
/opt/miniforge/bin/conda config --system --set auto_activate_base false
/opt/miniforge/bin/conda clean -afy
