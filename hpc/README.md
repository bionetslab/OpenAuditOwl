# Slurm examples

This directory contains two example slurm jobs (single paper & parallelized batch run) which demonstrate how to run OpenAuditOwl on a cluster.

## Initial Setup

Start by cloning the repo onto the cluster frontend:

```bash
git clone git@github.com:bionetslab/OpenAuditOwl.git
cd OpenAuditOwl
```

Now build the OpenAuditOwl apptainer image:

```bash
apptainer build --fakeroot openauditowl.sif container/apptainer.def
```

At the moment default vLLM doesnt support DeepSeek V4.1 Flash 1017 on RTX Pro 6000 Cards (SM120 Architecture).
Depending on your hardware setup this step might not be necessary or applicable for you.

We built a semi-custom vLLM AppContainer-Image. The `hpc/setup-vllm.sh` script automates the whole setup you have to do once.

It allocates a 30 day workspace, downloads `deepseek-ai/DeepSeek-V4.1-Flash-1017`, builds the SM120 vLLM image and writes `setup.env`, which contains environment vars the slurm scripts need.
Run this once and export the `SETUP_ENV` env-var pointing to the file it creates:

```bash
bash hpc/setup-vllm.sh myrun
export SETUP_ENV=/anvme/workspace/<user>-myrun/setup.env
```

## Running Paper Audits

### Preparing inputs

Before actually auditing a paper, please use the `openauditowl` CLI to get your `paper.pdf` and `author-code/` (you need to transfer this to the cluster first) into the required directory-structure (+ this also extracts the paper text into a txt file).
You most definetly want the output in the Workspace you just created in the Initial Setup.

```bash
WS=/anvme/workspace/<user>-<name>

apptainer exec "$PWD/openauditowl.sif" openauditowl prepare \
  --pdf "$PWD/paper.pdf" --repo "$PWD/author-code" --output "$WS/inputs/paper"
```

### Auditing one paper

```bash
export SETUP_ENV=/anvme/workspace/<user>-<name>/setup.env
sbatch --export=ALL hpc/slurm-deepseek-review.sh "$WS/inputs/paper" \
  "$WS/reviews/paper" "$PWD/hpc/config.deepseek.yaml" "$WS/openauditowl.sif"
```

### Batch-Auditing several papers

The batch slurm script audits every folder under `INPUT_ROOT` containing a `paper.pdf`, so just prepare one folder per paper, e.g. `$WS/inputs/paper_1` and `$WS/inputs/paper_2`:
It runs four reviews at once and caps all agents at eight through a shared slot pool. The input dir gets checked before any long running process is started.

```bash
export SETUP_ENV=/anvme/workspace/<user>-<name>/setup.env
sbatch --export=ALL hpc/slurm-deepseek-batch.sh "$WS/inputs" \
  "$WS/reviews" "$PWD/hpc/config.deepseek.yaml" "$WS/openauditowl.sif"
```
