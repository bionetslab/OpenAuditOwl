# OpenAuditOwl

Headless paper/code reproducibility audits.

## Install

```bash
pip install openauditowl
```

The agent executes shell commands on the machine it runs on. Run audits inside the container below or on a machine you can throw away.

Documentation on how to run this on HPC is [here](https://github.com/bionetslab/OpenAuditOwl/blob/main/hpc/README.md).

## Run it in a Docker container with an LLM API key

```bash
# build the docker image
docker build -f container/Dockerfile -t openauditowl .

# copy the config
cp config.example.yaml config.yaml

# prepare inputs
docker run --rm -v "$PWD:/work" openauditowl \
  prepare --pdf /work/paper.pdf --repo /work/author-code --output /work/inputs/paper

# run the audit
docker run --rm \
  -v "$PWD/inputs/paper:/inputs/paper:ro" \
  -v "$PWD/reviews/paper:/outputs" \
  -v "$PWD/config.yaml:/config.yaml:ro" \
  -e OPENAI_API_BASE -e OPENAI_API_KEY \
  openauditowl run --paper /inputs/paper --output /outputs --config /config.yaml
```

## Study version

Our ISMB 2022-2026 study ran with an earlier development version of this agent. Find it in [OpenAuditOwl_ISMB2022-2026](https://github.com/bionetslab/OpenAuditOwl_ISMB2022-2026).

## License

Code is [MIT](https://github.com/bionetslab/OpenAuditOwl/blob/main/LICENSE). The prompts in `src/openauditowl/prompts/` are [CC BY 4.0](https://github.com/bionetslab/OpenAuditOwl/blob/main/LICENSE-CC-BY-4.0.txt).

`audit_prompt.md`, `verifier_prompt.md` and `findings_schema.md` are adapted from the [AuditOwl prompts](https://github.com/PascalIversen/auditowl-neurips2025) by Iversen, Nasri, Renard and Baum, under CC BY 4.0. We modified them.

The model server definition `hpc/apptainer-dsv41-sm120.def` is adapted from [vLLM-Moet](https://github.com/kacper-daftcode/vLLM-Moet) and stays under [Apache 2.0](https://github.com/bionetslab/OpenAuditOwl/blob/main/LICENSE-APACHE-2.0.txt).

If you use OpenAuditOwl, cite our paper and Iversen et al. (2026). See [CITATION.cff](https://github.com/bionetslab/OpenAuditOwl/blob/main/CITATION.cff).
