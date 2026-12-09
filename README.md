# OpenAuditOwl

Headless paper/code reproducibility audits.

Documentation on how to run this on HPC is [here](./hpc/README.md).

## Run it in a Docker Container with LLM API Key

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

## License

MIT. See [LICENSE](LICENSE).
