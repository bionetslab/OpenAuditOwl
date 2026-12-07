# OpenAuditOwl

Headless paper/code reproducibility audits.

## Container Runtime

```bash
docker build -f container/Dockerfile -t openauditowl .
cp config.example.yaml config.yaml

docker run --rm -v "$PWD:/work" openauditowl \
  prepare --pdf /work/paper.pdf --repo /work/author-code --output /work/inputs/paper

docker run --rm \
  -v "$PWD/inputs/paper:/inputs/paper:ro" \
  -v "$PWD/reviews/paper:/outputs" \
  -v "$PWD/config.yaml:/config.yaml:ro" \
  -e OPENAI_API_BASE -e OPENAI_API_KEY \
  openauditowl run --paper /inputs/paper --output /outputs --config /config.yaml
```

The output folder must be empty unless you pass `--resume`.

```bash
apptainer build openauditowl.sif container/apptainer.def
apptainer exec openauditowl.sif openauditowl run --help
```

## License

MIT. See [LICENSE](LICENSE).
