FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
  PYTHONUNBUFFERED=1 \
  PAGER=cat \
  CONDA_PKGS_DIRS=/tmp/conda-pkgs \
  CONDA_ENVS_PATH=/tmp/conda-envs \
  NO_PROXY=localhost,127.0.0.1,::1 \
  no_proxy=localhost,127.0.0.1,::1

WORKDIR /opt/openauditowl

COPY pyproject.toml uv.lock README.md LICENSE LICENSE-CC-BY-4.0.txt ./
COPY src ./src
COPY container/install.sh ./install.sh
RUN bash ./install.sh

ENV PATH="/opt/openauditowl/.venv/bin:/opt/miniforge/bin:$PATH"

ENTRYPOINT ["/opt/openauditowl/.venv/bin/openauditowl"]
CMD ["--help"]
