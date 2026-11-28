FROM rocker/r-ver:4.4.3

ARG RAP_COMMIT=unknown
LABEL org.opencontainers.image.title="robust-ap" \
      org.opencontainers.image.revision="${RAP_COMMIT}"

ENV DEBIAN_FRONTEND=noninteractive \
    RAP_COMMIT=${RAP_COMMIT} \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    HOME=/tmp \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_NO_CACHE=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:${PATH}

RUN apt-get update \
 && apt-get install -y --no-install-recommends make ca-certificates ffmpeg \
 && rm -rf /var/lib/apt/lists/*

RUN install2.r --error --skipinstalled irace \
 && ln -s "$(Rscript -e 'cat(system.file(package = "irace", "bin", "irace", mustWork = TRUE))')" /usr/local/bin/irace \
 && irace --version

COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /usr/local/bin/uv
COPY requirements.lock /tmp/requirements.lock
RUN uv venv --python 3.12.3 /opt/venv \
 && uv pip install --python /opt/venv/bin/python -r /tmp/requirements.lock \
 && chmod -R a+rX /opt/python /opt/venv

WORKDIR /work
COPY . .
RUN mkdir -p data results logs && chmod -R a+rX /work
