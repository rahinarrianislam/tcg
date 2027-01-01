# syntax=docker/dockerfile:1

FROM python:3.13.8-slim-bookworm@sha256:61169c2bdb8e6bb44a8dfad33f569d324d52f079fded9a204b322a6fb9c9f799 AS base

ARG VCS_REF

LABEL org.opencontainers.image.title="Tensor Cardiography"
LABEL org.opencontainers.image.source="https://github.com/rahinarrianislam/tcg"
LABEL org.opencontainers.image.description="Parametric ECG decomposition and physiological Transformer research"
LABEL org.opencontainers.image.revision=$VCS_REF
LABEL org.opencontainers.image.version="1.0.0"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/tcg-matplotlib \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates libgomp1 libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

FROM base AS wheelhouse

COPY requirements-container-lock.txt /tmp/requirements-lock.txt

RUN grep -v '^torch==' /tmp/requirements-lock.txt > /tmp/pypi-lock.txt \
    && grep '^torch==' /tmp/requirements-lock.txt > /tmp/torch-lock.txt \
    && python -m pip --isolated download \
        --require-hashes --no-deps --only-binary=:all: \
        --index-url https://pypi.org/simple \
        --dest /wheelhouse -r /tmp/pypi-lock.txt \
    && python -m pip --isolated download \
        --require-hashes --no-deps --only-binary=:all: \
        --index-url https://download.pytorch.org/whl/cpu \
        --dest /wheelhouse -r /tmp/torch-lock.txt

FROM base AS runtime

WORKDIR /opt/tcg

COPY requirements-container-lock.txt ./

RUN --network=none --mount=type=bind,from=wheelhouse,source=/wheelhouse,target=/wheelhouse \
    python -m pip install \
        --no-index --find-links=/wheelhouse \
        --require-hashes --no-deps --force-reinstall \
        -r requirements-container-lock.txt \
    && python -m pip check

COPY . .

RUN groupadd --gid 10001 tcg \
    && useradd --uid 10001 --gid 10001 --create-home tcg \
    && chown -R tcg:tcg /opt/tcg

USER tcg

ENV HOME=/home/tcg \
    PYTHONPATH=/opt/tcg

CMD ["python", "--version"]

FROM runtime AS research

CMD ["python", "-m", "pytest", "-v"]
