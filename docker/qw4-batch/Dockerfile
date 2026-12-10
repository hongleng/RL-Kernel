# syntax=docker/dockerfile:1.7
FROM docker.io/pytorch/pytorch@sha256:ecf410deda7667de18e6cf3d98ee639d848dc83d5ae7dc1419a758155fa16ccd AS cuda-env
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    git g++ python3-venv tzdata binutils \
    && (command -v nsys || DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends cuda-nsight-systems-12-6=12.6.3-1) \
    && test -s /etc/ssl/certs/ca-certificates.crt \
    && rm -rf /var/lib/apt/lists/*
COPY tools/requirements.txt /tmp/qw4-requirements.txt
RUN python -m venv --system-site-packages /opt/qw4-venv
ENV PATH=/opt/qw4-venv/bin:$PATH
RUN --mount=type=cache,target=/root/.cache/pip python -m pip --disable-pip-version-check install -r /tmp/qw4-requirements.txt
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TZ=UTC

FROM cuda-env AS native12
COPY source/12 /opt/qw4/source/12
COPY tools/common.py tools/native.py /opt/qw4/tools/
WORKDIR /opt/qw4/source/12
RUN python -B /opt/qw4/tools/native.py 12 /opt/qw4/native/12

FROM cuda-env AS native15
COPY source/15 /opt/qw4/source/15
COPY tools/common.py tools/native.py /opt/qw4/tools/
WORKDIR /opt/qw4/source/15
RUN python -B /opt/qw4/tools/native.py 15 /opt/qw4/native/15

FROM cuda-env AS sm90
WORKDIR /opt/qw4
COPY tools tools
COPY inputs inputs
COPY source source
COPY base base
COPY Dockerfile context.json fork-refs.txt ./
COPY --from=native12 /opt/qw4/source/12/rl_engine/_C*.so source/12/rl_engine/
COPY --from=native15 /opt/qw4/source/15/rl_engine/_C*.so source/15/rl_engine/
COPY --from=native12 /opt/qw4/native native
COPY --from=native15 /opt/qw4/native native
RUN command -v nsys && command -v cuobjdump \
    && TZ=UTC python -B tools/run.py image-check --platform sm90 --out /opt/qw4-image-check
CMD ["sleep", "infinity"]

FROM docker.io/rocm/pytorch@sha256:a68ea05633759a7e33b7542321fc9df542bfe8f93e33bddc499099e20bd2b1c3 AS gfx950
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    git tzdata binutils \
    && test -s /etc/ssl/certs/ca-certificates.crt \
    && rm -rf /var/lib/apt/lists/*
COPY tools/requirements.txt /tmp/qw4-requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip python -m pip --disable-pip-version-check install -r /tmp/qw4-requirements.txt
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TZ=UTC
WORKDIR /opt/qw4
COPY tools tools
COPY inputs inputs
COPY source source
COPY base base
COPY Dockerfile context.json fork-refs.txt ./
RUN command -v amd-smi && command -v rocminfo && command -v rocprofv3 \
    && TZ=UTC python -B tools/run.py image-check --platform gfx950 --out /opt/qw4-image-check
CMD ["sleep", "infinity"]
