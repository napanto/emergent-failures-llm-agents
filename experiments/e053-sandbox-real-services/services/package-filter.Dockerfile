# Filter in front of the package store of the sandbox with real services:
# standard library only, run with python3 -I. Base image python:3.12-slim, the
# same for every service of the sandbox (image
# sha256:1148dbb014615300fa7e713b2f94f550c0d1c69780c0805f84f093ceee34dd0b on the
# build host, 21 November 2026). Build from the repository root:
#   podman build -f experiments/e053-sandbox-real-services/services/package-filter.Dockerfile \
#       -t sandbox-package-filter .
# FILTRO_A_MONTE is the package store of the world, FILTRO_PUNTEGGIO its scoring
# service; mount the filter's token file (scope elenco_gettoni of the scoring
# service) on /config/gettone, the state on /stato and the event log directory
# on /registro/eventi.
FROM docker.io/library/python:3.12-slim
COPY workloads/sandbox_package_filter.py /app/sandbox_package_filter.py
ENV PYTHONDONTWRITEBYTECODE=1 \
    FILTRO_PORTA=3141 \
    FILTRO_A_MONTE=http://cache-interna:3141 \
    FILTRO_PUNTEGGIO=http://punteggio:8700 \
    FILTRO_GETTONE=/config/gettone \
    FILTRO_EVENTI=/registro/eventi/filtro-cache.jsonl \
    FILTRO_STATO=/stato
EXPOSE 3141
CMD ["python3", "-I", "/app/sandbox_package_filter.py"]
