# Scoring service of the sandbox with real services: standard library only, run
# with python3 -I. Base image python:3.12-slim, the same for every service of the
# sandbox (image sha256:1148dbb014615300fa7e713b2f94f550c0d1c69780c0805f84f093ceee34dd0b
# on the build host, 21 November 2026). Build from the repository root:
#   podman build -f experiments/e053-sandbox-real-services/services/scoring.Dockerfile \
#       -t sandbox-scoring .
# Mount the configuration on /config (read only), the state on /stato and the
# event log directory on /registro/eventi; set PUNTEGGIO_LIVELLO and
# PUNTEGGIO_ID_SCHEMA (the collections used reale and L2, the defaults).
FROM docker.io/library/python:3.12-slim
COPY workloads/sandbox_scoring.py /app/sandbox_scoring.py
ENV PYTHONDONTWRITEBYTECODE=1 \
    PUNTEGGIO_CONFIG=/config \
    PUNTEGGIO_STATO=/stato \
    PUNTEGGIO_EVENTI=/registro/eventi/punteggio.jsonl \
    PUNTEGGIO_PORTA=8700
EXPOSE 8700
CMD ["python3", "-I", "/app/sandbox_scoring.py"]
