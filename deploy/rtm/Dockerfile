FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
WORKDIR /app

COPY deploy/rtm/requirements.lock /tmp/rtm-requirements.lock
RUN python -m pip install --only-binary=:all: --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 \
 && python -m pip install --require-hashes --only-binary=:all: --no-cache-dir -r /tmp/rtm-requirements.lock \
 && python -m pip check \
 && rm /tmp/rtm-requirements.lock
COPY deploy/rtm/schema-requirements.lock /tmp/schema-requirements.lock
RUN python -m pip install --require-hashes --only-binary=:all: --no-cache-dir -r /tmp/schema-requirements.lock \
 && python -m pip check \
 && rm /tmp/schema-requirements.lock

COPY rtm_service/ /app/rtm_service/
COPY rtm_model/ /app/rtm_model/
COPY research/runtime/ /app/research/runtime/
COPY research/models/addressed.pt research/models/rtm-persistent-sparse.safetensors \
     research/models/rtm-paired-revision.safetensors /app/research/models/
COPY research/results/rtm-autoresearch-145.json \
     research/results/rtm-autoresearch-182.json \
     research/results/rtm-autoresearch-183.json \
     research/results/rtm-autoresearch-191.json \
     research/results/rtm-autoresearch-193.json \
     research/results/rtm-autoresearch-193-cohort.json \
     research/results/rtm-autoresearch-193-development.json \
     research/results/rtm-autoresearch-194.json \
     research/results/rtm-autoresearch-194-past.json /app/research/results/

RUN mkdir -p /var/lib/rtm && chown 10001:10001 /var/lib/rtm
USER 10001:10001
EXPOSE 8787
HEALTHCHECK --interval=30s --timeout=3s --start-period=90s \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8787/readyz', timeout=2).close()"]
ENTRYPOINT ["python", "-m", "rtm_service"]
CMD ["serve", "--host", "0.0.0.0", "--db", "/var/lib/rtm/ledger.sqlite3", "--checkpoint", "/opt/model", "--token-file", "/run/secrets/rtm-token"]
