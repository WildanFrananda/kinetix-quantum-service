FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir --require-hashes -r requirements.txt

FROM base AS dev

# hadolint ignore=DL3008
RUN apt-get update && apt-get install -y --no-install-recommends \
    openssl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-dev.txt ./
RUN pip install --no-cache-dir --require-hashes -r requirements-dev.txt

RUN useradd --system --uid 10001 --create-home --shell /usr/sbin/nologin kinetix \
    && chown -R kinetix:kinetix /app

USER 10001:10001

FROM base AS prod

ARG SERVICE_VERSION=
ENV KINETIX_SERVICE_VERSION=${SERVICE_VERSION}

COPY VERSION ./
COPY quantum ./quantum
COPY migrations ./migrations
COPY domain ./domain
COPY application ./application
COPY infrastructure ./infrastructure

RUN useradd --system --uid 10001 --create-home --shell /usr/sbin/nologin kinetix \
    && chown -R kinetix:kinetix /app

USER 10001:10001

EXPOSE 50062 8016

HEALTHCHECK --interval=10s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8016/health/ready', timeout=4).status == 200 else 1)"]

CMD ["python", "-m", "infrastructure.bootstrap.main"]
