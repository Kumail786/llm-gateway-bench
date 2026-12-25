# Gateway image. Also used for the mock provider in docker-compose.yml.
FROM python:3.12-slim AS build
WORKDIR /src
RUN pip install --no-cache-dir uv==0.9.*
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN uv pip install --system --no-cache ".[redis]"

FROM python:3.12-slim
RUN useradd --create-home --uid 10001 app
COPY --from=build /usr/local /usr/local
WORKDIR /app
COPY configs ./configs
USER app
EXPOSE 8080
HEALTHCHECK --interval=10s --timeout=3s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=2)"
# On SIGTERM uvicorn stops accepting, lets open streams finish (up to --graceful-timeout), then exits.
STOPSIGNAL SIGTERM
ENTRYPOINT ["python", "-m", "gateway", "--host", "0.0.0.0", "--port", "8080"]
CMD ["--config", "configs/compose.yaml", "--workers", "2"]
