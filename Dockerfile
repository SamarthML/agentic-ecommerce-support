FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# A normal user, so a bug in the app does not run as root.
RUN useradd --create-home app && mkdir /data && chown app /data
USER app

# Download the local embedding model now, so the container starts without a download.
RUN python -c "from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2; ONNXMiniLM_L6_V2()(['x'])"

# .dockerignore lets only these files in. .env never enters the image.
COPY app ./app
COPY data/policies ./data/policies

# Inside a container 127.0.0.1 would only be the container itself. compose.yaml publishes
# the port on the host's 127.0.0.1 only.
ENV APP_HOST=0.0.0.0 APP_DATA_DIR=/data
VOLUME /data
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

# First start: create the demo shop. Every start: bring the policy index up to date.
CMD ["sh", "-c", "([ -f \"$APP_DATA_DIR/store.db\" ] || python -m app.db.seed) && python -m app.rag.ingest && exec python -m app.main"]
