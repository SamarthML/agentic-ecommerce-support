FROM python:3.12-slim AS base

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt


# --- The embedding model (79 MB). A separate stage, so curl and the archive stay out of the image. ---
FROM base AS model
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

# The URL, the SHA256 and the place all come from the installed chromadb. The cache mount
# survives a failed build, and each attempt continues where the last one stopped. An attempt
# ends only if almost nothing arrives for 60 seconds, so a slow connection is fine.
RUN --mount=type=cache,id=chroma-model,target=/download,sharing=locked \
    set -eu; \
    set -- $(python -c "from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2 as M; print(M.MODEL_DOWNLOAD_URL, M._MODEL_SHA256, M.DOWNLOAD_PATH / M.ARCHIVE_FILENAME)"); \
    url="$1"; sha="$2"; target="$3"; part="/download/$sha.part"; \
    verified() { [ -f "$part" ] && echo "$sha  $part" | sha256sum --check --status; }; \
    attempt=0; \
    until verified; do \
        attempt=$((attempt + 1)); \
        if [ "$attempt" -gt 30 ]; then echo "The model download failed 30 times." >&2; exit 1; fi; \
        echo "Attempt $attempt, already downloaded: $(stat -c %s "$part" 2>/dev/null || echo 0) bytes"; \
        if code=$(curl --fail --location --silent --show-error --connect-timeout 30 \
            --speed-limit 1000 --speed-time 60 --continue-at - \
            --write-out "%{http_code}" --output "$part" "$url"); then \
            verified || { echo "Wrong SHA256, starting again." >&2; rm -f "$part"; }; \
        elif [ "$code" = 416 ]; then \
            echo "Nothing left to download, but the SHA256 is wrong. Starting again." >&2; rm -f "$part"; \
        else \
            sleep 5; \
        fi; \
    done; \
    echo "SHA256 is correct."; \
    mkdir -p "$(dirname "$target")"; \
    cp "$part" "$target"; \
    python -c "from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2; ONNXMiniLM_L6_V2()(['x'])"; \
    rm "$target"


# --- The app ---
FROM base

# A normal user, so a bug in the app does not run as root.
RUN useradd --create-home app && mkdir /data /home/app/.cache && chown app:app /data /home/app/.cache
USER app

# Before the project code, so a code change does not repeat it. Without a network, this
# fails unless the app user can load the model from the image.
COPY --from=model --chown=app:app /root/.cache/chroma /home/app/.cache/chroma
RUN --network=none python -c "from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2; print('Embedding size:', len(ONNXMiniLM_L6_V2()(['x'])[0]))"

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
