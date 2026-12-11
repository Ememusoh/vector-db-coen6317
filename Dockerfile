# Reproducible environment for every experiment in the report.
#
#   docker build -t vdb-filtered .
#   docker run --rm -v "$PWD/data:/app/datasets" -v "$PWD/indexes:/app/indexes" \
#              -v "$PWD/results:/app/results" vdb-filtered --quick --datasets sift
#
# Arguments after the image name go to scripts/reproduce.sh (default: all five
# datasets at full size, several hours). Mount datasets/, indexes/ and results/
# so downloads, indexes and outputs survive the container.
FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-lock.txt .
RUN pip install --no-cache-dir -r requirements-lock.txt

COPY . .
ENV PYTHON=/usr/local/bin/python \
    NUMBA_CACHE_DIR=/tmp/numba \
    PYTHONUNBUFFERED=1
RUN python -m pytest -q

ENTRYPOINT ["scripts/reproduce.sh"]
CMD []
