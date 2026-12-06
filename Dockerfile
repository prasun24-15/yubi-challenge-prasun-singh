# VoxWarden — production container.
# The runtime is stdlib-only; test dependencies are hash-locked in requirements-dev.txt.
#
#   docker build -t voxwarden .
#   docker run --rm voxwarden                         # end-to-end demo on sample data (< 3 min)
#   docker run --rm voxwarden python -m pytest        # full test suite
#   docker run --rm -p 8080:8080 voxwarden python run.py --serve --host 0.0.0.0   # demo + dashboard
FROM python:3.10.15-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY requirements-dev.txt .
RUN pip install --require-hashes -r requirements-dev.txt

COPY . .

RUN useradd --create-home --uid 10001 auditor && chown -R auditor /app
USER auditor

EXPOSE 8080
CMD ["python", "run.py"]
