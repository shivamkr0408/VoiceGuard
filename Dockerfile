FROM python:3.11.9-slim-bookworm@sha256:8fb099199b9f2d70342674bd9dbccd3ed03a258f26bbd1d556822c6dfc60c317

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md SUBMISSION.md ./
COPY src/ ./src/
COPY tests/ ./tests/

RUN groupadd --system voiceguard \
    && useradd --system --gid voiceguard --home-dir /app --no-create-home voiceguard \
    && mkdir -p /app/data /app/reports \
    && chown -R voiceguard:voiceguard /app

USER voiceguard

CMD ["python", "-m", "src.cli", "run", "--n", "10000", "--seed", "42"]
