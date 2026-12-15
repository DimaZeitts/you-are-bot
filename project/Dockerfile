FROM python:3.12.10-slim-bookworm AS runtime
ENV PYTHONPATH=/app/src PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HOME=/home/app/.cache/huggingface
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* && useradd --create-home --uid 10001 app \
    && install -d -o app -g app /home/app/.cache/huggingface
WORKDIR /app
COPY deploy/requirements*.lock ./deploy/
RUN pip install --no-cache-dir -r deploy/requirements.lock
COPY src/ ./src/
COPY configs/ ./configs/
USER app
CMD ["uvicorn", "youarebot.api:app", "--host", "0.0.0.0", "--port", "8000"]

FROM runtime AS competition
USER root
RUN pip install --no-cache-dir -r deploy/requirements-competition.lock
USER app

FROM runtime AS demo
