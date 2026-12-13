FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir -r requirements.txt

# See .dockerignore: no .env, .git, notebooks, essays or generated outputs in the image
COPY . .

# Non-root; generated blogs and images are written under /app/outputs and /app/images
RUN useradd --create-home --uid 10001 appuser && mkdir -p /app/outputs /app/images && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
  CMD python -c "import os,urllib.request as u; u.urlopen('http://127.0.0.1:%s/api/health' % os.environ.get('PORT','8000'))" || exit 1

CMD uvicorn app:app --host 0.0.0.0 --port ${PORT}
