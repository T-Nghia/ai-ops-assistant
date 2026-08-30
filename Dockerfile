FROM python:3.12-slim

# curl cần cho HEALTHCHECK; không cần build-essential/libpq-dev vì
# psycopg[binary] đã kèm sẵn wheel biên dịch trước.
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY data ./data

# Chạy bằng user thường, không phải root — nguyên tắc cơ bản khi container
# hóa bất kỳ service nào expose ra ngoài.
RUN useradd --create-home --uid 1000 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
