FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends curl unzip && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py llama_studio/ templates/ static/ ./
# llama-server is downloaded at runtime by the app (per-backend install),
# so the image stays small and backends update themselves.
VOLUME ["/app/data"]
EXPOSE 5000 1234
CMD ["python", "app.py"]
