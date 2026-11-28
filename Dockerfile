FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends curl unzip && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# NOTE: COPY with several directory sources flattens them — one COPY per
# directory, otherwise llama_studio/ lands as loose .py files in /app and
# `from llama_studio import ...` fails at startup (exit 1, restart loop).
COPY app.py ./
COPY llama_studio ./llama_studio
COPY templates ./templates
COPY static ./static
# llama-server is downloaded at runtime by the app (per-backend install),
# so the image stays small and backends update themselves.
VOLUME ["/app/data"]
EXPOSE 5000 1234
CMD ["python", "app.py"]
