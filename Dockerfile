FROM python:3.11-slim

WORKDIR /app

# git is needed only if you run app.parse inside the container to record commit hashes.
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# Install CPU-only PyTorch first to avoid pulling multi-GB CUDA wheels into the image.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --no-cache-dir -r requirements.txt

COPY app/ app/
COPY eval/ eval/
COPY ui/ ui/
COPY pyproject.toml .

EXPOSE 8000

# Default command runs the FastAPI backend.
# Override CMD to launch Streamlit UI from the same image (see docker-compose.yml).
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
