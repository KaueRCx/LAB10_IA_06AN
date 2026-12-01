FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models \
    VDB_DATA_DIR=/data \
    VDB_HOST=0.0.0.0 \
    VDB_PORT=8000

WORKDIR /app

# PyTorch versão CPU (imagem bem menor que a com CUDA)
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app ./app

# Baixa o modelo durante o build para rodar offline depois
ARG VDB_MODEL_NAME=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
ENV VDB_MODEL_NAME=${VDB_MODEL_NAME}
RUN python -c "import os; from sentence_transformers import SentenceTransformer; SentenceTransformer(os.environ['VDB_MODEL_NAME'])"

VOLUME ["/data"]
EXPOSE 8000
CMD ["python", "-m", "app.cli", "serve"]
