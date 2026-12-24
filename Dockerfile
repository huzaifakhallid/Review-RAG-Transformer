FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
COPY review_rag review_rag
COPY models/encoder_best.pt models/decoder_rag.pt models/
COPY results/train_embeddings.pt results/
EXPOSE 8000
CMD ["uvicorn", "review_rag.api:app", "--host", "0.0.0.0", "--port", "8000"]
