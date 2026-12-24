FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
COPY data/reviews.csv data/
COPY models models
COPY review_rag review_rag
EXPOSE 8000
CMD ["uvicorn", "review_rag.api:app", "--host", "0.0.0.0", "--port", "8000"]
