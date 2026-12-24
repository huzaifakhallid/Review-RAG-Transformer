# Review RAG Transformer

A retrieval-augmented generation (RAG) service for product reviews. It classifies a review, finds similar
ones, and generates a short explanation. The API returns the retrieved reviews as sources, so the search
can be checked.

The transformer encoder and decoder are written from scratch in PyTorch, with no pretrained models and no
`nn.Transformer`. The service runs on a CPU, on your own machine, with no external API calls.

**Built with** Python, PyTorch, scikit-learn, FastAPI, pytest, Docker and GitHub Actions.

## How it works

```mermaid
flowchart LR
    A[Review text] --> B[Transformer encoder<br/>sentiment and length]
    A --> C[TF-IDF search<br/>25,198 reviews]
    B --> D[Prompt]
    C --> D
    D --> E[Transformer decoder<br/>explanation]
    C --> F[Sources]
    B --> G[JSON response]
    E --> G
    F --> G
```

| Part | File |
|---|---|
| Tokenizer, vocabulary and decoder prompt | `review_rag/text.py` |
| Multi-head attention, encoder, decoder, generation | `review_rag/model.py` |
| Search | `review_rag/retrieval.py` |
| Full pipeline | `review_rag/pipeline.py` |
| REST API | `review_rag/api.py` |
| Evaluation | `evaluate.py` |
| Training, with all original outputs | `23i-2508_NLP_Assignment2.ipynb` |

## Run it

Python 3.13:

```bash
pip install -r requirements.txt
uvicorn review_rag.api:app
```

Or with Docker:

```bash
docker build -t review-rag .
docker run -p 8000:8000 review-rag
```

Then:

```bash
curl -X POST localhost:8000/analyze -H "Content-Type: application/json" \
  -d '{"text": "The phone case cracked after one week and the buttons stopped working.", "k": 2}'
```

The response has `sentiment`, `confidence`, `length`, `explanation` and `sources`. Each source has its id, text,
category, sentiment and similarity score. Interactive API docs are at `/docs`.

## Results

`python evaluate.py` recomputes these from the saved weights on 5,400 held-out reviews.

### Search: the first version matched mood, not topic

The first version searched with the encoder's `<CLS>` embeddings. The encoder was trained to predict sentiment
and length, so its nearest neighbours were often reviews about unrelated products. TF-IDF fixed this.

| Search method (top 5) | Same product category | Same sentiment |
|---|---|---|
| Random | 33.2% | 68.9% |
| `<CLS>` embeddings (first version) | 38.6% | 74.7% |
| **TF-IDF (current)** | **84.5%** | **75.6%** |

### Generation: retrieval did not help

| Decoder | Test perplexity (lower is better) |
|---|---|
| No retrieval | **3.10** |
| RAG with `<CLS>` search | 3.16 |
| RAG with TF-IDF search | 3.16 |

Better search did not change this. The decoder learned from template explanations built only from the review
and its rating, so a retrieved review adds nothing it needs. The decoder was also not retrained on TF-IDF results.
Showing a benefit would need explanations that depend on the retrieved reviews.

### Classification

| Measure | Value |
|---|---|
| Sentiment accuracy | 72.1% |
| Sentiment macro-F1 | 0.495 |
| Accuracy of always answering "Positive" | 81.9% |

82% of the reviews are positive. The model was trained with class weights to find the negative and neutral ones,
which lowers its overall accuracy.

## Limits

- Explanations follow a fixed template and can name a word that is not in the review. Use the sources, not the
  explanation, as evidence.
- Some template words were missing from the training vocabulary, so explanations can contain `<UNK>`.
- TF-IDF matches words, not meaning, so it misses synonyms.
- Trained on English Amazon reviews from three categories: Sports, Cell Phones, and Home and Kitchen.

## Development

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```

The tests cover causal masking, padding, search, the full pipeline and the API, using the real saved weights.
