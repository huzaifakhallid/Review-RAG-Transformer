# Review RAG Transformer

Ask a question about products and get an answer backed by real customer reviews. Every claim must quote the
review it came from. Code checks the quote, and claims that fail the check are kept apart.

- **Hybrid search** over 35,998 reviews: TF-IDF for matching words, plus a transformer encoder written and
  trained from scratch in PyTorch for related meaning.
- **Checked citations:** a quote must appear word for word in the cited review.
- **Runs on your own machine:** the default LLM server is Ollama, so no data has to leave it. Any
  OpenAI-compatible server works.

**Built with** Python, PyTorch, scikit-learn, FastAPI, Docker, pytest and GitHub Actions.

## How it works

```mermaid
flowchart LR
    Q[Question] --> L[TF-IDF<br/>same words]
    Q --> T[Transformer encoder<br/>related meaning]
    L --> H[Combined score]
    T --> H
    H --> R[Top reviews]
    R --> M[LLM<br/>claims with quotes]
    M --> C{Is the quote in<br/>the cited review?}
    C -->|yes| A[claims]
    C -->|no| X[rejected]
```

| File | What it does |
|---|---|
| `review_rag/model.py` | Multi-head attention and the sentence encoder |
| `review_rag/train.py` | Contrastive training |
| `review_rag/search.py` | Hybrid search |
| `review_rag/answer.py` | LLM call and citation check |
| `review_rag/api.py` | REST API |
| `evaluate.py` | Search evaluation |

## Run it

You need Python 3.13 and [Ollama](https://ollama.com).

```bash
ollama pull llama3.2:3b
pip install -r requirements.txt
uvicorn review_rag.api:app
```

```bash
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"query": "Do phone cases protect the screen when dropped?", "category": "Cell Phones and Accessories"}'
```

| Endpoint | Returns |
|---|---|
| `POST /ask` | `claims`, `rejected` and `sources` |
| `POST /search` | The best matching reviews. Needs no LLM |
| `GET /health` | Service status |

Interactive docs are at `/docs`. To use another LLM server, set these:

| Variable | Default |
|---|---|
| `LLM_BASE_URL` | `http://localhost:11434/v1` |
| `LLM_MODEL` | `llama3.2:3b` |
| `LLM_API_KEY` | `ollama` |

With Docker, where the container has to reach Ollama on the host:

```bash
docker build -t review-rag .
docker run -p 8000:8000 --add-host=host.docker.internal:host-gateway \
  -e LLM_BASE_URL=http://host.docker.internal:11434/v1 review-rag
```

## Results

The test uses 3,550 reviews that were not used in training. Each is cut in half, and the first half is the query.
The task is to find its own second half among all 3,550.

| Search | Found first | Found in top 10 | MRR |
|---|---|---|---|
| TF-IDF only | 21.0% | 44.0% | 0.286 |
| Transformer only | 13.5% | 40.1% | 0.222 |
| **Hybrid** | **22.8%** | **50.0%** | **0.321** |

The transformer is weaker alone, but it finds reviews that word matching misses, so the two work best together.
Run `python evaluate.py` to repeat this.

**How the encoder is trained:** each training review is cut into two parts, and the encoder learns to place the two
parts of one review closer together than parts of different reviews. `python -m review_rag.train` takes about six
minutes on a two-core CPU.

## Design decisions

- **TF-IDF stays.** A small encoder trained on 25,000 reviews does not beat it alone, so the encoder adds to it.
- **Citations are checked by code, not by a second model.** The rule is simple to explain and cannot be talked round.
- **Rejected claims are returned, not hidden,** so a caller can see how often the LLM strays from its sources.

## Limits

- The citation check proves the quote is real. It does not prove that the claim follows from it.
- Answer quality depends on the LLM and has not been measured. Only search has.
- The search test measures finding related text, not answering real user questions.
- The encoder reads only the first 64 words of a review.
- The reviews are in English and cover three categories: sports, cell phones, and home and kitchen. They do not name
  the product, so answers are about kinds of product, not specific models.

## Development

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```

One test checks the attention code against PyTorch's own implementation.

The reviews come from the [Amazon product data](https://jmcauley.ucsd.edu/data/amazon/) collected by Julian McAuley,
UC San Diego. `data/prepare.py` builds the dataset.
