import json

import pytest
from fastapi.testclient import TestClient

from review_rag.answer import LLMError
from review_rag.api import app


class FakeLLM:
    """Quotes the first review it is given."""

    def complete(self, system: str, user: str) -> str:
        review = json.loads(user.split("Reviews: ", 1)[1])[0]
        quote = " ".join(review["text"].split()[:5])
        return json.dumps({"claims": [{"text": "A claim.", "review_id": review["id"], "quote": quote}]})


class BrokenLLM:
    def complete(self, system: str, user: str) -> str:
        raise LLMError("LLM request failed: ConnectError")


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_search(client):
    response = client.post("/search", json={"query": "waterproof phone case", "k": 3})
    assert response.status_code == 200
    assert len(response.json()) == 3


def test_ask_cites_a_returned_source(client):
    client.app.state.llm = FakeLLM()
    body = client.post("/ask", json={"query": "is the coffee maker easy to clean", "k": 3}).json()
    assert body["rejected"] == []
    assert body["claims"][0]["review_id"] in {source["id"] for source in body["sources"]}


def test_ask_reports_an_unavailable_llm(client):
    client.app.state.llm = BrokenLLM()
    assert client.post("/ask", json={"query": "is it good"}).status_code == 502


@pytest.mark.parametrize(
    "body", [{}, {"query": ""}, {"query": "?!"}, {"query": "good", "k": 0}, {"query": "good", "category": "Books"}]
)
@pytest.mark.parametrize("path", ["/search", "/ask"])
def test_bad_input_is_rejected(client, path, body):
    assert client.post(path, json=body).status_code == 422
