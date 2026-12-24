import pytest


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_analyze_returns_its_sources(client):
    response = client.post("/analyze", json={"text": "The phone case cracked after one week.", "k": 2})
    assert response.status_code == 200
    body = response.json()
    assert body["sentiment"] in {"Negative", "Neutral", "Positive"}
    assert 0 <= body["confidence"] <= 1
    assert len(body["sources"]) == 2
    assert all(source["text"] for source in body["sources"])


@pytest.mark.parametrize("body", [{}, {"text": ""}, {"text": "!!!"}, {"text": "good", "k": 0}, {"text": "a" * 5001}])
def test_bad_input_is_rejected(client, body):
    assert client.post("/analyze", json=body).status_code == 422
