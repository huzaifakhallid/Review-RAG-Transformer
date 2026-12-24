import json

import httpx
import pytest

from review_rag.answer import LLM, Claim, LLMError, answer, is_supported
from review_rag.search import Review

REVIEWS = [
    Review(7, "The battery lasts two days. It charges quickly!", 5, "Cell Phones and Accessories", 1.0),
    Review(9, "Broke after a week.", 1, "Cell Phones and Accessories", 0.9),
]


def fake_llm(content: str, status: int = 200) -> LLM:
    def reply(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"choices": [{"message": {"content": content}}]})

    return LLM("http://llm.test/v1", "test-model", "key", httpx.MockTransport(reply))


@pytest.mark.parametrize(
    ("review_id", "quote", "supported"),
    [
        (7, "battery lasts two days", True),
        (7, "Lasts two days, it charges", True),
        (7, "battery lasts three days", False),
        (9, "battery lasts two days", False),
        (404, "battery lasts two days", False),
        (7, "two days", False),
        (7, "attery lasts two days", False),
    ],
)
def test_quote_check(review_id, quote, supported):
    claim = Claim(text="x", review_id=review_id, quote=quote)
    assert is_supported(claim, {review.id: review for review in REVIEWS}) is supported


def test_unsupported_claims_are_separated():
    claims = [
        {"text": "It lasts two days.", "review_id": 7, "quote": "The battery lasts two days"},
        {"text": "It is waterproof.", "review_id": 7, "quote": "fully waterproof to 10 metres"},
    ]
    result = answer("Is the battery good?", REVIEWS, fake_llm(json.dumps({"claims": claims})))
    assert [claim.text for claim in result.claims] == ["It lasts two days."]
    assert [claim.text for claim in result.rejected] == ["It is waterproof."]


@pytest.mark.parametrize(("content", "status"), [("not json", 200), ('{"claims": [{}]}', 200), ("{}", 500)])
def test_bad_llm_replies_raise(content, status):
    with pytest.raises(LLMError):
        answer("Is it good?", REVIEWS, fake_llm(content, status))


def test_request_sent_to_the_llm():
    seen = {}

    def reply(request: httpx.Request) -> httpx.Response:
        seen.update(url=str(request.url), auth=request.headers["authorization"], body=json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"claims": []}'}}]})

    answer("Is it good?", REVIEWS, LLM("http://llm.test/v1", "test-model", "key", httpx.MockTransport(reply)))
    assert seen["url"] == "http://llm.test/v1/chat/completions"
    assert seen["auth"] == "Bearer key"
    assert seen["body"]["model"] == "test-model"
    assert "Broke after a week." in seen["body"]["messages"][1]["content"]
