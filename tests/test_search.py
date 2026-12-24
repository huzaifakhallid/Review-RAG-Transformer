import pytest

from review_rag.data import load_reviews, split
from review_rag.search import HybridSearch


def test_finds_reviews_about_the_question(search):
    results = search.search("does the coffee maker keep coffee hot", k=5)
    assert len(results) == 5
    assert all("coffee" in review.text.lower() for review in results)
    assert [r.score for r in results] == sorted((r.score for r in results), reverse=True)


def test_category_filter(search):
    results = search.search("easy to clean", k=10, category="Sports and Outdoors")
    assert len(results) == 10
    assert {review.category for review in results} == {"Sports and Outdoors"}


def test_id_points_to_the_review(search):
    review = search.search("phone case with a belt clip", k=1)[0]
    assert search.reviews.review_text[review.id] == review.text


def test_query_without_words_is_rejected(search):
    with pytest.raises(ValueError, match="no words"):
        search.search("?!", k=3)


def test_stale_embeddings_are_rejected(search):
    with pytest.raises(ValueError, match="do not match"):
        HybridSearch(search.reviews, search.vocab, search.encoder, search.embeddings[:-1])


def test_splits_do_not_overlap():
    texts = [set(part.review_text) for part in split(load_reviews())]
    assert not (texts[0] & texts[1] or texts[0] & texts[2] or texts[1] & texts[2])
