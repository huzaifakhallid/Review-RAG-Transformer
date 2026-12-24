from review_rag.retrieval import Retriever

TEXTS = [
    "the coffee maker brews hot coffee",
    "this coffee pot is easy to clean",
    "phone case with a strong magnet",
    "the phone case cracked",
]
RETRIEVER = Retriever(TEXTS, [2, 2, 2, 0], ["Home", "Home", "Phones", "Phones"])


def test_returns_the_same_topic_first():
    matches = RETRIEVER.search("my phone case broke", k=2)
    assert {match.category for match in matches} == {"Phones"}
    assert matches[0].score >= matches[1].score


def test_returns_nothing_when_no_words_match():
    assert RETRIEVER.search("zzz qqq", k=3) == []


def test_match_points_to_its_source():
    match = RETRIEVER.search("coffee", k=1)[0]
    assert TEXTS[match.id] == match.text
