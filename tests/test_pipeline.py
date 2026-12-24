import pytest


def test_vocabulary_matches_the_trained_weights(pipeline):
    assert pipeline.vocab.encoder_size == 19379


def test_explanation_does_not_repeat_the_prompt(pipeline):
    text = "Terrible quality. Broke after one day of use. Do not buy."
    explanation = pipeline.analyze(text).explanation
    assert explanation.startswith("the review uses")
    assert "<SEP>" not in explanation


def test_clear_reviews_get_the_right_sentiment(pipeline):
    assert pipeline.analyze("Terrible quality. Broke after one day. Waste of money.").sentiment == "Negative"
    assert pipeline.analyze("Absolutely amazing, best purchase ever. Highly recommended.").sentiment == "Positive"


def test_text_without_words_is_rejected(pipeline):
    with pytest.raises(ValueError, match="no words"):
        pipeline.analyze("!!! ???")
