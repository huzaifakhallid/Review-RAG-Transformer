import torch

from review_rag.model import Decoder, ReviewClassifier


def test_decoder_cannot_see_future_tokens():
    decoder = Decoder(vocab=50).eval()
    ids = torch.randint(6, 50, (1, 10))
    changed = ids.clone()
    changed[0, 7:] = 6 + (changed[0, 7:] - 5) % 44
    assert not torch.equal(ids, changed)
    torch.testing.assert_close(decoder(ids)[:, :7], decoder(changed)[:, :7])


def test_padding_does_not_change_the_classification():
    classifier = ReviewClassifier(vocab=50).eval()
    ids = torch.randint(6, 50, (1, 10))
    padded = torch.cat([ids, torch.zeros(1, 20, dtype=torch.long)], dim=1)
    for short, long in zip(classifier(ids), classifier(padded), strict=True):
        torch.testing.assert_close(short, long, atol=1e-5, rtol=1e-4)
