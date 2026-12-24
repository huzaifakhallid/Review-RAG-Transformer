import torch

from review_rag.model import MultiHeadAttention, SentenceEncoder


def test_vectors_have_unit_length():
    vectors = SentenceEncoder(vocab_size=50).embed([[2, 3, 4], [5]])
    torch.testing.assert_close(vectors.norm(dim=-1), torch.ones(2))


def test_padding_does_not_change_a_vector():
    encoder = SentenceEncoder(vocab_size=50)
    alone = encoder.embed([[2, 3, 4]])[0]
    padded = encoder.embed([[2, 3, 4], list(range(2, 40))])[0]
    torch.testing.assert_close(alone, padded, atol=1e-5, rtol=1e-4)


def test_attention_matches_pytorch():
    ours = MultiHeadAttention(16, 4, dropout=0).eval()
    theirs = torch.nn.MultiheadAttention(16, 4, batch_first=True).eval()
    projections = (ours.query, ours.key, ours.value)
    theirs.in_proj_weight.data = torch.cat([p.weight for p in projections]).detach()
    theirs.in_proj_bias.data = torch.cat([p.bias for p in projections]).detach()
    theirs.out_proj.load_state_dict(ours.output.state_dict())
    x, mask = torch.randn(2, 5, 16), torch.tensor([[True] * 5, [True] * 3 + [False] * 2])
    expected, _ = theirs(x, x, x, key_padding_mask=~mask)
    torch.testing.assert_close(ours(x, mask), expected, atol=1e-5, rtol=1e-4)
