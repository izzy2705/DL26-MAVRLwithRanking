import itertools
import math
import torch
from vendor.mavrl.feedback.rank import RankingModule, ranking_log_prob, pairwise_log_score
from vendor.mavrl.feedback.pref import PreferenceModule


def test_normalization():
    for k in (2, 3, 4):
        scores = torch.linspace(-1., 1., k, dtype=torch.float64)
        orders = torch.tensor(list(itertools.permutations(range(k))))
        s = scores.expand(len(orders), -1)
        assert torch.allclose(ranking_log_prob(s, 2., orders).exp().sum(), torch.tensor(1., dtype=s.dtype))


def test_equal_scores():
    k = 4
    x = torch.zeros(1, k)
    rank = torch.arange(k)[None, :]
    assert torch.allclose(ranking_log_prob(x, 2., rank), torch.tensor([-math.lgamma(k+1)]))


def test_k2_matches_upstream():
    r = torch.tensor([[[1., 3.], [2., 4.]], [[4., 1.], [0., 2.]]])
    valid = torch.ones_like(r, dtype=torch.bool)
    ranking = torch.tensor([[0, 1], [1, 0]])
    labels = torch.tensor([1, 0])
    beta = torch.tensor(2.)
    pref = PreferenceModule()(r, valid, beta, labels)
    direct = RankingModule()(r, valid, beta, ranking)
    pair = RankingModule(pairwise=True)(r, valid, beta, ranking)
    assert torch.allclose(pref, direct) and torch.allclose(direct, pair)


def test_gradient_and_mask():
    r = torch.randn(2, 3, 4, requires_grad=True)
    valid = torch.ones_like(r, dtype=torch.bool)
    valid[..., -1] = False
    ranking = torch.tensor([[1, 0, 2], [2, 0, 1]])
    loss = RankingModule()(r, valid, torch.tensor(2.), ranking)
    loss.backward()
    assert torch.isfinite(r.grad).all()
    assert (r.grad[..., -1] == 0).all()
