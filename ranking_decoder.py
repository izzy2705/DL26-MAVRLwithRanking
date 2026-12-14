"""
standalone ranking likelihood implementation using the vendored MAVRL package
New MAVRL feedback head. Installed as mavrl/feedback/rank.py
"""
import torch
import torch.nn.functional as F
from vendor.mavrl.feedback.base import FeedbackModule
from vendor.mavrl.feedback._aggregate import aggregate_rewards


def ordered_logits(scores, beta, ranking):
    return (beta * scores).gather(-1, ranking.long())


def ranking_log_prob(scores, beta, ranking):
    """Log probability of one complete ranking per batch item."""
    z = ordered_logits(scores, beta, ranking)
    denominators = torch.logcumsumexp(z.flip(-1), dim=-1).flip(-1)
    return (z - denominators)[..., :-1].sum(-1)


def pairwise_log_score(scores, beta, ranking):
    """Composite BT log-likelihood, scaled to K-1 comparisons per ranking."""
    z = ordered_logits(scores, beta, ranking)
    k = z.shape[-1]
    i, j = torch.triu_indices(k, k, offset=1, device=z.device)
    return F.logsigmoid(z[..., i] - z[..., j]).mean(-1) * (k - 1)


class RankingModule(FeedbackModule):
    def __init__(self, normalize_by_length=True, pairwise=False):
        super().__init__()
        self.normalize_by_length = normalize_by_length
        self.pairwise = pairwise

    def forward(self, reward_samples, valid, beta, ranking):
        scores = aggregate_rewards(reward_samples, valid, self.normalize_by_length)
        fn = pairwise_log_score if self.pairwise else ranking_log_prob
        return -fn(scores, beta, ranking).mean()
