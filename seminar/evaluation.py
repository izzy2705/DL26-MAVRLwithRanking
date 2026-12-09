"""Evaluate feasible transition rewards and plan from the posterior mean."""
import numpy as np
import torch
from .feedback_data import tensor


@torch.no_grad()
def evaluate(lake, model):
    s, a, ns = np.indices(lake.P.shape)
    mean, logvar = model.encoder(tensor(lake.eye_s[s]), tensor(lake.eye_a[a]),
                                 tensor(lake.eye_s[ns]))
    mean = mean.squeeze(-1).numpy()
    std = (.5 * logvar.squeeze(-1)).exp().numpy()
    policy = lake.policy(mean)
    # Average incoming conditional means / standard deviations using P weights.
    # These are descriptive heatmaps, not the variance of a mixture distribution.
    weights = lake.P.sum(axis=(0, 1))
    def incoming(x):
        values = (lake.P * x).sum(axis=(0, 1))
        return np.divide(values, weights, out=np.full_like(values, np.nan), where=weights > 0)
    return dict(mean_map=incoming(mean), std_map=incoming(std), policy=policy,
                **lake.evaluate(policy))


def oracle(lake):
    return lake.evaluate(lake.policy(lake.R))
