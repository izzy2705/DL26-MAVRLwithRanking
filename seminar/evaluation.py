"""Evaluate feasible transition rewards and plan from the posterior mean."""
import numpy as np
import torch
from .feedback_data import tensor
from .frozen_lake import GAMMA

def random_return(lake, horizon=100):
    """Diskontierter GT-Return der uniform zufälligen Policy von S aus."""
    p = lake.P.mean(axis=1)                          #transitions with uniform action selection
    r = (lake.P * lake.R).sum(-1).mean(-1)           #expected reward with uniform action selection
    mass = lake.eye_s[lake.start].copy()
    total = 0.
    for t in range(horizon):
        total += GAMMA ** t * (mass @ r)
        mass = mass @ p
        mass[lake.terminal] = 0.
    return float(total)

@torch.no_grad()
def evaluate(lake, model):
    s, a, ns = np.indices(lake.P.shape)
    mean, logvar = model.encoder(tensor(lake.eye_s[s]), tensor(lake.eye_a[a]),
                                 tensor(lake.eye_s[ns]))
    mean = mean.squeeze(-1).numpy()
    std = (.5 * logvar.squeeze(-1)).exp().numpy()
    policy = lake.policy(mean)
    print("\nLearned policy:")
    print(policy.reshape(4, 4))

    print("\nEvaluation with learned reward:")
    print(lake.evaluate(policy))

    print("\nGround-truth reference:")
    print(lake.evaluate(lake.policy(lake.R)))

    print("\nTransitions under learned policy:")
    for s in lake.live:
        a = policy[s]
        for ns in range(lake.S):
            if lake.P[s, a, ns] > 0:
                print(
                    f"State {s:2d} -> {ns:2d} | "
                    f"Reward: {mean[s, a, ns]:+.4f}"
                )
    # Average incoming conditional means / standard deviations using P weights.
    # These are descriptive heatmaps, not the variance of a mixture distribution.
    weights = lake.P.sum(axis=(0, 1))
    print(mean[lake.live][:, :, :].std(axis=-1).max())      # sollte deutlich > 0 sein
    print(mean[14, 2, 15], mean[:, :, 5].mean()) # Ziel-Reward vs. Loch-Reward (Indizes bei der 4x4-Map: G=15, H=5, 7, 11, 12)

    def incoming(x):
        values = (lake.P * x).sum(axis=(0, 1))
        return np.divide(values, weights, out=np.full_like(values, np.nan), where=weights > 0)
    return dict(mean_map=incoming(mean), std_map=incoming(std), policy=policy,
                **lake.evaluate(policy))


def oracle(lake):
    return lake.evaluate(lake.policy(lake.R))
