"""Own batch adapter, using upstream simulators for existing feedback types."""
import numpy as np
import torch
from vendor.mavrl.types import DataKey as D, FeedbackType as F
from vendor.mavrl.feedback import pref, rate, stop
from vendor.mavrl.feedback._aggregate import aggregate_rewards
from .frozen_lake import GAMMA

TYPES = (F.PREF, F.DEMO, F.RATE, F.STOP, F.RANK)
NAMES = dict(zip(TYPES, ('Preferences', 'Demonstrations', 'Ratings', 'Stops', 'Rankings')))
MAX_BUDGET = 200
DTYPE = torch.float64


def tensor(x):
    return torch.as_tensor(x, dtype=DTYPE)


def stack(items):
    return {key: np.stack([item[key] for item in items]) for key in items[0]}


def make_bank(lake, seed=42, k=3, capacity=MAX_BUDGET, length=8):
    if k < 2 or capacity < 1:
        raise ValueError('Need K >= 2 and a nonempty bank')
    bank = {}
    for index, fb in enumerate(TYPES):
        rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
        g = torch.Generator().manual_seed(seed * 10 + index)
        if fb == F.DEMO:
            # One observed expert action counts as one annotation.
            raw = stack([lake.segment(rng, 1, expert=True) for _ in range(capacity)])
            raw = {key: x[:, 0] for key, x in raw.items()}
        elif fb in (F.PREF, F.RANK):
            count = 2 if fb == F.PREF else k
            raw = stack([stack([lake.segment(rng, length) for _ in range(count)])
                         for _ in range(capacity)])
        else:
            raw = stack([lake.segment(rng, length) for _ in range(capacity)])

        # Rewards are used to simulate annotations, never included in model input.
        rews = tensor(raw['rewards'])
        valid = torch.as_tensor(raw['valid'], dtype=torch.bool)
        beta = tensor(5.)
        batch = {
            D.OBS: tensor(lake.eye_s[raw['s']]),
            D.NEXT_OBS: tensor(lake.eye_s[raw['ns']]),
            D.ACTS: torch.as_tensor(raw['a'][..., None], dtype=torch.long),
            D.NEXT_ACTS: torch.as_tensor(raw['na'][..., None], dtype=torch.long),
            D.ACT_FEATS: tensor(lake.eye_a[raw['a']]),
            D.VALID: valid,
            D.TERMINAL: torch.as_tensor(raw['terminal'], dtype=torch.bool),
        }
        if fb == F.PREF:
            batch[D.PREFERENCE] = pref.sample(rews, valid, beta, normalize_by_length=False, generator=g)
        elif fb == F.RATE:
            # Fixed synthetic annotator; decoder learns its own thresholds.
            cuts = tensor([-.25, -.07, .07, .25])
            batch[D.RATING] = rate.sample(rews, valid, cuts, normalize_by_length=False, generator=g)
        elif fb == F.STOP:
            lam, rho = tensor(.5), tensor(.9)
            batch[D.STOP_TIME] = stop.sample(
                tensor(lake.q_true[raw['s']]), batch[D.ACTS], valid,
                lam, rho, generator=g)
        elif fb == F.RANK:
            scores = aggregate_rewards(rews, valid, normalize_by_length=False)
            # Gumbel-max ranking is an exact PL draw (no ties almost surely)
            noise = rng.gumbel(size=tuple(scores.shape))
            order = np.argsort(-(float(beta) * scores.numpy() + noise), axis=-1)
            batch[D.RANKING] = torch.as_tensor(order, dtype=torch.long)
        bank[fb] = batch
    return bank


def select_batch(bank, fb, n):
    if not 0 < n <= len(bank[fb][D.VALID]):
        raise ValueError(f'Invalid budget for {fb}: {n}')
    batch = {key: x[:n] for key, x in bank[fb].items()}
    batch.update({D.FEEDBACK_TYPE: [fb], D.GAMMA: tensor([GAMMA]),
                  D.RATIONALITY: tensor([5.]), D.LAMBDA: tensor([.5]),
                  D.REGRET_DISCOUNT: tensor([.9])})
    return batch
