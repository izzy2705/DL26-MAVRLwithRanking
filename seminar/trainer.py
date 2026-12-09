"""Small full-batch training loop with deterministic ablations."""
import time
import torch
from torch import nn

from vendor.mavrl.types import FeedbackType as F
from vendor.mavrl.encoder.reward_encoder import RewardEncoder
from vendor.mavrl.encoder.feature_modules import MLPFeatureModule
from vendor.mavrl.multi_fb_model import MultiFeedbackTypeModel
from vendor.mavrl.feedback.make_nll import make_nll
from vendor.mavrl.losses import elbo_loss
from .feedback_data import TYPES, select_batch, DTYPE


def make_model(lake, seed, pairwise=False):
    torch.manual_seed(seed)
    encoder = RewardEncoder(MLPFeatureModule(lake.S, lake.A, [32, 32], 'sas'))
    q = nn.Sequential(nn.Linear(lake.S, 32), nn.LeakyReLU(),
                      nn.Linear(32, 32), nn.LeakyReLU(), nn.Linear(32, lake.A))
    # Instantiate all heads in fixed order, but use only enabled heads in training.
    decoders = {fb: make_nll(fb) for fb in TYPES}
    decoders[F.RANK].pairwise = pairwise
    return MultiFeedbackTypeModel(encoder, q, decoders).to(dtype=DTYPE)


def train(lake, bank, budgets, seed=42, steps=180, pairwise=False):
    start = time.perf_counter()
    torch.set_num_threads(1)
    active = {fb: int(budgets.get(fb, 0)) for fb in TYPES if budgets.get(fb, 0) > 0}
    if not active:
        raise ValueError('Activate at least one feedback type')
    model = make_model(lake, seed, pairwise)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    batches = {fb: select_batch(bank, fb, n) for fb, n in active.items()}
    total_n = sum(active.values())
    history = []
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = 0.
        for fb, batch in batches.items():
            out = model(**batch)
            term = elbo_loss(out['negative_log_likelihood'], out['kl_divergence'], kl_weight=.03)
            term = term + .10 * out['td_error']
            loss = loss + active[fb] / total_n * term
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite loss; inspect configuration')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        history.append(float(loss.detach()))
    return model.eval(), history, time.perf_counter() - start
