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

class NextStateFeatureModule(MLPFeatureModule):
    #simplify forward method to use next states instead of current states
    def forward(
        self,
        states,
        actions=None,
        next_states=None
    ):

        if next_states is None:
            raise ValueError("Next states are required.")

        return super().forward(next_states)

def make_model(lake, seed, pairwise=False):
    torch.manual_seed(seed)
    encoder = RewardEncoder(NextStateFeatureModule(lake.S, lake.A, [32, 32], 's'))
    q = nn.Sequential(nn.Linear(lake.S, 32), nn.LeakyReLU(),
                      nn.Linear(32, 32), nn.LeakyReLU(), nn.Linear(32, lake.A))
    # Instantiate all heads in fixed order, but use only enabled heads in training.
    decoders = {fb: make_nll(fb) for fb in TYPES}
    #summed reward of a trajectory instead of mean
    for fb in (F.PREF, F.RATE, F.RANK):
        decoders[fb].normalize_by_length = False

    decoders[F.RANK].pairwise = pairwise
    return MultiFeedbackTypeModel(encoder, q, decoders).to(dtype=DTYPE)


def train(lake, bank, budgets, seed=42, steps=300, pairwise=False, kl_weight=0.003, td_weight=0.01):
    start = time.perf_counter()
    torch.set_num_threads(1)
    active = {fb: int(budgets.get(fb, 0)) for fb in TYPES if budgets.get(fb, 0) > 0}
    if not active:
        raise ValueError('Activate at least one feedback type')
    model = make_model(lake, seed, pairwise)
    #learning rate
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batches = {fb: select_batch(bank, fb, n) for fb, n in active.items()}
    total_n = sum(active.values())
    history = []
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = 0.
        for fb, batch in batches.items():
            out = model(**batch)
            #set kl_weight to .003 to reduce KL divergence penalty
            term = elbo_loss(out['negative_log_likelihood'], out['kl_divergence'], kl_weight=kl_weight)
            #set td_error weight to .01 to reduce TD error penalty
            term = term + td_weight * out['td_error']
            loss = loss + active[fb] / total_n * term
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite loss; inspect configuration')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        history.append(float(loss.detach()))
    return model.eval(), history, time.perf_counter() - start
