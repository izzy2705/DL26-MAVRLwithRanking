import numpy as np
from vendor.mavrl.types import FeedbackType as F, DataKey as D
from seminar.frozen_lake import Lake
from seminar.feedback_data import TYPES, make_bank
from seminar.trainer import train
from seminar.evaluation import evaluate, oracle


def test_all_modalities_and_ablation():
    lake = Lake(False)
    bank = make_bank(lake, seed=42, capacity=10)
    for fb in TYPES:
        assert D.REWS not in bank[fb]
        model, history, _ = train(lake, bank, {fb: 10}, steps=3)
        assert np.isfinite(history).all()
        result = evaluate(lake, model)
        assert abs(sum(result[k] for k in ('success','failure','timeout')) - 1) < 1e-8
    model, _, _ = train(lake, bank, dict.fromkeys(TYPES, 10), steps=3)
    assert np.isfinite(evaluate(lake, model)['gt_return'])
    assert oracle(lake)['success'] == 1.
