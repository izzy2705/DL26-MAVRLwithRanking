"""Reproducible, paired-seed comparison. Run from the project root."""
import argparse
import csv
from pathlib import Path
from mavrl.types import FeedbackType as F
from seminar.frozen_lake import Lake
from seminar.feedback_data import TYPES, make_bank
from seminar.trainer import train
from seminar.evaluation import evaluate, oracle

p = argparse.ArgumentParser()

p.add_argument('--seeds', type=int, default=5)
p.add_argument('--steps', type=int, default=180)
p.add_argument('--budget', type=int, default=40, help='annotations per active modality')
p.add_argument('--k', type=int, default=3)
p.add_argument('--slippery', action='store_true')
a = p.parse_args()

if not 1 <= a.budget <= 200:
    p.error('--budget must be in [1, 200]')

lake = Lake(a.slippery)
rows = []

for seed in range(a.seeds):
    bank = make_bank(lake, seed, a.k)
    all_types = dict.fromkeys(TYPES, a.budget)
    configs = [('direct', all_types, False), ('pairwise', all_types, True),
               ('without_rankings', {**all_types, F.RANK: 0}, False),
               ('without_demos', {**all_types, F.DEMO: 0}, False)]
    
    # Redistribute ranking annotations for a matched-count four-type comparison.
    if a.budget + (a.budget + 3) // 4 <= 200:
        redistributed = {fb: a.budget + a.budget // 4 + int(i < a.budget % 4)
                         for i, fb in enumerate(TYPES[:-1])}
        configs.append(('without_rankings_equal_budget', redistributed, False))

    for label, budget, pair in configs:
        model, _, seconds = train(lake, bank, budget, seed, a.steps, pair)
        result = evaluate(lake, model)
        row = dict(seed=seed, model=label, k=a.k, budget=sum(budget.values()),
                   slippery=a.slippery, steps=a.steps, seconds=seconds,
                   **{key: result[key] for key in ('success', 'failure', 'timeout', 'gt_return')})
        rows.append(row)
        print(row)

Path('outputs').mkdir(exist_ok=True)
with open('outputs/experiments.csv', 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader(); writer.writerows(rows)
    
print('Oracle:', oracle(lake))
