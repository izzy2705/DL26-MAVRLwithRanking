"""Reproducible, paired-seed comparison at a fixed total budget. Exports raw and aggregated results. Run from the project root."""
import argparse
import csv
from pathlib import Path
import pandas as pd
from vendor.mavrl.types import FeedbackType as F
from seminar.frozen_lake import Lake
from seminar.feedback_data import TYPES, MAX_BUDGET, make_bank
from seminar.trainer import train
from seminar.evaluation import evaluate, oracle, random_return

p = argparse.ArgumentParser()
p.add_argument('--seeds', type=int, default=10, help='number of seeds')
p.add_argument('--seed-start', type=int, default=0, help='first seed (seeds = start .. start+seeds-1)')
p.add_argument('--steps', type=int, default=300)
p.add_argument('--total', type=int, default=300, help='total annotation / trajectory budget')
p.add_argument('--ks', type=int, nargs='+', default=[3, 5], help='trajectories per ranking')
p.add_argument('--td-weight', type=float, default=0.01)
p.add_argument('--kl-weight', type=float, default=0.003)
p.add_argument('--slippery', action='store_true')
a = p.parse_args()

NO_RANK = [fb for fb in TYPES if fb != F.RANK]
NO_DEMO = [fb for fb in TYPES if fb != F.DEMO]


def split(total, fbs):
    """Distribute `total` evenly over `fbs`; any remainder goes to the first types."""
    base, rem = divmod(total, len(fbs))
    return {fb: base + int(i < rem) for i, fb in enumerate(fbs)}


def trajectories(budget, k):
    """Number of trajectories shown to the annotator: pref 2, rank k, rating/stop/demo 1 each."""
    per = {F.PREF: 2, F.RANK: k, F.RATE: 1, F.STOP: 1, F.DEMO: 1}
    return sum(n * per[fb] for fb, n in budget.items())


lake = Lake(a.slippery)

# Reference returns for normalization: 100 = oracle policy, 0 = uniform random policy.
ret_opt = oracle(lake)['gt_return']
ret_rand = random_return(lake)
rows = []

# Configurations that do not depend on K (no rankings): run once per seed.
k_free_configs = [
    ('without_rankings_300', split(a.total, NO_RANK), False),               # 4 types x 75
    ('only_prefs_300traj', {F.PREF: a.total // 2}, False),                  # 150 pairs = 300 trajectories
]

# Configurations with rankings: run for every K. The budget may depend on K.
k_dependent_configs = lambda k: [
    ('direct_300', split(a.total, TYPES), False),                           # 5 types x 60, exact Plackett-Luce
    ('pairwise_300', split(a.total, TYPES), True),                          # 5 types x 60, pairwise conversion
    ('without_demos_300', split(a.total, NO_DEMO), False),                  # 4 types x 75, no demonstrations
    ('only_rankings_300traj', {F.RANK: a.total // k}, False),               # k=3: 100 rankings, k=5: 60
]


def run(label, budget, pair, bank, seed, k_label, k_val):
    """Train one configuration, evaluate it and append the result row."""
    if max(budget.values()) > MAX_BUDGET:
        print(f'Skipping {label} (k={k_label}): {budget} exceeds bank size {MAX_BUDGET}')
        return
    model, _, seconds = train(lake, bank, budget, seed, a.steps, pair,
                              kl_weight=a.kl_weight, td_weight=a.td_weight)
    result = evaluate(lake, model)
    norm = 100 * (result['gt_return'] - ret_rand) / (ret_opt - ret_rand)
    row = dict(seed=seed, model=label, k=k_label,
               budget=sum(budget.values()), trajectories=trajectories(budget, k_val),
               slippery=a.slippery, steps=a.steps, td_weight=a.td_weight, kl_weight=a.kl_weight,
               seconds=seconds, normalized_return=norm,
               **{key: result[key] for key in ('success', 'failure', 'timeout', 'gt_return')})
    rows.append(row)
    print({k_: (round(v, 3) if isinstance(v, float) else v) for k_, v in row.items()})


for seed in range(a.seed_start, a.seed_start + a.seeds):
    # One bank per K; all configurations of a seed share the same simulated labels (paired comparison).
    banks = {k: make_bank(lake, seed, k) for k in a.ks}
    for label, budget, pair in k_free_configs:
        run(label, budget, pair, banks[a.ks[0]], seed, 'n/a', 0)   # rankings are unused, any bank works
    for k in a.ks:
        for label, budget, pair in k_dependent_configs(k):
            run(label, budget, pair, banks[k], seed, k, k)

# ---- Raw results: one row per run ----
Path('outputs').mkdir(exist_ok=True)
with open('outputs/experiments.csv', 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader(); writer.writerows(rows)

# ---- Aggregation for the presentation: mean and standard error over seeds ----
df = pd.DataFrame(rows)
df['k'] = df['k'].astype(str)
cols = ['success', 'normalized_return', 'failure', 'timeout']   # success first: main metric
g = df.groupby(['model', 'k'], sort=False)                      # sort=False keeps the config order

summary = g[cols].mean().add_suffix('_mean').join(g[cols].sem().add_suffix('_sem'))
summary.insert(0, 'trajectories', g['trajectories'].first())
summary.insert(0, 'budget', g['budget'].first())
summary['n_seeds'] = g.size()
summary.to_csv('outputs/summary.csv')

# Compact "mean ± standard error" table for the slides
table = pd.DataFrame({c: g[c].mean().round(3).astype(str) + ' ± ' + g[c].sem().round(3).astype(str)
                      for c in cols})
table.insert(0, 'trajectories', g['trajectories'].first())
table.insert(0, 'budget', g['budget'].first())
table.to_csv('outputs/table.csv')
print(table.to_string())
print('Oracle:', oracle(lake))