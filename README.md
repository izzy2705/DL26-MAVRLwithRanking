# MAVRL – Ranking Feedback Extension

This implementation extends Multi-Feedback Amortized Variational Reward Learning (MAVRL) with complete trajectory rankings. It compares a direct Plackett–Luce likelihood with a pairwise Bradley–Terry conversion and investigates the contribution of different feedback modalities in a 4 × 4 FrozenLake environment.

All feedback is simulated meaning no human annotations are required. The reward encoder and Q-network are trained from scratch for each configuration. The experiments use summed trajectory rewards, and the pairwise composite likelihood is scaled to K−1 comparisons per ranking.

## Repository layout

```text
.
├── README.md
├── requirements.txt
├── app.py                       # Interactive Streamlit application
├── ranking_decoder.py           # Standalone ranking decoder implementation
├── run_experiments.py            # Paired-seed experiments and CSV export
├── outputs/
│   ├── experiments.csv           # Individual runs
│   ├── summary.csv               # Means and standard errors
│   └── table.csv                 # Compact mean ± standard error table
├── seminar/
│   ├── __init__.py
│   ├── frozen_lake.py            # Environment, sampling and planning
│   ├── feedback_data.py          # Synthetic feedback and batch construction
│   ├── trainer.py                # Model initialization and optimization
│   ├── evaluation.py             # Reward and policy evaluation
│   └── tests/
│       ├── test_integration.py
│       └── test_ranking.py
└── vendor/
    └── mavrl/                    # Original MAVRL package (remaining files omitted here)
        ├── types.py              # Modified: ranking type and data key
        ├── multi_fb_model.py     # Modified: ranking likelihood dispatch
        └── feedback/
            ├── make_nll.py       # Modified: ranking decoder registration
            └── rank.py           # New: ranking feedback module
```

The `vendor/` directory contains the original MAVRL implementation with the indicated extensions. The other upstream modules must remain present, including the encoder, losses, priors and existing feedback modules. `ranking_decoder.py` is a separate implementation. The training pipeline uses `vendor/mavrl/feedback/rank.py` through the decoder factory. The `seminar/` package contains the experiment-specific implementation.

## Installation

Install Git and Python (Python 3.11 is suggested). Clone this repository or download and extract its ZIP archive.

```bash
git clone https://github.com/izzy2705/DL26-MAVRLwithRanking.git
cd DL26-MAVRLwithRanking 
python -m venv .venv
```

Activate the virtual environment:

**Windows (PowerShell)**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

Install dependencies from the repository root:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

All MAVRL imports use the vendored package (`vendor`). Run all commands from the repository root. Do not install an unrelated MAVRL package from PyPI. The complete vendored upstream package is required.

Run the tests before starting experiments:

```bash
python -m pytest seminar/tests -v
```

The tests cover ranking probability normalization, equal-score rankings, equivalence to preferences for K=2, masked gradients and integration of the five feedback modalities.

## Reproducing experiments

From the repository root, with the virtual environment activated, run:

```bash
python run_experiments.py
```

To recreate the results in the slides run:

```bash
python run_experiments.py --steps 300
```

| Parameter | Default | Description |
| --- | --- | --- |
| `--seeds` | 10 | Number of independent seeds |
| `--seed-start` | 0 | First seed |
| `--steps` | 180 | Optimizer steps per run |
| `--total` | 300 | Target annotation or trajectory budget, depending on configuration |
| `--ks` | 3 5 | Number of trajectories per ranking |
| `--td-weight` | 0.01 | TD regularization weight |
| `--kl-weight` | 0.003 | KL regularization weight |
| `--slippery` | disabled | Enable stochastic FrozenLake transitions |

The default experiment schedules 100 training runs (10 configurations per seed). Feedback budgets are seeded and reused across configurations for paired comparisons. The maximum budget is 200 annotations per modality and configurations exceeding it are skipped.

### Compared configurations

| Configuration | Budget definition (default) |
| --- | --- |
| `direct_300` | 60 annotations per modality, direct rankings |
| `pairwise_300` | 60 annotations per modality, pairwise ranking conversion |
| `without_rankings_300` | 75 annotations per remaining modality |
| `without_demos_300` | 75 annotations per remaining modality |
| `only_prefs_300traj` | 150 preferences, 300 trajectories |
| `only_rankings_300traj` | 100 rankings for K=3 or 60 for K=5, 300 trajectories |

The mixed-feedback configurations control annotation counts, not trajectory counts. The single-modality comparison controls trajectory counts (integer division is used for other budgets). One demonstration is one expert action; one preference contains two trajectories; one ranking contains K trajectories. Configuration names retain the suffix `300` even when `--total` is changed.

### Evaluation and output

The custom ground-truth reward is +1 on entering the goal, −1 on entering a hole and −0.1 otherwise. Policies are planned from the learned posterior mean using the known transition model and evaluated exactly over a 100-step horizon with discount factor 0.99. Normalized return is 100 times the difference between the evaluated and random-policy returns divided by the difference between oracle and random-policy returns.

The script creates `outputs/` automatically and writes:

- `experiments.csv`: per-run seed, configuration, budgets, training time and evaluation metrics.
- `summary.csv`: mean and standard error across seeds for success, normalized return, failure and timeout, with budgets and seed counts.
- `table.csv`: compact mean ± standard error values for the same metrics.

Existing CSV files with these names are overwritten. Save previous outputs before running a different configuration. Seeds control the sampling and model initialization, but exact numerical reproducibility across library versions and platforms is not guaranteed.

## Running the web application

From the repository root, activate the virtual environment, then run:

```bash
python -m streamlit run app.py
```

Open the local URL printed by Streamlit (typically http://localhost:8501).

1. Select the KL and TD weights.
2. Enable the desired feedback types and set their annotation budgets in the sidebar.
3. Set the number of trajectories per ranking (K), random seed and optimizer steps.
4. Enable **Compare with pairwise conversion** to compare the direct and pairwise ranking objectives when ranking feedback is active.
5. Click **Lets gooo** to train and evaluate fresh models on CPU.

The application displays success, failure and timeout probabilities, ground-truth return, training time, reward mean and conditional standard deviation heatmaps, the planned policy and the training objective. It also retains the previous run for comparison. The displayed standard deviations are not calibrated uncertainty estimates.

The web application is intended for interactive exploration. Use `run_experiments.py` for the systematic multi-seed comparison and CSV export.

### Acknowledgements and original resources

The original MAVRL implementation is included in `vendor/` and has been extended to support complete trajectory rankings using the Plackett–Luce model.

- [Original paper](https://proceedings.mlr.press/v306/baur26a.html)
- [Original GitHub repository](https://github.com/rabaur/mavrl)

```bibtex
@inproceedings{baur2026mavrl,
  title={MAVRL: Learning Reward Functions from Multiple Feedback Types with Amortized Variational Inference},
  author={Baur, Rapha\"el and Metz, Yannick and Gkoulta, Maria and El-Assady, Mennatallah and Ramponi, Giorgia and Kleine Buening, Thomas},
  booktitle={International Conference on Machine Learning (ICML)},
  year={2026},
}
```

The original MAVRL implementation is distributed under the MIT License. All original copyright and license notices must be retained.