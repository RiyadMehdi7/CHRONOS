# CHRONOS

CHRONOS is a causal–reinforcement temporal framework for employee churn prediction and retention optimization. The project couples temporal survival modelling, heterogeneous treatment effect (CATE) estimation, and budget-aware policy learning to design intervention strategies that maximise employee lifetime value under practical constraints.

## Key Components
- **Temporal Modelling:** Feature engineering, memory modules, and survival analysis backbones (Cox PH, DeepSurv).
- **Causal Layer:** Meta-learners and doubly robust estimators for per-action CATE estimation.
- **Policy Learning:** Budget-constrained contextual bandits and constrained RL with fairness controls.
- **Evaluation Harness:** Survival, uplift, policy value, and fairness metrics with bootstrap confidence intervals.
- **Simulator:** Synthetic structural causal model for generating logged bandit datasets with known ground truth.

## Installation

```bash
conda env create -f env/conda.yml
conda activate chronos
pip install -e .
```

Alternatively, build the Docker image:

```bash
docker build -t chronos -f docker/Dockerfile .
```

## Quickstart

```bash
# 1) Simulate synthetic employee cohort data
python -m chronos.cli.simulate data/ --n-employees 500 --months 24 --seed 42

# 2) Train survival backbones and causal estimators
python -m chronos.cli.train --model cox --out experiments/cox_run
python -m chronos.cli.train --model deepsurv --epochs 30 --out experiments/deepsurv_run
python -m chronos.cli.train --model dr_learner --horizon 3 --out experiments/dr_run

# 3) Optimise a budget-aware policy
python -m chronos.cli.learn_policy data/logs.parquet --policy linucb --budget 10000 --alpha 1.0 --seed 7

# 4) Evaluate predictive, causal, and policy metrics
python -m chronos.cli.evaluate experiments/run \
  --metrics c_index ibs auc_time policy_value_dr cost eltv fairness \
  --bootstrap 1000 --seed 11

# 5) Generate report-ready figures
python -m chronos.eval.plots --in experiments/run --out reports/figures
```

## Repository Layout

The repository follows the structure described in `CHRONOS_Experiment_Spec.md`, with modular sub-packages for data, temporal modelling, causal inference, policy learning, evaluation, CLI entry points, experiments, reports, and a Streamlit demo.

## Status

This repository currently provides the scaffolding, type-safe interfaces, and reference implementations to bootstrap the CHRONOS benchmark. Individual modules include extensive docstrings and TODOs to guide the completion of advanced methods outlined in the experiment specification.

See `CHRONOS_Experiment_Spec.md` for the full project design, milestones, and references.

