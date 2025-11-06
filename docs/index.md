---
layout: default
title: CHRONOS
description: A causal–reinforcement temporal framework for employee churn prediction and retention optimization
---

# CHRONOS

**CHRONOS** is a causal–reinforcement temporal framework for employee churn prediction and retention optimization. The project couples temporal survival modelling, heterogeneous treatment effect (CATE) estimation, and budget-aware policy learning to design intervention strategies that maximise employee lifetime value under practical constraints.

## 🎯 Key Components

- **Temporal Modelling:** Feature engineering, memory modules, and survival analysis backbones (Cox PH, DeepSurv).
- **Causal Layer:** Meta-learners and doubly robust estimators for per-action CATE estimation.
- **Policy Learning:** Budget-constrained contextual bandits and constrained RL with fairness controls.
- **Evaluation Harness:** Survival, uplift, policy value, and fairness metrics with bootstrap confidence intervals.
- **Simulator:** Synthetic structural causal model for generating logged bandit datasets with known ground truth.

## 🚀 Quick Start

### Installation

```bash
conda env create -f env/conda.yml
conda activate chronos
pip install -e .
```

Or use Docker:

```bash
docker build -t chronos -f docker/Dockerfile .
```

### Usage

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

## 📁 Repository Structure

```
CHRONOS/
├── src/chronos/          # Main package
│   ├── causal/           # CATE estimation
│   ├── cli/              # Command-line interfaces
│   ├── data/             # Data loaders and simulator
│   ├── eval/             # Evaluation metrics
│   ├── policy/           # Policy learning algorithms
│   └── temporal/         # Survival and temporal models
├── experiments/         # Experiment configs and results
├── reports/              # Paper and figures
├── demo/                 # Streamlit demo app
└── docker/               # Docker configuration
```

## 📊 Features

- **Survival Analysis:** Cox proportional hazards and DeepSurv models
- **Causal Inference:** Doubly robust learners, meta-learners for CATE
- **Policy Optimization:** LinUCB contextual bandits with budget constraints
- **Fairness:** Demographic parity and equalized odds constraints
- **Evaluation:** Comprehensive metrics with bootstrap confidence intervals

## 📄 Documentation

For detailed documentation, see the [README](https://github.com/RiyadMehdi7/CHRONOS/blob/main/README.md) and experiment specification.

## 🤝 Contributing

This repository provides scaffolding and reference implementations for the CHRONOS benchmark. Individual modules include extensive docstrings and TODOs to guide completion of advanced methods.

## 📝 License

MIT License - see [LICENSE](https://github.com/RiyadMehdi7/CHRONOS/blob/main/LICENSE) for details.

## 🔗 Links

- [GitHub Repository](https://github.com/RiyadMehdi7/CHRONOS)
- [Issues](https://github.com/RiyadMehdi7/CHRONOS/issues)

---

**Author:** Riyad Mehdiyev | [riyad@churnvision.tech](mailto:riyad@churnvision.tech)

