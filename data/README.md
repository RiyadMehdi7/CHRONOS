# Data Directory

Synthetic cohorts generated via `chronos.cli.simulate` are stored here.

```bash
python -m chronos.cli.simulate data/ --n-employees 500 --months 24 --seed 42
```

The command writes `logs.parquet`, `logs.csv`, and `config.json` detailing the simulator settings. Replace the contents of this directory with anonymised real datasets if available, keeping the schema documented in `CHRONOS_Experiment_Spec.md`.

