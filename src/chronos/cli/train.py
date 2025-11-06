"""CLI for training survival/CATE models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import argparse
import joblib
import numpy as np
import pandas as pd

try:  # pragma: no cover
    import tyro
except Exception:  # pragma: no cover
    tyro = None

from ..data.loaders import load_events
from ..data.schemas import InterventionAction
from ..temporal.survival import CoxSurvivalModel, DeepSurvModel
from ..causal.cate import MetalearnerFactory, DRLearner


@dataclass
class Args:
    model: str
    data: str = "data/logs.parquet"
    out: str = "experiments/run"
    epochs: int = 30
    horizon: int = 3
    seed: int = 42


def _feature_matrix(df: pd.DataFrame) -> np.ndarray:
    exclude = {
        "employee_id",
    }
    feature_cols = [col for col in df.columns if col not in exclude and col not in {
        "action",
        "cost",
        "reward",
        "churn_event",
        "time_to_event",
        "survival_weight",
        "propensity",
        "group",
    }]
    return df[feature_cols].to_numpy(dtype=np.float32)


def main(args: Args | None = None) -> None:
    if args is None:
        if tyro is not None:
            args = tyro.cli(Args)
        else:
            parser = argparse.ArgumentParser()
            parser.add_argument("--model", required=True)
            parser.add_argument("--data", default="data/logs.parquet")
            parser.add_argument("--out", default="experiments/run")
            parser.add_argument("--epochs", type=int, default=30)
            parser.add_argument("--horizon", type=int, default=3)
            parser.add_argument("--seed", type=int, default=42)
            ns = parser.parse_args()
            args = Args(
                model=ns.model,
                data=ns.data,
                out=ns.out,
                epochs=ns.epochs,
                horizon=ns.horizon,
                seed=ns.seed,
            )

    df = load_events(args.data)
    X = _feature_matrix(df)
    durations = df["time_to_event"].to_numpy()
    events = df["churn_event"].to_numpy()
    actions = [InterventionAction.from_any(a) for a in df["action"].tolist()]

    out_path = Path(args.out)
    out_path.mkdir(parents=True, exist_ok=True)

    if args.model == "cox":
        model = CoxSurvivalModel()
        numeric_df = df.select_dtypes(include=[np.number]).copy()
        for col in ("month", "survival_weight", "reward", "propensity"):
            if col in numeric_df.columns:
                numeric_df = numeric_df.drop(columns=col)
        model.fit(numeric_df, duration_col="time_to_event", event_col="churn_event")
        joblib.dump(model, out_path / "cox_model.joblib")
    elif args.model == "deepsurv":
        model = DeepSurvModel(epochs=args.epochs)
        model.fit(X, durations, events)
        joblib.dump(model, out_path / "deepsurv_model.joblib")
    elif args.model == "dr_learner":
        learner = DRLearner(actions=list(InterventionAction))
        learner.fit(X, actions, df["reward"].to_numpy())
        joblib.dump(learner, out_path / "dr_learner.joblib")
    elif args.model == "t_learner":
        factory = MetalearnerFactory()
        cate = factory.build(list(InterventionAction))
        cate.fit(X, actions, df["reward"].to_numpy())
        joblib.dump(cate, out_path / "t_learner.joblib")
    else:
        raise ValueError(f"Unknown model {args.model}")


if __name__ == "__main__":  # pragma: no cover - CLI glue
    main()

