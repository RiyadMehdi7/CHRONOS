"""Evaluation CLI."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import argparse
import joblib
import numpy as np
import pandas as pd

try:  # pragma: no cover
    import tyro
except Exception:  # pragma: no cover
    tyro = None

from ..data.loaders import load_events
from ..eval import (
    bootstrap_ci,
    c_index,
    integrated_brier_score,
    inverse_propensity_score,
    doubly_robust_policy_value,
)


@dataclass
class Args:
    run_dir: str
    data: str = "data/logs.parquet"
    metrics: List[str] = field(
        default_factory=lambda: ["c_index", "ibs"]
    )
    bootstrap: int = 0


def main(args: Args | None = None) -> None:
    if args is None:
        if tyro is not None:
            args = tyro.cli(Args)
        else:
            parser = argparse.ArgumentParser()
            parser.add_argument("run_dir")
            parser.add_argument("--data", default="data/logs.parquet")
            parser.add_argument("--metrics", nargs="*", default=["c_index", "ibs"])
            parser.add_argument("--bootstrap", type=int, default=0)
            ns = parser.parse_args()
            args = Args(
                run_dir=ns.run_dir,
                data=ns.data,
                metrics=ns.metrics,
                bootstrap=ns.bootstrap,
            )

    df = load_events(args.data)
    results: Dict[str, float] = {}

    run_path = Path(args.run_dir)
    features = df.drop(columns=["reward"]).select_dtypes(include=[np.number])
    durations = df["time_to_event"].to_numpy()
    events = df["churn_event"].to_numpy()

    risk_scores = None
    cox_path = run_path / "cox_model.joblib"
    if cox_path.exists():
        model = joblib.load(cox_path)
        risk_scores = model.predict_risk(features)
    else:
        risk_scores = 1.0 - df["reward"].to_numpy()

    if "c_index" in args.metrics:
        results["c_index"] = c_index(durations, risk_scores, events)

    if "ibs" in args.metrics:
        grid = np.linspace(durations.min(), durations.max(), num=20)
        surv = 1 - risk_scores
        results["ibs"] = integrated_brier_score(durations, surv, events, grid)

    if "policy_value_ips" in args.metrics:
        policy_file = run_path / "policy_scores.npz"
        if policy_file.exists():
            payload = np.load(policy_file)
            target = payload["target_prob"]
            logging = df["propensity"].to_numpy()
            rewards = df["reward"].to_numpy()
            results["policy_value_ips"] = inverse_propensity_score(rewards, target, logging)

    if "policy_value_dr" in args.metrics:
        policy_file = run_path / "policy_scores.npz"
        if policy_file.exists():
            payload = np.load(policy_file)
            target = payload["target_prob"]
            q_values = payload["q_values"]
            logging = df["propensity"].to_numpy()
            rewards = df["reward"].to_numpy()
            results["policy_value_dr"] = doubly_robust_policy_value(rewards, target, logging, q_values)

    if args.bootstrap > 0:
        for name, value in list(results.items()):
            data = df[name].to_numpy() if name in df.columns else np.repeat(value, len(df))
            ci = bootstrap_ci(data, np.mean, samples=args.bootstrap)
            results[f"{name}_ci_low"], results[f"{name}_ci_high"] = ci

    for metric, value in results.items():
        print(f"{metric}: {value:.4f}")


if __name__ == "__main__":  # pragma: no cover - CLI glue
    main()

