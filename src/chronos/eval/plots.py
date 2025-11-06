"""Plotting utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_survival_curves(df: pd.DataFrame, out_dir: str | Path) -> Path:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    for action, group_df in df.groupby("action"):
        survival = group_df.sort_values("time_to_event")
        km = 1 - survival["churn_event"].cumsum() / len(survival)
        plt.step(survival["time_to_event"], km, where="post", label=action)
    plt.xlabel("Months")
    plt.ylabel("Survival Probability")
    plt.legend()
    target = out_path / "survival_curves.png"
    plt.tight_layout()
    plt.savefig(target)
    plt.close()
    return target


def plot_cost_uplift_frontier(costs: np.ndarray, uplift: np.ndarray, out_dir: str | Path) -> Path:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 4))
    plt.scatter(costs, uplift, c=uplift, cmap="viridis", alpha=0.7)
    plt.xlabel("Cost")
    plt.ylabel("Uplift")
    plt.tight_layout()
    target = out_path / "cost_uplift_frontier.png"
    plt.savefig(target)
    plt.close()
    return target


if __name__ == "__main__":  # pragma: no cover - CLI glue
    from dataclasses import dataclass
    import argparse

    try:
        import tyro  # type: ignore
    except Exception:
        tyro = None  # type: ignore

    @dataclass
    class Args:
        data: str
        out: str

    if tyro is not None:
        args = tyro.cli(Args)
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("data")
        parser.add_argument("--out", required=True)
        ns = parser.parse_args()
        args = Args(data=ns.data, out=ns.out)
    dataframe = pd.read_parquet(args.data)
    plot_survival_curves(dataframe, args.out)

