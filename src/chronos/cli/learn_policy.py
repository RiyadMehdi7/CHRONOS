"""CLI for learning budgeted policies."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import argparse
import numpy as np

try:  # pragma: no cover
    import tyro
except Exception:  # pragma: no cover
    tyro = None

from ..data.loaders import load_events
from ..data.schemas import InterventionAction
from ..policy.budget import BudgetManager
from ..policy.linucb import BudgetedLinUCB


@dataclass
class Args:
    data: str
    out: str = "experiments/policy"
    policy: str = "linucb"
    alpha: float = 1.0
    cost_weight: float = 0.002
    budget: float = 10_000.0


def _feature_matrix(df):
    feature_cols = [
        col
        for col in df.columns
        if col not in {
            "employee_id",
            "month",
            "action",
            "cost",
            "reward",
            "churn_event",
            "time_to_event",
            "survival_weight",
            "propensity",
            "group",
        }
    ]
    return df[feature_cols].to_numpy(dtype=np.float32)


def main(args: Args | None = None) -> None:
    if args is None:
        if tyro is not None:
            args = tyro.cli(Args)
        else:
            parser = argparse.ArgumentParser()
            parser.add_argument("data")
            parser.add_argument("--out", default="experiments/policy")
            parser.add_argument("--policy", default="linucb")
            parser.add_argument("--alpha", type=float, default=1.0)
            parser.add_argument("--cost-weight", type=float, default=0.002)
            parser.add_argument("--budget", type=float, default=10_000.0)
            ns = parser.parse_args()
            args = Args(
                data=ns.data,
                out=ns.out,
                policy=ns.policy,
                alpha=ns.alpha,
                cost_weight=ns.cost_weight,
                budget=ns.budget,
            )

    df = load_events(args.data).sort_values(["month", "employee_id"])
    X = _feature_matrix(df)
    cost_map = {
        act: max(df.loc[df["action"] == act.value, "cost"].mean(), 0.0)
        for act in InterventionAction
    }
    context_dim = X.shape[1]

    if args.policy != "linucb":
        raise ValueError("Only linucb policy is currently implemented")

    agent = BudgetedLinUCB(list(InterventionAction), context_dim, alpha=args.alpha, cost_weight=args.cost_weight)
    budget_manager = BudgetManager(args.budget)

    current_month = None
    for idx, row in enumerate(df.itertuples(index=False)):
        if current_month != row.month:
            budget_manager.reset()
            current_month = row.month
        features = X[idx]
        action = InterventionAction.from_any(row.action)
        reward = float(row.reward)
        predicted_action = agent.select(features, cost_map, budget_manager)
        cost = cost_map.get(predicted_action, 0.0)
        budget_manager.allocate(cost)
        agent.update(action, features, reward)

    out_path = Path(args.out)
    out_path.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path / "linucb_policy.npz",
        a_mats={act.value: agent._a_mats[act] for act in InterventionAction},
        b_vecs={act.value: agent._b_vecs[act] for act in InterventionAction},
    )


if __name__ == "__main__":  # pragma: no cover - CLI glue
    main()

