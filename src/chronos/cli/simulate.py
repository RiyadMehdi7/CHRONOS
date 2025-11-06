"""CLI entrypoint for cohort simulation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

try:  # pragma: no cover - optional dependency
    import tyro
except Exception:  # pragma: no cover
    tyro = None
import argparse

from ..data.schemas import InterventionAction, SimulatorConfig
from ..data.simulator import simulate_cohort


@dataclass
class Args:
    output_dir: str
    n_employees: int = 500
    months: int = 24
    confounding: float = 0.3
    delay: int = 2
    costs: str = "500,150,300"
    budget: float = 10_000.0
    seed: int = 42
    fairness_groups: Iterable[str] = field(default_factory=lambda: ["A", "B"])


def parse_costs(costs: str) -> dict[InterventionAction, float]:
    cr, cm, ct = [float(x) for x in costs.split(",")]
    return {
        InterventionAction.NONE: 0.0,
        InterventionAction.RAISE: cr,
        InterventionAction.MENTOR: cm,
        InterventionAction.TEAM_MOVE: ct,
    }


def main(args: Args | None = None) -> None:
    if args is None:
        if tyro is not None:
            args = tyro.cli(Args)
        else:  # fallback to argparse
            parser = argparse.ArgumentParser()
            parser.add_argument("output_dir")
            parser.add_argument("--n-employees", type=int, default=500)
            parser.add_argument("--months", type=int, default=24)
            parser.add_argument("--confounding", type=float, default=0.3)
            parser.add_argument("--delay", type=int, default=2)
            parser.add_argument("--costs", type=str, default="500,150,300")
            parser.add_argument("--budget", type=float, default=10_000.0)
            parser.add_argument("--seed", type=int, default=42)
            parser.add_argument("--fairness-groups", nargs="*", default=["A", "B"])
            ns = parser.parse_args()
            args = Args(
                output_dir=ns.output_dir,
                n_employees=ns.n_employees,
                months=ns.months,
                confounding=ns.confounding,
                delay=ns.delay,
                costs=ns.costs,
                budget=ns.budget,
                seed=ns.seed,
                fairness_groups=ns.fairness_groups,
            )
    cfg = SimulatorConfig(
        n_employees=args.n_employees,
        months=args.months,
        confounding=args.confounding,
        delay=args.delay,
        costs=parse_costs(args.costs),
        monthly_budget=args.budget,
        seed=args.seed,
        fairness_groups=args.fairness_groups,
    )
    simulate_cohort(Path(args.output_dir), cfg, return_dataframe=False)


if __name__ == "__main__":  # pragma: no cover - CLI glue
    main()

