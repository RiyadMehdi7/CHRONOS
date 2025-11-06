"""Ablation harness placeholder."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import argparse
import yaml

try:  # pragma: no cover
    import tyro
except Exception:  # pragma: no cover
    tyro = None


@dataclass
class Args:
    configs: str = "experiments/configs"


def main(args: Args | None = None) -> None:
    if args is None:
        if tyro is not None:
            args = tyro.cli(Args)
        else:
            parser = argparse.ArgumentParser()
            parser.add_argument("--configs", default="experiments/configs")
            ns = parser.parse_args()
            args = Args(configs=ns.configs)
    config_path = Path(args.configs)
    for cfg in sorted(config_path.glob("*.yml")):
        with cfg.open("r", encoding="utf-8") as fp:
            payload = yaml.safe_load(fp)
        print(f"Loaded ablation config {cfg.name}: {payload}")


if __name__ == "__main__":  # pragma: no cover - CLI glue
    main()

