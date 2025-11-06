"""Fairness monitoring utilities."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict

from ..data.schemas import InterventionAction


@dataclass
class FairnessMonitor:
    """Track action allocation rates across groups."""

    counts: Dict[str, Dict[InterventionAction, int]] = field(
        default_factory=lambda: defaultdict(lambda: defaultdict(int))
    )

    def observe(self, group: str, action: InterventionAction) -> None:
        self.counts[group][action] += 1

    def parity_gap(self, action: InterventionAction) -> float:
        totals = {group: sum(actions.values()) for group, actions in self.counts.items()}
        if not totals:
            return 0.0
        rates = []
        for group, actions in self.counts.items():
            total = totals[group]
            if total == 0:
                continue
            rates.append(actions[action] / total)
        if not rates:
            return 0.0
        return max(rates) - min(rates)

