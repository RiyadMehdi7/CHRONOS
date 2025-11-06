"""Safe RL policy placeholder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

import numpy as np

from ..data.schemas import InterventionAction


@dataclass
class SafePolicy:
    """Constraint-penalised policy scoring.

    This is a lightweight placeholder that emulates a constrained policy by
    subtracting cost/fairness penalties from supplied action-value estimates.
    """

    penalty_fn: Callable[[InterventionAction, Mapping[str, float]], float]

    def select_action(
        self,
        scores: Mapping[InterventionAction, float],
        context: Mapping[str, float],
    ) -> InterventionAction:
        adjusted = {
            action: score - self.penalty_fn(action, context) for action, score in scores.items()
        }
        if not adjusted:
            return InterventionAction.NONE
        return max(adjusted, key=adjusted.get)

