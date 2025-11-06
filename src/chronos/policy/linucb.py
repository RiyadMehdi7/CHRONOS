"""Budget-aware LinUCB implementation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Mapping, Sequence

import numpy as np

from ..data.schemas import InterventionAction
from .budget import BudgetManager


@dataclass
class BudgetedLinUCB:
    actions: Sequence[InterventionAction]
    context_dim: int
    alpha: float = 1.0
    cost_weight: float = 0.0
    l2_reg: float = 1.0
    _a_mats: Dict[InterventionAction, np.ndarray] = field(init=False)
    _b_vecs: Dict[InterventionAction, np.ndarray] = field(init=False)

    def __post_init__(self) -> None:
        self._a_mats = {
            act: np.eye(self.context_dim) * self.l2_reg for act in self.actions
        }
        self._b_vecs = {act: np.zeros(self.context_dim) for act in self.actions}

    def _theta(self, action: InterventionAction) -> np.ndarray:
        mat = self._a_mats[action]
        vec = self._b_vecs[action]
        return np.linalg.solve(mat, vec)

    def select(
        self,
        context: np.ndarray,
        costs: Mapping[InterventionAction, float],
        budget: BudgetManager,
    ) -> InterventionAction:
        scores = {}
        for action in self.actions:
            if not budget.can_afford(costs[action]):
                continue
            a_inv = np.linalg.inv(self._a_mats[action])
            theta = self._theta(action)
            exploit = float(np.dot(theta, context))
            explore = float(self.alpha * np.sqrt(context.T @ a_inv @ context))
            score = exploit + explore - self.cost_weight * costs[action]
            scores[action] = score
        if not scores:
            return InterventionAction.NONE
        return max(scores, key=scores.get)

    def update(self, action: InterventionAction, context: np.ndarray, reward: float) -> None:
        a_mat = self._a_mats[action]
        b_vec = self._b_vecs[action]
        context = context.reshape(-1, 1)
        self._a_mats[action] = a_mat + context @ context.T
        self._b_vecs[action] = b_vec + reward * context.ravel()

