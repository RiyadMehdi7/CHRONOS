"""Budget utilities for policy learning."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class BudgetManager:
    """Track monthly intervention budget."""

    monthly_budget: float
    epsilon: float = 1e-6

    def __post_init__(self) -> None:
        self.remaining_budget = float(self.monthly_budget)

    def reset(self) -> None:
        self.remaining_budget = float(self.monthly_budget)

    def can_afford(self, cost: float) -> bool:
        return (self.remaining_budget - cost) >= -self.epsilon

    def allocate(self, cost: float) -> bool:
        if self.can_afford(cost):
            self.remaining_budget -= cost
            return True
        return False

