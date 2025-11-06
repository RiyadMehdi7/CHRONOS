"""Data schemas for the CHRONOS benchmark.

The simulator, loaders, and downstream modules share these typed containers to
avoid brittle dictionary passing. The dataclasses intentionally remain
lightweight so they can be used with pandas by calling ``to_dict``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Iterable, Mapping, MutableMapping, Optional


class InterventionAction(str, Enum):
    """Supported interventions."""

    NONE = "none"
    RAISE = "raise"
    MENTOR = "mentor"
    TEAM_MOVE = "team_move"

    @classmethod
    def from_any(cls, value: str | "InterventionAction") -> "InterventionAction":
        if isinstance(value, cls):
            return value
        try:
            return cls(value.lower())
        except Exception as exc:  # pragma: no cover - defensive branch
            msg = f"Unknown intervention action: {value!r}"
            raise ValueError(msg) from exc


@dataclass(slots=True)
class EmployeeSnapshot:
    """State of an employee for a given month."""

    employee_id: int
    month: int
    state: MutableMapping[str, float]
    memory: Optional[MutableMapping[str, float]] = None

    def to_dict(self) -> Dict[str, float | int]:
        base: Dict[str, float | int] = {
            "employee_id": self.employee_id,
            "month": self.month,
        }
        base.update(self.state)
        if self.memory:
            base.update({f"mem_{k}": v for k, v in self.memory.items()})
        return base


@dataclass(slots=True)
class LoggedEvent:
    """Logged bandit style event."""

    snapshot: EmployeeSnapshot
    action: InterventionAction
    cost: float
    reward: float
    churn_event: int
    time_to_event: float
    survival_weight: float
    propensity: float
    group: str

    def to_dict(self) -> Dict[str, float | int | str]:
        payload = self.snapshot.to_dict()
        payload.update(
            {
                "action": self.action.value,
                "cost": self.cost,
                "reward": self.reward,
                "churn_event": self.churn_event,
                "time_to_event": self.time_to_event,
                "survival_weight": self.survival_weight,
                "propensity": self.propensity,
                "group": self.group,
            }
        )
        return payload


@dataclass(slots=True)
class SimulatorConfig:
    """Configuration namespace for ``simulate_cohort``."""

    n_employees: int = 500
    months: int = 24
    confounding: float = 0.3
    delay: int = 2
    costs: Mapping[InterventionAction, float] = field(
        default_factory=lambda: {
            InterventionAction.RAISE: 500.0,
            InterventionAction.MENTOR: 150.0,
            InterventionAction.TEAM_MOVE: 300.0,
            InterventionAction.NONE: 0.0,
        }
    )
    monthly_budget: float = 10_000.0
    seed: Optional[int] = 42
    fairness_groups: Iterable[str] = field(
        default_factory=lambda: ["A", "B"]
    )

    def cost_for(self, action: InterventionAction) -> float:
        return float(self.costs.get(action, 0.0))

