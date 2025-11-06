"""Data utilities for the CHRONOS benchmark."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - help type checkers without runtime import
    from .schemas import EmployeeSnapshot, InterventionAction, LoggedEvent
    from .simulator import simulate_cohort

__all__ = [
    "EmployeeSnapshot",
    "InterventionAction",
    "LoggedEvent",
    "simulate_cohort",
]


def __getattr__(name: str):
    if name in __all__:
        if name == "simulate_cohort":
            from .simulator import simulate_cohort as fn

            return fn
        from .schemas import EmployeeSnapshot, InterventionAction, LoggedEvent

        return {
            "EmployeeSnapshot": EmployeeSnapshot,
            "InterventionAction": InterventionAction,
            "LoggedEvent": LoggedEvent,
        }[name]
    raise AttributeError(name)

