"""Counterfactual rollout utilities."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Iterable, Tuple

import numpy as np

from ..data.schemas import InterventionAction, SimulatorConfig
from ..data import simulator as sim


TransitionFn = Callable[[np.ndarray, InterventionAction, Deque[np.ndarray], np.random.Generator], np.ndarray]
HazardFn = Callable[[np.ndarray], float]


@dataclass
class CounterfactualRollout:
    """Simulate counterfactual trajectories using SCM transitions."""

    config: SimulatorConfig = field(default_factory=SimulatorConfig)
    transition_fn: TransitionFn = sim._update_state  # type: ignore[attr-defined]
    hazard_fn: HazardFn = sim._hazard  # type: ignore[attr-defined]

    def rollout(
        self,
        initial_state: np.ndarray,
        actions: Iterable[InterventionAction],
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, np.ndarray]:
        state = initial_state.copy()
        paths = []
        hazards = []
        influence_queue = deque(
            [np.zeros_like(state)] * (self.config.delay + 1), maxlen=self.config.delay + 1
        )
        for action in actions:
            hazard = self.hazard_fn(state)
            hazards.append(hazard)
            influence_queue.append(sim.ACTION_EFFECTS[action])
            state = self.transition_fn(state, action, influence_queue, rng)
            paths.append(state.copy())
        return np.stack(paths), np.asarray(hazards)

