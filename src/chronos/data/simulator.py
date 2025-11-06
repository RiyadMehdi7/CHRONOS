"""Synthetic structural causal model for CHRONOS."""

from __future__ import annotations

import json
from collections import deque
from dataclasses import asdict
from pathlib import Path
from typing import Deque, Dict, List, Tuple

import numpy as np
import pandas as pd

from .schemas import EmployeeSnapshot, InterventionAction, LoggedEvent, SimulatorConfig

FEATURE_NAMES = (
    "engagement",
    "tenure",
    "performance",
    "workload",
    "manager_score",
    "team_volatility",
    "comp_delta",
    "mobility_score",
)

HAZARD_WEIGHTS = np.array([0.9, -0.6, -0.8, 0.5, -0.7, 0.4, -0.9, -0.3])
ACTION_EFFECTS = {
    InterventionAction.NONE: np.zeros(len(FEATURE_NAMES)),
    InterventionAction.RAISE: np.array([0.4, 0.0, 0.1, -0.2, 0.0, -0.1, -0.5, 0.1]),
    InterventionAction.MENTOR: np.array([0.3, 0.0, 0.4, 0.0, 0.5, -0.2, 0.0, 0.3]),
    InterventionAction.TEAM_MOVE: np.array([0.1, 0.0, 0.2, -0.1, 0.3, -0.5, -0.2, 0.4]),
}


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-x))


def _init_state(rng: np.random.Generator) -> np.ndarray:
    base = rng.normal(0.0, 0.6, size=len(FEATURE_NAMES))
    base[FEATURE_NAMES.index("engagement")] = rng.beta(2.0, 2.0)
    base[FEATURE_NAMES.index("tenure")] = rng.uniform(0.0, 1.0)
    base[FEATURE_NAMES.index("performance")] = rng.normal(0.0, 0.5)
    base[FEATURE_NAMES.index("workload")] = rng.normal(0.0, 0.7)
    base[FEATURE_NAMES.index("manager_score")] = rng.normal(0.0, 0.4)
    base[FEATURE_NAMES.index("team_volatility")] = rng.normal(0.0, 0.5)
    base[FEATURE_NAMES.index("comp_delta")] = rng.normal(0.0, 0.3)
    base[FEATURE_NAMES.index("mobility_score")] = rng.normal(0.0, 0.5)
    return base


def _update_state(
    state: np.ndarray,
    action: InterventionAction,
    influence_queue: Deque[np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:
    noise = rng.normal(0.0, 0.05, size=len(FEATURE_NAMES))
    delayed_effect = influence_queue[0] if influence_queue else np.zeros_like(state)
    new_state = (
        0.75 * state
        + 0.20 * (influence_queue[-1] if influence_queue else np.zeros_like(state))
        + 0.05 * delayed_effect
        + ACTION_EFFECTS[action]
        + noise
    )
    new_state[FEATURE_NAMES.index("tenure")] = np.clip(
        state[FEATURE_NAMES.index("tenure")] + 1.0 / 120.0, 0.0, 1.5
    )
    new_state[FEATURE_NAMES.index("workload")] = float(
        np.clip(new_state[FEATURE_NAMES.index("workload")], -2.0, 2.5)
    )
    return new_state


def _hazard(state: np.ndarray) -> float:
    logit = np.dot(state, HAZARD_WEIGHTS)
    base = _sigmoid(logit)
    return float(np.clip(base, 1e-4, 0.95))


def _ema(memory: np.ndarray, state: np.ndarray, alpha: float) -> np.ndarray:
    return alpha * state + (1 - alpha) * memory


def simulate_cohort(
    output_dir: str | Path,
    config: SimulatorConfig | None = None,
    *,
    return_dataframe: bool = False,
) -> pd.DataFrame | None:
    """Simulate logged bandit data respecting the specification.

    Parameters
    ----------
    output_dir:
        Directory where artefacts (parquet/csv/config) are written.
    config:
        Optional :class:`SimulatorConfig`. When omitted a default configuration
        aligned with the experiment specification is used.
    return_dataframe:
        When ``True`` the logged events dataframe is returned. Otherwise the
        function writes parquet/csv files and returns ``None``.
    """

    cfg = config or SimulatorConfig()
    rng = np.random.default_rng(cfg.seed)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    all_events: List[Dict[str, object]] = []
    fairness_groups = list(cfg.fairness_groups)

    for employee_id in range(cfg.n_employees):
        current_state = _init_state(rng)
        memory = current_state.copy()
        alive = True
        action_queue: Deque[np.ndarray] = deque(
            [np.zeros_like(current_state)] * (cfg.delay + 1), maxlen=cfg.delay + 1
        )
        group = fairness_groups[employee_id % len(fairness_groups)]
        survival_weight = 1.0

        for month in range(cfg.months):
            if not alive:
                break

            hazard = _hazard(current_state)
            group_bias = 0.15 if group == fairness_groups[0] else -0.1
            propensities = _behaviour_policy(
                current_state, hazard, cfg, rng, group_bias
            )
            actions_array = np.array(list(propensities.keys()), dtype=object)
            probabilities = np.array(list(propensities.values()), dtype=float)
            action = InterventionAction.from_any(
                rng.choice(actions_array, p=probabilities)
            )

            action_cost = cfg.cost_for(action)
            churn_event, reward = _sample_outcome(rng, hazard, action)

            snapshot = EmployeeSnapshot(
                employee_id=employee_id,
                month=month,
                state={name: float(current_state[idx]) for idx, name in enumerate(FEATURE_NAMES)},
                memory={
                    name: float(memory[idx]) for idx, name in enumerate(FEATURE_NAMES)
                },
            )

            event = LoggedEvent(
                snapshot=snapshot,
                action=action,
                cost=action_cost,
                reward=reward,
                churn_event=churn_event,
                time_to_event=float(month + 1),
                survival_weight=survival_weight,
                propensity=float(propensities[action]),
                group=group,
            )
            all_events.append(event.to_dict())

            influence = ACTION_EFFECTS[action] * (1.0 - churn_event)
            action_queue.append(influence)
            current_state = _update_state(current_state, action, action_queue, rng)
            memory = _ema(memory, current_state, alpha=0.5)
            survival_weight *= 1.0 - churn_event * hazard

            if churn_event:
                alive = False

    df = pd.DataFrame(all_events)

    (output_path / "logs.parquet").parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path / "logs.parquet", index=False)
    df.to_csv(output_path / "logs.csv", index=False)

    with (output_path / "config.json").open("w", encoding="utf-8") as fp:
        json.dump(asdict(cfg), fp, indent=2)

    return df if return_dataframe else None


def _behaviour_policy(
    state: np.ndarray,
    hazard: float,
    cfg: SimulatorConfig,
    rng: np.random.Generator,
    group_bias: float,
) -> Dict[InterventionAction, float]:
    logits: Dict[InterventionAction, float] = {}
    state_signal = float(np.dot(state, HAZARD_WEIGHTS))
    for action in InterventionAction:
        if action is InterventionAction.NONE:
            logits[action] = -0.5 + group_bias + 0.02 * state_signal
            continue
        effect = ACTION_EFFECTS[action]
        gain = float(np.dot(effect, -HAZARD_WEIGHTS))
        cost_penalty = cfg.cost_for(action) / max(cfg.monthly_budget, 1.0)
        logits[action] = (
            gain
            - cost_penalty
            + group_bias
            - 0.05 * state_signal
            + rng.normal(0.0, 0.1)
        )

    logits[InterventionAction.NONE] += hazard * -0.5
    exps = np.exp(np.array(list(logits.values())))
    probs = exps / exps.sum()
    return dict(zip(logits.keys(), probs))


def _sample_outcome(
    rng: np.random.Generator,
    hazard: float,
    action: InterventionAction,
) -> Tuple[int, float]:
    action_bonus = 0.15 if action is InterventionAction.RAISE else 0.1
    adjusted_hazard = float(np.clip(hazard - action_bonus, 1e-4, 0.99))
    churn = int(rng.random() < adjusted_hazard)
    reward = float(1.0 - adjusted_hazard)
    return churn, reward

