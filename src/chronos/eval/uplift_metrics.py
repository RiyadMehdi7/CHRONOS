"""Uplift evaluation metrics."""

from __future__ import annotations

import numpy as np


def qini(uplift: np.ndarray, treatment: np.ndarray, outcome: np.ndarray) -> float:
    order = np.argsort(uplift)[::-1]
    treatment = treatment[order]
    outcome = outcome[order]
    cum_treat = np.cumsum(treatment)
    cum_control = np.cumsum(1 - treatment)
    cum_outcome_treat = np.cumsum(outcome * treatment)
    cum_outcome_control = np.cumsum(outcome * (1 - treatment))
    with np.errstate(divide="ignore", invalid="ignore"):
        treat_rate = np.divide(cum_outcome_treat, cum_treat, out=np.zeros_like(cum_treat, dtype=float), where=cum_treat > 0)
        control_rate = np.divide(cum_outcome_control, cum_control, out=np.zeros_like(cum_control, dtype=float), where=cum_control > 0)
    qini_curve = treat_rate - control_rate
    return float(np.trapz(qini_curve))


def pehe(true_effect: np.ndarray, pred_effect: np.ndarray) -> float:
    return float(np.sqrt(np.mean((true_effect - pred_effect) ** 2)))

