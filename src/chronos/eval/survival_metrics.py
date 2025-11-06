"""Survival evaluation metrics."""

from __future__ import annotations

import numpy as np
from lifelines.utils import concordance_index


def c_index(durations: np.ndarray, predictions: np.ndarray, events: np.ndarray) -> float:
    return float(concordance_index(durations, -predictions, events))


def integrated_brier_score(
    durations: np.ndarray,
    predictions: np.ndarray,
    events: np.ndarray,
    times: np.ndarray,
) -> float:
    scores = []
    for t in times:
        mask = durations >= t
        if not np.any(mask):
            continue
        surv_pred = np.clip(predictions[mask], 0.0, 1.0)
        observed = (durations[mask] > t).astype(float)
        scores.append(np.mean((surv_pred - observed) ** 2))
    if not scores:
        return 0.0
    return float(np.mean(scores))

