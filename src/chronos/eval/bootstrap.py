"""Bootstrap utilities."""

from __future__ import annotations

from typing import Callable, Iterable, Tuple

import numpy as np


def bootstrap_ci(
    data: np.ndarray,
    statistic: Callable[[np.ndarray], float],
    *,
    samples: int = 1000,
    alpha: float = 0.05,
) -> Tuple[float, float]:
    values = []
    n = len(data)
    rng = np.random.default_rng(42)
    for _ in range(samples):
        resample = rng.choice(data, size=n, replace=True)
        values.append(statistic(resample))
    lower = np.percentile(values, 100 * (alpha / 2))
    upper = np.percentile(values, 100 * (1 - alpha / 2))
    return float(lower), float(upper)

