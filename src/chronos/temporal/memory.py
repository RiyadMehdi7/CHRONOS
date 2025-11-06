"""Temporal memory modules for CHRONOS."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Iterable, Optional

import numpy as np


@dataclass
class ExponentialMovingAverage:
    """Simple EMA memory module."""

    alpha: float = 0.5
    state: Optional[np.ndarray] = None

    def update(self, vector: np.ndarray) -> np.ndarray:
        if self.state is None:
            self.state = vector.astype(np.float32)
        else:
            self.state = self.alpha * vector + (1 - self.alpha) * self.state
        return self.state


@dataclass
class AttentionMemory:
    """Fixed-size attention memory buffer."""

    window: int = 6
    temperature: float = 1.0
    buffer: Deque[np.ndarray] = field(init=False)

    def __post_init__(self) -> None:
        self.buffer = deque(maxlen=self.window)

    def push(self, vector: np.ndarray) -> None:
        self.buffer.append(vector.astype(np.float32))

    def context(self, query: Optional[np.ndarray] = None) -> np.ndarray:
        if not self.buffer:
            raise ValueError("No states stored in memory")
        stacked = np.stack(list(self.buffer))
        if query is None:
            weights = np.ones(len(self.buffer)) / len(self.buffer)
        else:
            logits = np.dot(stacked, query)
            logits = logits / max(self.temperature, 1e-6)
            exps = np.exp(logits - logits.max())
            weights = exps / exps.sum()
        return (weights[:, None] * stacked).sum(axis=0)

