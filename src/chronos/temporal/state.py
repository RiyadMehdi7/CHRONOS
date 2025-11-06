"""State featurisation utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Mapping, Sequence

import numpy as np
from sklearn.preprocessing import StandardScaler

from ..data.schemas import EmployeeSnapshot


@dataclass
class FeatureScaler:
    """Wrapper around :class:`sklearn.preprocessing.StandardScaler`."""

    feature_names: Sequence[str]
    _scaler: StandardScaler = field(default_factory=StandardScaler)

    def fit(self, snapshots: Iterable[EmployeeSnapshot]) -> "FeatureScaler":
        matrix = np.vstack([
            [snapshot.state[name] for name in self.feature_names]
            for snapshot in snapshots
        ])
        self._scaler.fit(matrix)
        return self

    def transform(self, snapshot: EmployeeSnapshot) -> np.ndarray:
        vector = np.array([snapshot.state[name] for name in self.feature_names])
        return self._scaler.transform(vector.reshape(1, -1))[0]

    def inverse_transform(self, vector: np.ndarray) -> Mapping[str, float]:
        values = self._scaler.inverse_transform(vector.reshape(1, -1))[0]
        return dict(zip(self.feature_names, values))


@dataclass
class StateAssembler:
    """Concatenate state and optional memory representations."""

    context_order: Sequence[str] = field(
        default_factory=lambda: [
            "engagement",
            "tenure",
            "performance",
            "workload",
            "manager_score",
            "team_volatility",
            "comp_delta",
            "mobility_score",
        ]
    )

    def assemble(self, snapshot: EmployeeSnapshot, *, include_memory: bool = True) -> np.ndarray:
        parts: List[float] = [snapshot.state[name] for name in self.context_order]
        if include_memory and snapshot.memory:
            parts.extend(snapshot.memory.get(name, 0.0) for name in self.context_order)
        return np.asarray(parts, dtype=np.float32)

