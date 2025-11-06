"""Survival analysis backbones."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

try:  # pragma: no cover - optional dependency
    import torch
    from pycox.models import CoxPH
    from pycox.preprocessing.label_transform import LabTransDiscreteTime
except Exception:  # pragma: no cover - executed when pycox not available
    torch = None
    CoxPH = None
    LabTransDiscreteTime = None


class BaseSurvivalModel:
    """Interface for survival models."""

    def fit(self, *args, **kwargs):  # pragma: no cover - interface method
        raise NotImplementedError

    def predict_risk(self, *args, **kwargs):  # pragma: no cover - interface method
        raise NotImplementedError

    def predict_survival(self, *args, **kwargs):  # pragma: no cover - interface method
        raise NotImplementedError


@dataclass
class CoxSurvivalModel(BaseSurvivalModel):
    """Lifelines Cox PH wrapper."""

    penalizer: float = 0.01
    model: CoxPHFitter = CoxPHFitter()

    def fit(self, df: pd.DataFrame, duration_col: str, event_col: str) -> "CoxSurvivalModel":
        self.model = CoxPHFitter(penalizer=self.penalizer)
        self.model.fit(df, duration_col=duration_col, event_col=event_col)
        return self

    def predict_risk(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict_partial_hazard(df).to_numpy()

    def predict_survival(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.model.predict_survival_function(df)


@dataclass
class DeepSurvModel(BaseSurvivalModel):
    """PyCox-based DeepSurv wrapper."""

    hidden_sizes: Iterable[int] = (64, 32)
    epochs: int = 30
    learning_rate: float = 1e-3
    batch_size: int = 128
    model: Optional[CoxPH] = None
    labtrans: Optional[LabTransDiscreteTime] = None

    def _assert_available(self) -> None:
        if torch is None or CoxPH is None or LabTransDiscreteTime is None:
            raise RuntimeError(
                "pycox and torch must be installed to use DeepSurvModel"
            )

    def fit(
        self,
        x: np.ndarray,
        durations: np.ndarray,
        events: np.ndarray,
    ) -> "DeepSurvModel":
        self._assert_available()
        in_features = x.shape[1]
        self.labtrans = LabTransDiscreteTime(cuts=10)
        y = self.labtrans.fit_transform(durations, events)
        net = torch.nn.Sequential(
            torch.nn.Linear(in_features, self.hidden_sizes[0]),
            torch.nn.ReLU(),
            torch.nn.BatchNorm1d(self.hidden_sizes[0]),
            torch.nn.Linear(self.hidden_sizes[0], self.hidden_sizes[1]),
            torch.nn.ReLU(),
            torch.nn.Linear(self.hidden_sizes[1], self.labtrans.out_features),
        )
        self.model = CoxPH(net, torch.optim.Adam(net.parameters(), self.learning_rate))
        self.model.fit(x, y, batch_size=self.batch_size, epochs=self.epochs, verbose=False)
        return self

    def predict_risk(self, x: np.ndarray) -> np.ndarray:
        self._assert_available()
        assert self.model is not None
        return self.model.predict_risk(x).detach().cpu().numpy()

    def predict_survival(self, x: np.ndarray) -> np.ndarray:
        self._assert_available()
        assert self.model is not None and self.labtrans is not None
        surv = self.model.predict_surv_df(x)
        return surv.to_numpy()

