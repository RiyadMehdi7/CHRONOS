"""CATE estimation utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Mapping, Optional, Sequence

import numpy as np
from sklearn.base import RegressorMixin, clone
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression

from ..data.schemas import InterventionAction

try:  # pragma: no cover - optional dependency
    from econml.dr import DRLearner as EconMLDRLearner
except Exception:  # pragma: no cover - degrade gracefully
    EconMLDRLearner = None


@dataclass
class CATERegressor:
    """Simple multi-action T-learner."""

    actions: Sequence[InterventionAction]
    control_action: InterventionAction = InterventionAction.NONE
    base_estimator: RegressorMixin = field(default_factory=GradientBoostingRegressor)
    models: Dict[InterventionAction, RegressorMixin] = field(init=False)
    control_model: RegressorMixin = field(init=False)

    def __post_init__(self) -> None:
        self.models = {}

    def fit(
        self,
        X: np.ndarray,
        action: Sequence[InterventionAction],
        y: np.ndarray,
        *,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "CATERegressor":
        action = np.asarray([InterventionAction.from_any(a).value for a in action])
        y = np.asarray(y)
        control_mask = action == self.control_action.value
        if control_mask.sum() == 0:
            raise ValueError("Control action has no samples")

        self.control_model = clone(self.base_estimator)
        self.control_model.fit(X[control_mask], y[control_mask])

        for act in self.actions:
            if act == self.control_action:
                continue
            treat_mask = action == act.value
            if treat_mask.sum() == 0:
                continue
            model = clone(self.base_estimator)
            model.fit(X[treat_mask], y[treat_mask])
            self.models[act] = model
        return self

    def effect(self, X: np.ndarray, action: InterventionAction) -> np.ndarray:
        if action == self.control_action:
            return np.zeros(X.shape[0])
        if action not in self.models:
            raise ValueError(f"Action {action.value} not fitted")
        control_pred = self.control_model.predict(X)
        treat_pred = self.models[action].predict(X)
        return treat_pred - control_pred

    def policy_scores(self, X: np.ndarray) -> Mapping[InterventionAction, np.ndarray]:
        scores: Dict[InterventionAction, np.ndarray] = {}
        for act in self.actions:
            scores[act] = self.effect(X, act)
        return scores


@dataclass
class MetalearnerFactory:
    """Factory to build CATE estimators with consistent defaults."""

    base_estimator: RegressorMixin = field(default_factory=GradientBoostingRegressor)

    def build(self, actions: Iterable[InterventionAction]) -> CATERegressor:
        return CATERegressor(actions=list(actions), base_estimator=self.base_estimator)


@dataclass
class DRLearner:
    """Wrapper around econml's DRLearner with safe defaults."""

    actions: Sequence[InterventionAction]
    control_action: InterventionAction = InterventionAction.NONE
    treatment_model: Optional[RegressorMixin] = None
    outcome_model: Optional[RegressorMixin] = None
    propensity_model: Optional[LogisticRegression] = None
    learner: Optional[EconMLDRLearner] = None

    def _ensure_available(self) -> None:
        if EconMLDRLearner is None:
            raise RuntimeError("econml must be installed to use DRLearner")

    def fit(
        self,
        X: np.ndarray,
        action: Sequence[InterventionAction],
        y: np.ndarray,
        *,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "DRLearner":
        self._ensure_available()
        treatments = np.asarray([InterventionAction.from_any(a).value for a in action])
        mapping = {act.value: idx for idx, act in enumerate(self.actions)}
        encoded = np.vectorize(mapping.get)(treatments)
        self.learner = EconMLDRLearner(
            model_regression=self.outcome_model or GradientBoostingRegressor(),
            model_propensity=self.propensity_model
            or LogisticRegression(multi_class="auto", max_iter=200),
            model_final=self.treatment_model or GradientBoostingRegressor(),
            categories=list(range(len(self.actions))),
        )
        self.learner.fit(Y=y, T=encoded, X=X, sample_weight=sample_weight)
        return self

    def effect(self, X: np.ndarray) -> np.ndarray:
        if self.learner is None:
            raise RuntimeError("Learner not fitted")
        return self.learner.effect(X)

