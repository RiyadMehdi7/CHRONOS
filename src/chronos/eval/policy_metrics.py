"""Policy evaluation metrics."""

from __future__ import annotations

import numpy as np


def inverse_propensity_score(
    rewards: np.ndarray,
    target_prob: np.ndarray,
    logging_prob: np.ndarray,
) -> float:
    weights = np.divide(target_prob, logging_prob, out=np.zeros_like(target_prob), where=logging_prob > 0)
    return float(np.mean(weights * rewards))


def self_normalized_ips(
    rewards: np.ndarray,
    target_prob: np.ndarray,
    logging_prob: np.ndarray,
) -> float:
    weights = np.divide(target_prob, logging_prob, out=np.zeros_like(target_prob), where=logging_prob > 0)
    denom = weights.sum()
    if denom == 0:
        return 0.0
    return float(np.dot(weights, rewards) / denom)


def doubly_robust_policy_value(
    rewards: np.ndarray,
    target_prob: np.ndarray,
    logging_prob: np.ndarray,
    q_values: np.ndarray,
) -> float:
    ips_term = inverse_propensity_score(rewards - q_values, target_prob, logging_prob)
    direct_term = float(np.mean(q_values))
    return ips_term + direct_term


def budget_violation(costs: np.ndarray, budget: float) -> float:
    overspend = np.maximum(0.0, np.sum(costs) - budget)
    return float(overspend)

