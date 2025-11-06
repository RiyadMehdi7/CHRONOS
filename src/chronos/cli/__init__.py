"""Command line interfaces for CHRONOS.

Modules expose their own ``main`` functions; this package intentionally avoids
importing them eagerly so ``python -m chronos.cli.<command>`` runs without
duplicate-import runtime warnings.
"""

__all__ = [
    "simulate",
    "train",
    "learn_policy",
    "evaluate",
    "ablate",
]

