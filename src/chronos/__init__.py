"""Top-level package for the CHRONOS benchmark.

This module exposes convenience constructors and metadata so external
applications can import `chronos` without traversing the subtree directly.
"""

from importlib.metadata import version

__all__ = ["__version__"]


def __getattr__(name: str):
    if name == "__version__":
        try:
            return version("chronos")
        except Exception:  # pragma: no cover - best effort
            return "0.0.0"
    msg = f"module 'chronos' has no attribute {name!r}"
    raise AttributeError(msg)

