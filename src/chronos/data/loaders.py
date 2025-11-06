"""Data loaders for CHRONOS datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Iterator, List

import pandas as pd

from .schemas import EmployeeSnapshot, InterventionAction, LoggedEvent


def load_events(path: str | Path) -> pd.DataFrame:
    """Load logged events from parquet or csv."""

    file_path = Path(path)
    if file_path.suffix == ".parquet":
        return pd.read_parquet(file_path)
    if file_path.suffix == ".csv":
        return pd.read_csv(file_path)
    raise ValueError(f"Unsupported file extension: {file_path.suffix}")


def iter_logged_events(df: pd.DataFrame) -> Iterator[LoggedEvent]:
    """Yield :class:`LoggedEvent` rows from a dataframe."""

    feature_cols = [col for col in df.columns if col not in {
        "employee_id",
        "month",
        "action",
        "cost",
        "reward",
        "churn_event",
        "time_to_event",
        "survival_weight",
        "propensity",
        "group",
    }]

    for row in df.itertuples(index=False):
        state = {col: getattr(row, col) for col in feature_cols if not col.startswith("mem_")}
        memory = {col[4:]: getattr(row, col) for col in feature_cols if col.startswith("mem_")}
        snapshot = EmployeeSnapshot(
            employee_id=int(getattr(row, "employee_id")),
            month=int(getattr(row, "month")),
            state=state,
            memory=memory or None,
        )
        event = LoggedEvent(
            snapshot=snapshot,
            action=InterventionAction.from_any(getattr(row, "action")),
            cost=float(getattr(row, "cost")),
            reward=float(getattr(row, "reward")),
            churn_event=int(getattr(row, "churn_event")),
            time_to_event=float(getattr(row, "time_to_event")),
            survival_weight=float(getattr(row, "survival_weight")),
            propensity=float(getattr(row, "propensity")),
            group=str(getattr(row, "group")),
        )
        yield event


def split_train_validation(df: pd.DataFrame, *, validation_ratio: float = 0.2) -> List[pd.DataFrame]:
    """Split dataframe into train/validation respecting employee boundaries."""

    employees = df["employee_id"].unique()
    split = int(len(employees) * (1 - validation_ratio))
    train_ids = set(employees[:split])
    train_df = df[df["employee_id"].isin(train_ids)].reset_index(drop=True)
    valid_df = df[~df["employee_id"].isin(train_ids)].reset_index(drop=True)
    return [train_df, valid_df]

