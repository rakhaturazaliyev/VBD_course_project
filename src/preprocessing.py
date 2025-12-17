"""
Utility functions for loading and cleaning the AirQuality dataset.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import json

RAW_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "AirQuality.csv"
PROCESSED_PATH = Path(__file__).resolve().parent.parent / "data" / "processed"
LOG_PATH = Path(__file__).resolve().parent.parent / ".cursor" / "debug.log"


def _log(payload: dict) -> None:
    """
    Append a single NDJSON line to the debug log. Never raises.
    """
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload) + "\n")
    except Exception:
        # Logging must not break execution
        pass


def load_raw(path: Path | str | None = None) -> pd.DataFrame:
    """Load raw CSV with proper separators and decimals."""
    csv_path = Path(path) if path else RAW_PATH
    #region agent log
    _log({
        "sessionId": "debug-session",
        "runId": "pre-fix",
        "hypothesisId": "H1",
        "location": "preprocessing.py:load_raw",
        "message": "enter load_raw",
        "data": {"path": str(csv_path)},
        "timestamp": pd.Timestamp.utcnow().timestamp() * 1000,
    })
    #endregion
    df = pd.read_csv(csv_path, sep=";", decimal=",")
    #region agent log
    _log({
        "sessionId": "debug-session",
        "runId": "pre-fix",
        "hypothesisId": "H1",
        "location": "preprocessing.py:load_raw",
        "message": "loaded raw shape",
        "data": {"rows": int(df.shape[0]), "cols": int(df.shape[1])},
        "timestamp": pd.Timestamp.utcnow().timestamp() * 1000,
    })
    #endregion
    return df


def clean_air_quality(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean dataset:
    - drop trailing empty columns
    - replace sentinel -200 with NaN
    - combine Date + Time into datetime
    - sort by datetime and drop duplicates
    """
    df = df.copy()
    # Drop unnamed empty columns if present
    empty_cols = [c for c in df.columns if c.strip() == ""]
    #region agent log
    _log({
        "sessionId": "debug-session",
        "runId": "pre-fix",
        "hypothesisId": "H2",
        "location": "preprocessing.py:clean_air_quality",
        "message": "start clean",
        "data": {"empty_cols": empty_cols, "shape_start": [int(df.shape[0]), int(df.shape[1])]},
        "timestamp": pd.Timestamp.utcnow().timestamp() * 1000,
    })
    #endregion
    if empty_cols:
        df = df.drop(columns=empty_cols)

    # Replace sentinel values
    df = df.replace(-200, np.nan)

    # Compose datetime
    if {"Date", "Time"}.issubset(df.columns):
        df["datetime"] = pd.to_datetime(
            df["Date"] + " " + df["Time"], format="%d/%m/%Y %H.%M.%S", errors="coerce"
        )
        df = df.drop(columns=["Date", "Time"])
        df = df.sort_values("datetime").drop_duplicates(subset="datetime")
        df = df.set_index("datetime")
        #region agent log
        _log({
            "sessionId": "debug-session",
            "runId": "pre-fix",
            "hypothesisId": "H3",
            "location": "preprocessing.py:clean_air_quality",
            "message": "datetime parsed",
            "data": {
                "null_datetimes": int(df.index.isna().sum()),
                "shape_after_datetime": [int(df.shape[0]), int(df.shape[1])],
            },
            "timestamp": pd.Timestamp.utcnow().timestamp() * 1000,
        })
        #endregion

    # Drop columns with no information
    df = df.dropna(axis=1, how="all")
    missing_top = (
        df.isna().mean().sort_values(ascending=False).head(5).to_dict()
    )
    #region agent log
    _log({
        "sessionId": "debug-session",
        "runId": "pre-fix",
        "hypothesisId": "H4",
        "location": "preprocessing.py:clean_air_quality",
        "message": "end clean",
        "data": {
            "shape_end": [int(df.shape[0]), int(df.shape[1])],
            "missing_top": missing_top,
        },
        "timestamp": pd.Timestamp.utcnow().timestamp() * 1000,
    })
    #endregion
    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add simple cyclical time features derived from the datetime index."""
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame must be indexed by datetime to add time features.")

    out = df.copy()
    out["hour"] = out.index.hour
    out["dayofweek"] = out.index.dayofweek
    out["month"] = out.index.month
    # cyclical encodings
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    return out


def save_processed(df: pd.DataFrame, filename: str = "air_quality_clean.parquet") -> Path:
    """Save cleaned dataframe to processed folder."""
    PROCESSED_PATH.mkdir(parents=True, exist_ok=True)
    target = PROCESSED_PATH / filename
    df.to_parquet(target)
    return target

