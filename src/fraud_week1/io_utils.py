from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_TRAIN_FILES = ("train_transaction.csv", "train_identity.csv")


def ensure_paths(data_dir: Path) -> dict[str, Path]:
    """Validate local IEEE-CIS train files and return canonical paths."""
    data_dir = Path(data_dir)
    paths = {name: data_dir / name for name in REQUIRED_TRAIN_FILES}
    missing = [name for name, path in paths.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing required dataset files in {data_dir}: {', '.join(missing)}"
        )
    return paths


def optimize_memory(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast numerics and compact low-cardinality strings."""
    optimized = df.copy()
    for col in optimized.columns:
        series = optimized[col]
        if pd.api.types.is_integer_dtype(series):
            optimized[col] = pd.to_numeric(series, downcast="integer")
        elif pd.api.types.is_float_dtype(series):
            optimized[col] = pd.to_numeric(series, downcast="float")
        elif pd.api.types.is_object_dtype(series):
            nunique = series.nunique(dropna=True)
            if nunique and nunique <= 500:
                optimized[col] = series.astype("category")
    return optimized


def load_ieee_cis_train(
    data_dir: Path,
    nrows_transaction: int | None = None,
    nrows_identity: int | None = None,
    optimize_dtypes: bool = True,
) -> pd.DataFrame:
    """Load and merge train_transaction + train_identity on TransactionID."""
    paths = ensure_paths(Path(data_dir))
    tx = pd.read_csv(paths["train_transaction.csv"], nrows=nrows_transaction)
    identity = pd.read_csv(paths["train_identity.csv"], nrows=nrows_identity)
    merged = tx.merge(identity, on="TransactionID", how="left")
    if optimize_dtypes:
        merged = optimize_memory(merged)
    return merged


def summarize_dataframe(df: pd.DataFrame, target_col: str = "isFraud") -> dict[str, Any]:
    """Create a compact schema + imbalance summary."""
    missing_pct = (df.isna().mean() * 100.0).sort_values(ascending=False)
    summary: dict[str, Any] = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "top_missing_pct": {
            col: round(float(value), 3) for col, value in missing_pct.head(25).items()
        },
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
    }
    if target_col in df.columns:
        target = df[target_col].astype(float)
        summary["target"] = {
            "name": target_col,
            "positive_rate": round(float(target.mean()), 6),
            "positive_count": int(target.sum()),
            "negative_count": int((1.0 - target).sum()),
        }
    return summary


def write_json(payload: dict[str, Any], output_path: Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def read_tabular(path: Path) -> pd.DataFrame:
    path = Path(path)
    suffixes = "".join(path.suffixes)
    if suffixes.endswith(".csv") or suffixes.endswith(".csv.gz"):
        return pd.read_csv(path)
    if suffixes.endswith(".parquet"):
        return pd.read_parquet(path)
    if suffixes.endswith(".pkl") or suffixes.endswith(".pickle"):
        return pd.read_pickle(path)
    raise ValueError(f"Unsupported file format for {path}")


def write_tabular(df: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffixes = "".join(path.suffixes)
    if suffixes.endswith(".csv") or suffixes.endswith(".csv.gz"):
        df.to_csv(path, index=False)
        return
    if suffixes.endswith(".parquet"):
        df.to_parquet(path, index=False)
        return
    if suffixes.endswith(".pkl") or suffixes.endswith(".pickle"):
        df.to_pickle(path)
        return
    raise ValueError(f"Unsupported output format for {path}")
