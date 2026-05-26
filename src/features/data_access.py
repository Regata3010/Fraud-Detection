from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_FILES = ("train_transaction.csv", "train_identity.csv")


def _require_paths(data_dir: Path) -> dict[str, Path]:
    data_dir = Path(data_dir)
    paths = {name: data_dir / name for name in REQUIRED_FILES}
    missing = [name for name, path in paths.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing required Kaggle files in {data_dir}: {', '.join(missing)}"
        )
    return paths


def load_ieee_cis_train(
    data_dir: Path,
    nrows_transaction: int | None = None,
    nrows_identity: int | None = None,
) -> pd.DataFrame:
    paths = _require_paths(Path(data_dir))
    transaction = pd.read_csv(paths["train_transaction.csv"], nrows=nrows_transaction)
    identity = pd.read_csv(paths["train_identity.csv"], nrows=nrows_identity)
    return transaction.merge(identity, on="TransactionID", how="left")


def read_any_table(path: Path) -> pd.DataFrame:
    path = Path(path)
    
    # Robustness for Azure ML: if path is a directory, look for the first file inside
    if path.is_dir():
        files = [f for f in path.iterdir() if f.is_file() and not f.name.startswith(".")]
        if not files:
            raise FileNotFoundError(f"No files found in directory: {path}")
        path = files[0]
        
    suffixes = "".join(path.suffixes).lower()
    if suffixes.endswith(".csv") or suffixes.endswith(".csv.gz"):
        return pd.read_csv(path)
    if suffixes.endswith(".parquet"):
        return pd.read_parquet(path)
    if suffixes.endswith(".pkl") or suffixes.endswith(".pickle"):
        return pd.read_pickle(path)
        
    # Final fallback: if no extension but file exists, try reading as Parquet (common for Azure ML outputs)
    try:
        return pd.read_parquet(path)
    except Exception:
        raise ValueError(f"Unsupported input format or file corrupted: {path}")


def write_any_table(df: pd.DataFrame, path: Path) -> None:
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
    raise ValueError(f"Unsupported output format: {path}")
