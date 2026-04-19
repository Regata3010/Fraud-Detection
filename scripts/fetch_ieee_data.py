from __future__ import annotations

import argparse
import os
import subprocess
import zipfile
from pathlib import Path


import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "raw"
KAGGLE_COMPETITION = "ieee-fraud-detection"
KAGGLE_TRAIN_FILES = ("train_transaction.csv", "train_identity.csv")
MIRROR_PARQUET_URL = (
    "https://huggingface.co/datasets/Kshitijbhatt1998/"
    "ieee-fraud-detection-pipeline-features/resolve/main/fraud_features.parquet?download=true"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch IEEE-CIS train CSV files into data/raw."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Destination directory for train_transaction.csv and train_identity.csv.",
    )
    parser.add_argument(
        "--source",
        choices=("auto", "kaggle", "mirror"),
        default="auto",
        help="Download source. auto prefers Kaggle, then falls back to mirror.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing local CSVs.",
    )
    return parser.parse_args()


def _kaggle_auth_available() -> bool:
    has_env = bool(os.getenv("KAGGLE_USERNAME")) and bool(os.getenv("KAGGLE_KEY"))
    has_file = (Path.home() / ".kaggle" / "kaggle.json").exists()
    return has_env or has_file


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def _download_from_kaggle(data_dir: Path, force: bool) -> None:
    for csv_name in KAGGLE_TRAIN_FILES:
        csv_path = data_dir / csv_name
        if csv_path.exists() and not force:
            continue

        _run(
            [
                "kaggle",
                "competitions",
                "download",
                "-c",
                KAGGLE_COMPETITION,
                "-f",
                csv_name,
                "-p",
                str(data_dir),
            ]
        )
        zip_path = data_dir / f"{csv_name}.zip"
        if not zip_path.exists():
            raise FileNotFoundError(f"Expected Kaggle archive not found: {zip_path}")
        with zipfile.ZipFile(zip_path) as archive:
            archive.extract(csv_name, path=data_dir)
        zip_path.unlink(missing_ok=True)

    _validate_csvs(data_dir)


def _download_mirror_parquet(data_dir: Path) -> Path:
    parquet_path = data_dir / "fraud_features.parquet"
    _run(
        [
            "curl",
            "-L",
            "--fail",
            "-o",
            str(parquet_path),
            MIRROR_PARQUET_URL,
        ]
    )
    return parquet_path


def _convert_mirror_to_expected_csvs(parquet_path: Path, data_dir: Path) -> None:
    frame = pd.read_parquet(parquet_path)
    rename_map = {
        "transaction_id": "TransactionID",
        "transaction_dt": "TransactionDT",
        "transaction_amt": "TransactionAmt",
        "is_fraud": "isFraud",
        "product_cd": "ProductCD",
        "purchaser_email_domain": "P_emaildomain",
        "recipient_email_domain": "R_emaildomain",
        "device_type": "DeviceType",
    }
    for i in range(1, 10):
        encoded = f"M{i}_enc"
        decoded = f"M{i}"
        if encoded in frame.columns and decoded not in frame.columns:
            rename_map[encoded] = decoded

    frame = frame.rename(columns=rename_map)
    if "TransactionID" not in frame.columns:
        raise ValueError("Mirror dataset does not include transaction IDs.")

    identity_cols = ["TransactionID"]
    identity_cols.extend([col for col in frame.columns if col.startswith("id_")])
    if "DeviceType" in frame.columns:
        identity_cols.append("DeviceType")
    identity_cols = list(dict.fromkeys(identity_cols))

    identity = frame[identity_cols].copy()
    if "has_identity" in frame.columns:
        identity = identity.loc[frame["has_identity"].fillna(0).astype(int) == 1]
    else:
        non_key = [col for col in identity.columns if col != "TransactionID"]
        if non_key:
            identity = identity.loc[identity[non_key].notna().any(axis=1)]
    identity = identity.drop_duplicates(subset="TransactionID", keep="first")

    drop_from_transaction = [col for col in identity_cols if col != "TransactionID"]
    transaction = frame.drop(columns=drop_from_transaction, errors="ignore")

    transaction_path = data_dir / "train_transaction.csv"
    identity_path = data_dir / "train_identity.csv"
    transaction.to_csv(transaction_path, index=False)
    identity.to_csv(identity_path, index=False)

    _validate_csvs(data_dir)


def _validate_csvs(data_dir: Path) -> None:
    missing = [name for name in KAGGLE_TRAIN_FILES if not (data_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing required dataset files in {data_dir}: {', '.join(missing)}"
        )


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir
    data_dir.mkdir(parents=True, exist_ok=True)

    source = args.source
    if source == "auto":
        source = "kaggle" if _kaggle_auth_available() else "mirror"

    if source == "kaggle":
        _download_from_kaggle(data_dir=data_dir, force=args.force)
        print(f"Downloaded Kaggle files to {data_dir}")
        return

    parquet_path = _download_mirror_parquet(data_dir=data_dir)
    _convert_mirror_to_expected_csvs(parquet_path=parquet_path, data_dir=data_dir)
    print(
        "Created train_transaction.csv and train_identity.csv from public mirror at "
        f"{data_dir}"
    )
    print(
        "Note: mirror files are transformed equivalents and not the official Kaggle raw CSVs."
    )


if __name__ == "__main__":
    main()
