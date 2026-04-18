from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fraud_week1.drift_simulator import generate_shift_scenarios
from fraud_week1.io_utils import load_ieee_cis_train, read_tabular
from fraud_week1.psi import PSIDriftDetector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate drift scenarios and score PSI.")
    parser.add_argument(
        "--input-path",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "train_merged.csv.gz",
        help="Merged dataset path. If absent, raw files from --data-dir are loaded.",
    )
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument("--target-col", type=str, default="isFraud")
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "drift"
    )
    parser.add_argument("--sample-rows", type=int, default=120000)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def _load_dataset(input_path: Path, data_dir: Path, sample_rows: int) -> pd.DataFrame:
    if input_path.exists():
        df = read_tabular(input_path)
    else:
        df = load_ieee_cis_train(data_dir)
    if sample_rows and len(df) > sample_rows:
        df = df.sample(n=sample_rows, random_state=42)
    return df.reset_index(drop=True)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    df = _load_dataset(args.input_path, args.data_dir, args.sample_rows)
    features = df.drop(columns=[args.target_col]) if args.target_col in df.columns else df
    reference, current = train_test_split(
        features, test_size=0.3, random_state=args.random_state
    )

    detector = PSIDriftDetector().fit(reference)
    scenarios = generate_shift_scenarios(current, seed=args.random_state)

    summary: dict[str, dict[str, float | int]] = {}
    for name, shifted in scenarios.items():
        scored = detector.score(shifted)
        scored.to_csv(args.output_dir / f"psi_{name}.csv", index=False)
        summary[name] = {
            "avg_psi": float(scored["psi"].mean()),
            "max_psi": float(scored["psi"].max()),
            "moderate_or_higher_count": int((scored["level"] != "low").sum()),
            "high_count": int((scored["level"] == "high").sum()),
        }

    summary_path = args.output_dir / "drift_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Drift summary written to: {summary_path}")
    for name, metrics in summary.items():
        print(
            f"{name}: avg_psi={metrics['avg_psi']:.4f}, "
            f"high={metrics['high_count']}, "
            f"moderate+={metrics['moderate_or_higher_count']}"
        )


if __name__ == "__main__":
    main()
