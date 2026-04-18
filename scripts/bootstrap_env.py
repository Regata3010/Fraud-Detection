from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bootstrap local Week 1 environment.")
    parser.add_argument(
        "--install",
        action="store_true",
        help="Install dependencies from requirements.txt.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    requirements = root / "requirements.txt"
    if not requirements.exists():
        raise FileNotFoundError(f"Missing dependency file: {requirements}")

    if args.install:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-r", str(requirements)]
        )
        print("Dependencies installed.")
        return

    print(f"Ready. Install with: {sys.executable} -m pip install -r {requirements}")


if __name__ == "__main__":
    main()
