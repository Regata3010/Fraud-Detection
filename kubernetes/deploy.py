from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

MANIFESTS = ["configmap.yaml", "deployment.yaml", "service.yaml", "hpa.yaml"]


def apply_manifests(kube_dir: Path) -> list[str]:
    applied: list[str] = []
    for name in MANIFESTS:
        manifest = kube_dir / name
        if not manifest.exists():
            raise FileNotFoundError(f"Missing manifest: {manifest}")
        subprocess.check_call(["kubectl", "apply", "-f", str(manifest)])
        applied.append(name)
    return applied


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Deploy inference manifests to Kubernetes.")
    parser.add_argument(
        "--kube-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    applied = apply_manifests(args.kube_dir)
    print({"status": "ok", "applied": applied})


if __name__ == "__main__":
    main()
