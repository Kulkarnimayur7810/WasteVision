"""CLI script for Part E: Evaluate training-readiness gate and generate MODEL_READINESS_REPORT.md."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.common import load_classes, resolve_workspace_path
from src.data.readiness_gate import evaluate_training_readiness


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate WasteVision YOLO26n-seg training readiness.")
    p.add_argument("--classes-config", default="configs/classes.yaml")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    classes = load_classes(resolve_workspace_path(ROOT, args.classes_config))
    res = evaluate_training_readiness(ROOT, classes)
    print("Overall:", res["overall_training_recommendation"])
    for c in res["checks"]:
        print(f" - {c['requirement']}: {c['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
