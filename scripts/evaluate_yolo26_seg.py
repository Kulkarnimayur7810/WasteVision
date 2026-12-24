"""CLI script for Phase 4 YOLO26n-seg evaluation against val or test split."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.common import setup_logging
from src.evaluation.evaluator import evaluate_checkpoint


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a trained YOLO26n-seg checkpoint on val or test split.")
    p.add_argument("--weights", required=True, help="Path to trained best.pt checkpoint")
    p.add_argument("--data", default="data/prepared/pseudo_pass_yolo26_seg/dataset.yaml", help="Path to dataset.yaml")
    p.add_argument("--split", choices=["val", "test"], default="val", help="Dataset split to evaluate")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--results-csv", default=None, help="Optional Ultralytics results.csv path to plot loss curves")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    setup_logging("wastevision", ROOT / "reports" / "evaluation.log")
    res = evaluate_checkpoint(
        workspace_root=ROOT,
        checkpoint_path=args.weights,
        dataset_yaml=args.data,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device_req=args.device,
        training_results_csv=args.results_csv,
        is_human_verified=False,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
