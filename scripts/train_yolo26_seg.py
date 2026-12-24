"""CLI script for Phase 4 YOLO26n-seg training (supports --dry-run validation)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.common import setup_logging
from src.training.trainer import run_training


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train YOLO26n-seg on WasteVision dataset (with 4 GB VRAM defaults).")
    p.add_argument("--config", default="configs/train_yolo26n_seg.yaml", help="Path to training YAML config")
    p.add_argument("--dry-run", action="store_true", help="Validate config, GPU, AMP, YOLO26 compatibility, and dataset without starting training")
    p.add_argument("--epochs", type=int, default=None, help="Override epochs from config")
    p.add_argument("--batch", type=int, default=None, help="Override batch size from config")
    p.add_argument("--imgsz", type=int, default=None, help="Override image size from config")
    p.add_argument("--weights", default=None, help="Override model weights/yaml path")
    p.add_argument("--device", default=None, help="Override device (e.g. cuda:0, cpu)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    setup_logging("wastevision", ROOT / "reports" / "training.log")
    res = run_training(
        workspace_root=ROOT,
        train_cfg_path=args.config,
        dry_run=args.dry_run,
        epochs_override=args.epochs,
        batch_override=args.batch,
        imgsz_override=args.imgsz,
        weights_override=args.weights,
        device_override=args.device,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
