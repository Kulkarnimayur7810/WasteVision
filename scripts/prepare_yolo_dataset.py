"""Stage G: Export YOLO26 instance-segmentation dataset only when inclusion gates pass."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.common import load_classes, load_yaml, resolve_workspace_path, setup_logging
from src.data.dataset_exporter import export_yolo_segmentation_dataset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export YOLO26 segmentation dataset after checking verification gates.")
    p.add_argument("--dataset-config", default="configs/dataset.yaml", help="Path to dataset.yaml")
    p.add_argument("--classes-config", default="configs/classes.yaml", help="Path to classes.yaml")
    p.add_argument("--pipeline-config", default="configs/pipeline.yaml", help="Path to pipeline.yaml")
    p.add_argument(
        "--mode",
        choices=["verified_eval", "pseudo_train_only", "pseudo_pass_split"],
        default="verified_eval",
        help="Export mode: 'verified_eval' (human-verified only), 'pseudo_train_only' (train/ only), or 'pseudo_pass_split' (PASS-only clean 70/15/15 pseudo-label split).",
    )
    p.add_argument("--quiet", action="store_true", help="Disable tqdm progress bars")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    ds_cfg = load_yaml(resolve_workspace_path(ROOT, args.dataset_config))
    pipe_cfg = load_yaml(resolve_workspace_path(ROOT, args.pipeline_config))
    classes = load_classes(resolve_workspace_path(ROOT, args.classes_config))

    manifests_dir = resolve_workspace_path(ROOT, ds_cfg["outputs"]["manifests_dir"])
    data_reports_dir = resolve_workspace_path(ROOT, ds_cfg["outputs"]["data_reports_dir"])
    prepared_dir = resolve_workspace_path(ROOT, ds_cfg["outputs"]["prepared_dir"])
    reports_dir = resolve_workspace_path(ROOT, ds_cfg["outputs"]["reports_dir"])
    logger = setup_logging("wastevision", reports_dir / "prepare_yolo_dataset.log")

    split_summary_path = data_reports_dir / "split_summary.json"
    split_summary = json.loads(split_summary_path.read_text(encoding="utf-8")) if split_summary_path.is_file() else {}
    if args.mode == "verified_eval" and not split_summary_path.is_file():
        raise FileNotFoundError(f"Missing {split_summary_path}. Run scripts/create_splits.py first.")

    export_cfg = dict(pipe_cfg.get("export", {}))
    export_cfg.setdefault("split_ratios", pipe_cfg.get("splitting", {}).get("ratios", {"train": 0.70, "val": 0.15, "test": 0.15}))
    export_cfg.setdefault("random_seed", int(pipe_cfg.get("random_seed", 42)))

    report = export_yolo_segmentation_dataset(
        manifests_dir=manifests_dir,
        prepared_dir=prepared_dir,
        classes=classes,
        export_cfg=export_cfg,
        split_summary=split_summary,
        mode=args.mode,
        show_progress=not args.quiet,
    )
    if not report["exported"]:
        logger.warning("Export gated (not created): %s", report["reason"])
    else:
        logger.info("Export succeeded: %s", report["counts_by_split"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
