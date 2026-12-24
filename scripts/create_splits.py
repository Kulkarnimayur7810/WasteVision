"""Stage F: Create leakage-free split manifests and evaluate human-verification sufficiency."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.common import load_classes, load_yaml, resolve_workspace_path, set_deterministic_seed, setup_logging
from src.data.dataset_splitter import create_leakage_free_splits


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Create deterministic, leakage-free WasteVision dataset split manifests.")
    p.add_argument("--dataset-config", default="configs/dataset.yaml", help="Path to dataset.yaml")
    p.add_argument("--classes-config", default="configs/classes.yaml", help="Path to classes.yaml")
    p.add_argument("--pipeline-config", default="configs/pipeline.yaml", help="Path to pipeline.yaml")
    p.add_argument("--human-review-csv", default=None, help="Optional path to human_review_queue.csv with Verified/Corrected statuses")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    ds_cfg = load_yaml(resolve_workspace_path(ROOT, args.dataset_config))
    pipe_cfg = load_yaml(resolve_workspace_path(ROOT, args.pipeline_config))
    classes = load_classes(resolve_workspace_path(ROOT, args.classes_config))
    seed = int(pipe_cfg.get("random_seed", 42))
    set_deterministic_seed(seed)

    manifests_dir = resolve_workspace_path(ROOT, ds_cfg["outputs"]["manifests_dir"])
    data_reports_dir = resolve_workspace_path(ROOT, ds_cfg["outputs"]["data_reports_dir"])
    reports_dir = resolve_workspace_path(ROOT, ds_cfg["outputs"]["reports_dir"])
    logger = setup_logging("wastevision", reports_dir / "create_splits.log")

    hr_csv = Path(args.human_review_csv) if args.human_review_csv else (manifests_dir / "human_review_queue.csv")
    summary = create_leakage_free_splits(
        annotation_validation_csv=manifests_dir / "annotation_validation.csv",
        duplicate_clusters_csv=manifests_dir / "duplicate_clusters_all.csv",
        instance_size_csv=data_reports_dir / "instance_size_analysis.csv",
        classes=classes,
        manifests_dir=manifests_dir,
        data_reports_dir=data_reports_dir,
        splitting_cfg=pipe_cfg.get("splitting", {}),
        seed=seed,
        human_review_csv=hr_csv,
    )
    logger.info("Split status: sufficient_for_eval=%s | warning=%s", summary["is_sufficient_for_eval"], summary["scientific_warning"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
