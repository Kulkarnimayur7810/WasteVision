"""Stage D2-E: Run polygon annotation QC, class analysis, small-object analysis, plots, and human review queue."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.annotation_validator import validate_annotations
from src.data.class_analyzer import analyze_classes
from src.data.common import load_classes, load_yaml, resolve_workspace_path, set_deterministic_seed, setup_logging
from src.data.quality_report import generate_class_imbalance_plot, write_quality_reports
from src.data.review_store import build_prioritized_review_queue
from src.data.small_object_analyzer import analyze_small_objects


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run WasteVision annotation QC, class & small-object analysis, and review queue generation.")
    p.add_argument("--dataset-config", default="configs/dataset.yaml", help="Path to dataset.yaml")
    p.add_argument("--classes-config", default="configs/classes.yaml", help="Path to classes.yaml")
    p.add_argument("--pipeline-config", default="configs/pipeline.yaml", help="Path to pipeline.yaml")
    p.add_argument("--no-plots", action="store_true", help="Skip matplotlib figure generation")
    p.add_argument("--quiet", action="store_true", help="Disable tqdm progress bars")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    ds_cfg = load_yaml(resolve_workspace_path(ROOT, args.dataset_config))
    cls_cfg = load_yaml(resolve_workspace_path(ROOT, args.classes_config))
    pipe_cfg = load_yaml(resolve_workspace_path(ROOT, args.pipeline_config))
    classes = load_classes(resolve_workspace_path(ROOT, args.classes_config))
    seed = int(pipe_cfg.get("random_seed", 42))
    set_deterministic_seed(seed)

    manifests_dir = resolve_workspace_path(ROOT, ds_cfg["outputs"]["manifests_dir"])
    data_reports_dir = resolve_workspace_path(ROOT, ds_cfg["outputs"]["data_reports_dir"])
    reports_dir = resolve_workspace_path(ROOT, ds_cfg["outputs"]["reports_dir"])
    figures_dir = resolve_workspace_path(ROOT, ds_cfg["outputs"]["figures_dir"])
    logger = setup_logging("wastevision", reports_dir / "quality_checks.log")

    anno_summary = validate_annotations(
        inventory_csv=manifests_dir / "dataset_inventory.csv",
        image_validation_csv=manifests_dir / "image_validation.csv",
        classes=classes,
        manifests_dir=manifests_dir,
        cfg=pipe_cfg.get("annotation_validation", {}),
        show_progress=not args.quiet,
    )

    class_summary = analyze_classes(
        annotation_validation_csv=manifests_dir / "annotation_validation.csv",
        instance_metrics_csv=manifests_dir / "instance_metrics.csv",
        classes=classes,
        data_reports_dir=data_reports_dir,
    )

    small_summary = analyze_small_objects(
        instance_metrics_csv=manifests_dir / "instance_metrics.csv",
        classes=classes,
        data_reports_dir=data_reports_dir,
        figures_dir=figures_dir,
        cfg=pipe_cfg.get("small_object_analysis", {}),
        generate_plots=not args.no_plots,
    )

    if not args.no_plots:
        generate_class_imbalance_plot(class_summary, figures_dir)

    hr_cfg = pipe_cfg.get("human_review", {})
    review_summary = build_prioritized_review_queue(
        annotation_validation_csv=manifests_dir / "annotation_validation.csv",
        duplicate_clusters_csv=manifests_dir / "duplicate_clusters_all.csv",
        small_object_csv=data_reports_dir / "instance_size_analysis.csv",
        classes=classes,
        manifests_dir=manifests_dir,
        review_dir=ROOT / "data" / "review",
        random_samples_per_class=int(hr_cfg.get("random_samples_per_class", 25)),
        seed=seed,
    )
    # Normalize keys expected by write_quality_reports
    review_summary.setdefault("total_candidates_flagged", review_summary.get("total_queue_rows", 0))
    review_summary.setdefault("exported_queue_rows", review_summary.get("total_queue_rows", 0))
    review_summary.setdefault("verification_status_initial", "Pending (0 auto-verified)")

    inv_summary = json.loads((manifests_dir / "dataset_inventory_summary.json").read_text(encoding="utf-8"))
    img_summary = json.loads((manifests_dir / "image_validation_summary.json").read_text(encoding="utf-8"))
    dup_summary = json.loads((manifests_dir / "duplicate_summary.json").read_text(encoding="utf-8"))

    write_quality_reports(
        reports_dir=reports_dir,
        inventory_summary=inv_summary,
        image_summary=img_summary,
        dup_summary=dup_summary,
        anno_summary=anno_summary,
        class_summary=class_summary,
        small_obj_summary=small_summary,
        review_summary=review_summary,
    )
    logger.info("Quality checks and human review queue complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
