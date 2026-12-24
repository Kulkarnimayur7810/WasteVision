"""Stage D1: Run read-only dataset inventory, image validation, and exact/near-duplicate detection."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.common import load_classes, load_yaml, resolve_workspace_path, set_deterministic_seed, setup_logging
from src.data.duplicate_detector import detect_duplicates
from src.data.image_validator import validate_images
from src.data.inventory import build_inventory


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run WasteVision read-only dataset inventory, image validation, and duplicate detection.")
    p.add_argument("--dataset-config", default="configs/dataset.yaml", help="Path to dataset.yaml")
    p.add_argument("--classes-config", default="configs/classes.yaml", help="Path to classes.yaml")
    p.add_argument("--pipeline-config", default="configs/pipeline.yaml", help="Path to pipeline.yaml")
    p.add_argument("--no-resume", action="store_true", help="Ignore existing image validation checkpoint cache")
    p.add_argument("--quiet", action="store_true", help="Disable tqdm progress bars")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    ds_cfg = load_yaml(resolve_workspace_path(ROOT, args.dataset_config))
    pipe_cfg = load_yaml(resolve_workspace_path(ROOT, args.pipeline_config))
    classes = load_classes(resolve_workspace_path(ROOT, args.classes_config))

    set_deterministic_seed(int(pipe_cfg.get("random_seed", 42)))
    manifests_dir = resolve_workspace_path(ROOT, ds_cfg["outputs"]["manifests_dir"])
    reports_dir = resolve_workspace_path(ROOT, ds_cfg["outputs"]["reports_dir"])
    logger = setup_logging("wastevision", reports_dir / "dataset_audit.log")

    src = ds_cfg["source"]
    logger.info("Starting read-only dataset audit against: %s", src["dataset_root"])

    inv_summary = build_inventory(
        dataset_root=src["dataset_root"],
        classes=classes,
        supported_extensions=set(src.get("supported_image_extensions", [".jpg", ".jpeg", ".png"])),
        excluded_dir_names=set(src.get("excluded_dir_names", ["Visual_Bounded_Images", "Reports"])),
        manifests_dir=manifests_dir,
        pass1_reports_root=src.get("pass1_reports_root"),
        pass2_reports_root=src.get("pass2_reports_root"),
    )

    dup_cfg = pipe_cfg.get("duplicates", {})
    img_summary = validate_images(
        inventory_csv=manifests_dir / "dataset_inventory.csv",
        manifests_dir=manifests_dir,
        image_cfg=pipe_cfg.get("image_validation", {}),
        dhash_size=int(dup_cfg.get("dhash_size", 8)),
        resume=not args.no_resume,
        show_progress=not args.quiet,
    )

    dup_summary = detect_duplicates(
        image_validation_csv=manifests_dir / "image_validation.csv",
        manifests_dir=manifests_dir,
        near_dup_hamming_threshold=int(dup_cfg.get("near_dup_hamming_threshold", 4)),
    )

    logger.info(
        "Audit finished: %d images, %d readable, %d exact dup groups, %d unified dup clusters",
        inv_summary["total_images_discovered"],
        img_summary["readable_count"],
        dup_summary["exact_duplicate_groups"],
        dup_summary["unified_multi_image_clusters"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
