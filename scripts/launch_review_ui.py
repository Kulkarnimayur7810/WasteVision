"""Rebuild the Phase 3 9-tier prioritized review queue and/or launch the Visual Annotation Review Studio."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.common import load_classes, load_yaml, resolve_workspace_path, set_deterministic_seed, setup_logging
from src.data.review_server import run_review_server
from src.data.review_store import ReviewStore, build_prioritized_review_queue


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="WasteVision Visual Annotation Review Studio launcher.")
    p.add_argument("--dataset-config", default="configs/dataset.yaml")
    p.add_argument("--classes-config", default="configs/classes.yaml")
    p.add_argument("--pipeline-config", default="configs/pipeline.yaml")
    p.add_argument("--rebuild-queue", action="store_true", help="Rebuild the 9-tier prioritized queue preserving existing decisions")
    p.add_argument("--build-only", action="store_true", help="Build queue (or export bundle) and exit without starting server")
    p.add_argument("--export-external-bundle", type=int, default=0, help="If >0, export top N Pending items to data/review/external_bundle")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true", help="Do not auto-open browser window")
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
    review_dir = ROOT / "data" / "review"
    logger = setup_logging("wastevision", reports_dir / "review_studio.log")

    queue_csv = manifests_dir / "human_review_queue.csv"
    if args.rebuild_queue or not queue_csv.is_file():
        hr_cfg = pipe_cfg.get("human_review", {})
        build_prioritized_review_queue(
            annotation_validation_csv=manifests_dir / "annotation_validation.csv",
            duplicate_clusters_csv=manifests_dir / "duplicate_clusters_all.csv",
            small_object_csv=data_reports_dir / "instance_size_analysis.csv",
            classes=classes,
            manifests_dir=manifests_dir,
            review_dir=review_dir,
            random_samples_per_class=int(hr_cfg.get("random_samples_per_class", 25)),
            seed=seed,
        )

    if args.export_external_bundle > 0:
        store = ReviewStore(ROOT, classes)
        res = store.export_external_tool_bundle(review_dir / "external_bundle", limit=args.export_external_bundle)
        logger.info("Exported external tool bundle: %s", res)

    if args.build_only:
        return 0

    server = run_review_server(
        workspace_root=ROOT,
        classes=classes,
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
    )
    print(f"WasteVision Review Studio running at http://{args.host}:{args.port}/ (Press Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Review Studio...")
        server.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
