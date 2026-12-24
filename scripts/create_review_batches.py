"""CLI script to create or assign manageable non-overlapping human-review batches."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.common import load_classes, read_csv, resolve_workspace_path, setup_logging, write_csv
from src.data.review_batches import BATCH_FIELDS, create_review_batches
from src.data.review_store import create_review_backup


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Create or assign WasteVision human-review batches.")
    p.add_argument("--classes-config", default="configs/classes.yaml")
    p.add_argument("--target-per-class", type=int, default=50, help="Candidate unique images per class batch")
    p.add_argument("--reviewers", default="", help="Comma-separated reviewer names to assign round-robin")
    p.add_argument("--assign-batch", default="", help="Assign a specific batch CSV stem (e.g. batch_01_Trash) to --reviewer")
    p.add_argument("--reviewer", default="", help="Reviewer name when using --assign-batch")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    classes = load_classes(resolve_workspace_path(ROOT, args.classes_config))
    setup_logging("wastevision", ROOT / "reports" / "review_batches.log")
    create_review_backup(ROOT, tag="pre_batches")

    if args.assign_batch:
        if not args.reviewer.strip():
            raise SystemExit("Provide --reviewer when using --assign-batch.")
        b_csv = ROOT / "data" / "review" / "batches" / f"{args.assign_batch}.csv"
        if not b_csv.is_file():
            raise SystemExit(f"Batch file not found: {b_csv}")
        rows = read_csv(b_csv)
        for r in rows:
            r["assigned_reviewer"] = args.reviewer.strip()
        write_csv(b_csv, BATCH_FIELDS, rows)
        print(f"Assigned {len(rows)} items in {b_csv.name} to {args.reviewer.strip()}")
        return 0

    rev_list = [x.strip() for x in args.reviewers.split(",") if x.strip()] if args.reviewers else []
    summary = create_review_batches(
        workspace_root=ROOT,
        classes=classes,
        target_per_class=args.target_per_class,
        reviewer_list=rev_list,
    )
    print(f"Batches created: {summary['total_batches']} | unique images: {summary['total_unique_images_in_batches']} | overlap: {summary['overlap_between_batches']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
