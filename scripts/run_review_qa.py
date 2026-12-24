"""CLI script for Part 5: 10% double-review sampling and disagreement report."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.common import load_classes, load_yaml, resolve_workspace_path, set_deterministic_seed, setup_logging
from src.data.review_qa import run_double_review_qa


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run WasteVision 10% double-review QA and disagreement reporting.")
    p.add_argument("--classes-config", default="configs/classes.yaml")
    p.add_argument("--pipeline-config", default="configs/pipeline.yaml")
    p.add_argument("--sample-fraction", type=float, default=0.10)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    pipe_cfg = load_yaml(resolve_workspace_path(ROOT, args.pipeline_config))
    classes = load_classes(resolve_workspace_path(ROOT, args.classes_config))
    seed = int(pipe_cfg.get("random_seed", 42))
    set_deterministic_seed(seed)
    setup_logging("wastevision", ROOT / "reports" / "review_qa.log")

    res = run_double_review_qa(ROOT, classes, sample_fraction=args.sample_fraction, seed=seed)
    print(f"QA sample={res['double_review_sample_size']} | completed={res['completed_double_reviews']} | pending={res['pending_second_reviews']} | agreed={res['agreed_count']} | disagreed={res['disagreed_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
