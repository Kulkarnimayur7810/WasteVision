"""CLI script for Part D: Prepare human-verified golden YOLO26 dataset when policy gates pass."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.common import load_classes, load_yaml, resolve_workspace_path, set_deterministic_seed, setup_logging
from src.data.golden_dataset import prepare_golden_dataset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare human-verified golden YOLO26 segmentation dataset.")
    p.add_argument("--classes-config", default="configs/classes.yaml")
    p.add_argument("--pipeline-config", default="configs/pipeline.yaml")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    pipe_cfg = load_yaml(resolve_workspace_path(ROOT, args.pipeline_config))
    classes = load_classes(resolve_workspace_path(ROOT, args.classes_config))
    seed = int(pipe_cfg.get("random_seed", 42))
    set_deterministic_seed(seed)
    setup_logging("wastevision", ROOT / "reports" / "golden_dataset.log")

    sp_cfg = pipe_cfg.get("splitting", {})
    res = prepare_golden_dataset(
        workspace_root=ROOT,
        classes=classes,
        min_val_per_class=int(sp_cfg.get("min_verified_per_class_val", 10)),
        min_test_per_class=int(sp_cfg.get("min_verified_per_class_test", 10)),
        preferred_val_per_class=int(sp_cfg.get("preferred_verified_per_class_val", 25)),
        preferred_test_per_class=int(sp_cfg.get("preferred_verified_per_class_test", 25)),
        ratios=sp_cfg.get("ratios", {"train": 0.70, "val": 0.15, "test": 0.15}),
        seed=seed,
    )
    print(f"golden_ready={res['golden_ready']} | eligible_verified={res['eligible_human_verified_count']} | excluded={res['excluded_during_policy_checks']} | shortfalls={len(res['class_shortfalls'])}")
    if not res["golden_ready"]:
        print("Reason:", res.get("reason"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
