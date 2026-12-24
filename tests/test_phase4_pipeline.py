"""Unit and synthetic smoke tests for Phase 4 pseudo-pass export, YOLO26n-seg training, and evaluation."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.annotation_validator import validate_annotations
from src.data.common import ClassSpec, read_csv
from src.data.dataset_exporter import export_yolo_segmentation_dataset
from src.data.duplicate_detector import detect_duplicates
from src.data.image_validator import validate_images
from src.data.inventory import build_inventory
from src.evaluation.evaluator import PSEUDO_WARNING, evaluate_checkpoint
from src.training.trainer import check_yolo26_and_gpu, run_training


def _make_distinct_img(path: Path, cid: int, idx: int, size: tuple[int, int] = (128, 128), fmt: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", size, ((cid * 70 + 25) % 255, (idx * 55 + 20) % 255, 110))
    d = ImageDraw.Draw(im)
    x0 = ((idx * 23 + cid * 19) % 60) + 8
    y0 = ((idx * 29 + cid * 17) % 60) + 8
    if idx % 2 == 0:
        d.rectangle([x0, y0, x0 + 40, y0 + 36], fill=(240, 240, 20))
    else:
        d.ellipse([x0, y0, x0 + 42, y0 + 42], fill=(20, 240, 220))
    if fmt:
        im.save(path, format=fmt)
    else:
        im.save(path)


class TestPhase4Pipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="wv_p4_"))
        self.ds_root = self.tmp / "SourceDataset"
        self.ws = self.tmp / "Workspace"
        for sub in ("configs", "data/manifests", "data/prepared", "runs", "reports/experiments"):
            (self.ws / sub).mkdir(parents=True, exist_ok=True)

        self.classes = [
            ClassSpec(id=0, name="Battery", folder="Battery"),
            ClassSpec(id=1, name="Glass", folder="Glass"),
        ]

        # 5 clean PASS images per class (10 total)
        for c in self.classes:
            for k in range(5):
                ip = self.ds_root / f"{c.folder}/Labelled/Images/{c.name.lower()}_{k}.jpg"
                lp = self.ds_root / f"{c.folder}/Labelled/Labels/{c.name.lower()}_{k}.txt"
                _make_distinct_img(ip, c.id, k)
                lp.parent.mkdir(parents=True, exist_ok=True)
                lp.write_text(f"{c.id} 0.2 0.2 0.6 0.2 0.6 0.6 0.2 0.6\n", encoding="utf-8")

        # Add 1 unsupported GIF in PASS (must be excluded!)
        gif_p = self.ds_root / "Battery/Labelled/Images/bat_gif.jpg"
        _make_distinct_img(gif_p, 0, 99, fmt="GIF")
        (self.ds_root / "Battery/Labelled/Labels/bat_gif.txt").write_text("0 0.2 0.2 0.6 0.2 0.6 0.6 0.2 0.6\n", encoding="utf-8")

        # Add 1 REVIEW tiny mask (must be excluded!)
        _make_distinct_img(self.ds_root / "Battery/Labelled/Images/bat_tiny.jpg", 0, 88)
        (self.ds_root / "Battery/Labelled/Labels/bat_tiny.txt").write_text("0 0.1 0.1 0.11 0.1 0.11 0.11 0.1 0.11\n", encoding="utf-8")

        # Add 1 cross-class duplicate (must be excluded!)
        dup_src = self.ds_root / "Battery/Labelled/Images/battery_0.jpg"
        shutil.copy2(dup_src, self.ds_root / "Glass/Labelled/Images/gl_cross_dup.jpg")
        (self.ds_root / "Glass/Labelled/Labels/gl_cross_dup.txt").write_text("1 0.2 0.2 0.6 0.2 0.6 0.6 0.2 0.6\n", encoding="utf-8")

        build_inventory(self.ds_root, self.classes, {".jpg"}, {"Visual_Bounded_Images"}, self.ws / "data/manifests")
        validate_images(self.ws / "data/manifests/dataset_inventory.csv", self.ws / "data/manifests", {"supported_formats": ["JPEG", "PNG"]}, resume=False, show_progress=False)
        detect_duplicates(self.ws / "data/manifests/image_validation.csv", self.ws / "data/manifests", near_dup_hamming_threshold=4)
        validate_annotations(self.ws / "data/manifests/dataset_inventory.csv", self.ws / "data/manifests/image_validation.csv", self.classes, self.ws / "data/manifests", {}, show_progress=False)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_yolo26_compatibility_and_pseudo_pass_export_train_eval(self) -> None:
        compat = check_yolo26_and_gpu(device_req="auto", offline_arch_yaml="yolo26n-seg.yaml")
        self.assertEqual(compat["yolo26_task"], "segment")
        self.assertGreater(compat["yolo26_params"], 1_000_000)

        exp = export_yolo_segmentation_dataset(
            manifests_dir=self.ws / "data/manifests",
            prepared_dir=self.ws / "data/prepared",
            classes=self.classes,
            export_cfg={"normalize_to_rgb": True, "split_ratios": {"train": 0.7, "val": 0.15, "test": 0.15}, "random_seed": 42},
            split_summary={},
            mode="pseudo_pass_split",
            show_progress=False,
        )
        self.assertTrue(exp["exported"])
        # 10 clean minus 1 battery_0 that formed a cross-class cluster with gl_cross_dup = 9 clean PASS images!
        self.assertEqual(exp["total_exported_images"], 9)
        self.assertEqual(exp["excluded_counts"]["unsupported_format"], 1)
        self.assertEqual(exp["excluded_counts"]["review"], 1)
        self.assertEqual(exp["excluded_counts"]["cross_class_cluster"], 2)
        self.assertEqual(exp["cross_split_duplicate_cluster_leaks"], 0)
        self.assertFalse(exp["is_human_verified"])

        # Write synthetic train config pointing to offline yolo26n-seg.yaml (no network download)
        cfg_path = self.ws / "configs/train_test.yaml"
        cfg_path.write_text(
            "\n".join(
                [
                    'experiment_name: "smoke_yolo26n_seg"',
                    "model:",
                    '  weights: "yolo26n-seg.yaml"',
                    '  offline_arch_yaml: "yolo26n-seg.yaml"',
                    "  pretrained: false",
                    "data:",
                    f'  dataset_yaml: "{Path(exp["dataset_yaml"]).as_posix()}"',
                    "training:",
                    "  epochs: 1",
                    "  patience: 1",
                    "  imgsz: 64",
                    "  batch: 1",
                    "  workers: 0",
                    '  device: "auto"',
                    "  amp: false",
                    "  cache: false",
                    "  seed: 42",
                    "  plots: false",
                    "outputs:",
                    f'  runs_dir: "{(self.ws / "runs").as_posix()}"',
                ]
            ),
            encoding="utf-8",
        )

        # Dry-run check
        dry = run_training(self.ws, cfg_path, dry_run=True)
        self.assertTrue(dry["dry_run"])

        # Real 1-epoch tiny synthetic training check (offline YAML architecture)
        trained = run_training(self.ws, cfg_path, dry_run=False)
        self.assertEqual(trained["epochs_completed"], 1)
        best_pt = Path(trained["artifacts"]["best_pt"])
        self.assertTrue(best_pt.is_file())

        # Evaluate checkpoint on val split
        ev = evaluate_checkpoint(
            workspace_root=self.ws,
            checkpoint_path=best_pt,
            dataset_yaml=exp["dataset_yaml"],
            split="val",
            imgsz=64,
            batch=1,
            device_req="auto",
            is_human_verified=False,
        )
        self.assertFalse(ev["is_human_verified_ground_truth"])
        self.assertEqual(ev["provenance_warning"], PSEUDO_WARNING)
        out_dir = Path(ev["output_dir"])
        self.assertTrue((out_dir / "evaluation_summary.json").is_file())
        self.assertTrue((out_dir / "evaluation_report.md").is_file())
        self.assertTrue((out_dir / "size_bucket_metrics.csv").is_file())
        self.assertIn("NOT human-verified ground truth", (out_dir / "evaluation_report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
