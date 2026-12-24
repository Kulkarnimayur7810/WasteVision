"""Synthetic end-to-end unit tests for WasteVision Phase 2 dataset engineering pipeline."""
from __future__ import annotations

import csv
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
from src.data.class_analyzer import analyze_classes
from src.data.common import ClassSpec, read_csv
from src.data.dataset_exporter import export_yolo_segmentation_dataset
from src.data.dataset_splitter import create_leakage_free_splits
from src.data.duplicate_detector import detect_duplicates
from src.data.image_validator import validate_images
from src.data.inventory import build_inventory
from src.data.quality_report import build_human_review_queue
from src.data.small_object_analyzer import analyze_small_objects


def _make_image(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (400, 400), mode: str = "RGB", seed_offset: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", size, (40, 40, 40))
    draw = ImageDraw.Draw(im)
    draw.rectangle([40 + seed_offset, 40, 200 + seed_offset, 200], fill=color)
    draw.ellipse([220, 220, 320, 320], fill=(220, 220, 220))
    if mode != "RGB":
        im = im.convert(mode)
    im.save(path)


def _write_poly(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class TestWasteVisionDataPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="wv_test_"))
        self.ds_root = self.tmp / "Dataset"
        self.manifests = self.tmp / "manifests"
        self.data_reports = self.tmp / "data_reports"
        self.reports = self.tmp / "reports"
        self.figures = self.reports / "figures"
        self.prepared = self.tmp / "prepared"

        self.classes = [
            ClassSpec(id=0, name="Battery", folder="Battery"),
            ClassSpec(id=1, name="Glass", folder="Glass"),
            ClassSpec(id=2, name="Trash", folder="Trash"),
        ]

        # Class 0 (Battery): 4 PASS images (1 tiny-object REVIEW, 1 exact duplicate of Glass!), 1 unlabelled
        _make_image(self.ds_root / "Battery/Labelled/Images/bat_0.jpg", (200, 50, 50), seed_offset=0)
        _write_poly(self.ds_root / "Battery/Labelled/Labels/bat_0.txt", ["0 0.2 0.2 0.5 0.2 0.5 0.5 0.2 0.5"])

        # Preview file that MUST be skipped by inventory
        _make_image(self.ds_root / "Battery/Labelled/Visual_Bounded_Images/bat_0.jpg", (200, 50, 50))

        # Tiny mask -> REVIEW
        _make_image(self.ds_root / "Battery/Labelled/Images/bat_tiny.jpg", (50, 200, 50), seed_offset=10)
        _write_poly(self.ds_root / "Battery/Labelled/Labels/bat_tiny.txt", ["0 0.1 0.1 0.11 0.1 0.11 0.11 0.1 0.11"])

        # Corrupted file -> unreadable
        corrupt = self.ds_root / "Battery/Unlabelled/Images/bat_corrupt.jpg"
        corrupt.parent.mkdir(parents=True, exist_ok=True)
        corrupt.write_bytes(b"not a valid jpeg")

        # Class 1 (Glass): 1 PASS, 1 exact cross-class duplicate of bat_0.jpg, 1 FAIL (class mismatch), 1 RGBA image
        _make_image(self.ds_root / "Glass/Labelled/Images/gl_0.png", (50, 50, 200), mode="RGBA", seed_offset=20)
        _write_poly(self.ds_root / "Glass/Labelled/Labels/gl_0.txt", ["1 0.1 0.1 0.4 0.1 0.4 0.4 0.1 0.4"])

        # Cross-class exact duplicate of bat_0.jpg
        shutil.copy2(self.ds_root / "Battery/Labelled/Images/bat_0.jpg", self.ds_root / "Glass/Labelled/Images/gl_dup.jpg")
        _write_poly(self.ds_root / "Glass/Labelled/Labels/gl_dup.txt", ["1 0.2 0.2 0.5 0.2 0.5 0.5 0.2 0.5"])

        # Class mismatch FAIL
        _make_image(self.ds_root / "Glass/Labelled/Images/gl_bad_cls.jpg", (90, 90, 90), seed_offset=30)
        _write_poly(self.ds_root / "Glass/Labelled/Labels/gl_bad_cls.txt", ["0 0.2 0.2 0.4 0.2 0.4 0.4 0.2 0.4"])

        # Orphan txt in Glass
        _write_poly(self.ds_root / "Glass/Labelled/Labels/gl_orphan.txt", ["1 0.2 0.2 0.4 0.2 0.4 0.4 0.2 0.4"])

        # Class 2 (Trash): 1 overlapping-annotations REVIEW, 1 out-of-bounds FAIL, 1 unlabelled
        _make_image(self.ds_root / "Trash/Labelled/Images/tr_overlap.jpg", (150, 150, 30), seed_offset=40)
        _write_poly(
            self.ds_root / "Trash/Labelled/Labels/tr_overlap.txt",
            [
                "2 0.2 0.2 0.6 0.2 0.6 0.6 0.2 0.6",
                "2 0.21 0.21 0.59 0.21 0.59 0.59 0.21 0.59",
            ],
        )
        _make_image(self.ds_root / "Trash/Labelled/Images/tr_oob.jpg", (10, 180, 180), seed_offset=50)
        _write_poly(self.ds_root / "Trash/Labelled/Labels/tr_oob.txt", ["2 -0.1 0.2 0.5 0.2 0.5 0.5 0.2 0.5"])
        _make_image(self.ds_root / "Trash/Unlabelled/Images/tr_unlab.jpg", (80, 80, 180), seed_offset=60)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_end_to_end_pipeline_and_gates(self) -> None:
        inv = build_inventory(
            dataset_root=self.ds_root,
            classes=self.classes,
            supported_extensions={".jpg", ".jpeg", ".png"},
            excluded_dir_names={"Visual_Bounded_Images", "Reports"},
            manifests_dir=self.manifests,
        )
        self.assertEqual(inv["total_images_discovered"], 9)
        self.assertEqual(inv["skipped_preview_files"], 1)
        self.assertEqual(inv["orphan_annotations"], 1)

        img_sum = validate_images(
            inventory_csv=self.manifests / "dataset_inventory.csv",
            manifests_dir=self.manifests,
            image_cfg={"supported_formats": ["JPEG", "PNG"], "min_width": 32, "min_height": 32, "checkpoint_interval": 2},
            resume=False,
            show_progress=False,
        )
        self.assertEqual(img_sum["readable_count"], 8)
        self.assertEqual(img_sum["unreadable_count"], 1)
        self.assertIn("RGBA", img_sum["color_mode_counts"])

        dup_sum = detect_duplicates(
            image_validation_csv=self.manifests / "image_validation.csv",
            manifests_dir=self.manifests,
            near_dup_hamming_threshold=4,
        )
        self.assertEqual(dup_sum["exact_duplicate_groups"], 1)
        self.assertEqual(dup_sum["exact_cross_class_groups"], 1)

        anno_sum = validate_annotations(
            inventory_csv=self.manifests / "dataset_inventory.csv",
            image_validation_csv=self.manifests / "image_validation.csv",
            classes=self.classes,
            manifests_dir=self.manifests,
            cfg={"min_polygon_points": 3, "min_mask_area_px": 20.0, "min_mask_area_ratio": 0.0005},
            show_progress=False,
        )
        self.assertEqual(anno_sum["human_verified_count"], 0)
        self.assertGreaterEqual(anno_sum["fail_count"], 2)    # class mismatch + oob
        self.assertGreaterEqual(anno_sum["review_count"], 2)  # tiny + overlap
        self.assertGreaterEqual(anno_sum["pass_count"], 2)    # bat_0, gl_0, gl_dup

        cls_sum = analyze_classes(
            annotation_validation_csv=self.manifests / "annotation_validation.csv",
            instance_metrics_csv=self.manifests / "instance_metrics.csv",
            classes=self.classes,
            data_reports_dir=self.data_reports,
        )
        self.assertEqual(cls_sum["num_classes"], 3)

        small_sum = analyze_small_objects(
            instance_metrics_csv=self.manifests / "instance_metrics.csv",
            classes=self.classes,
            data_reports_dir=self.data_reports,
            figures_dir=self.figures,
            cfg={"reference_imgsz": 640, "pixel_area_small_max_640": 1024, "pixel_area_medium_max_640": 9216},
            generate_plots=False,
        )
        self.assertGreaterEqual(small_sum["counts_at_640"]["small"], 1)

        rev_sum = build_human_review_queue(
            annotation_validation_csv=self.manifests / "annotation_validation.csv",
            duplicate_clusters_csv=self.manifests / "duplicate_clusters_all.csv",
            small_object_csv=self.data_reports / "instance_size_analysis.csv",
            classes=self.classes,
            manifests_dir=self.manifests,
            priority_classes=["Trash", "Battery"],
            random_samples_per_class=2,
            seed=42,
        )
        q_rows = read_csv(self.manifests / "human_review_queue.csv")
        self.assertGreater(len(q_rows), 0)
        self.assertTrue(all(r["verification_status"] == "Pending" for r in q_rows))
        self.assertEqual(rev_sum["verification_status_initial"], "Pending (0 auto-verified)")

        # Stage F: Initially 0 verified -> verified_eval MUST be blocked!
        split_sum = create_leakage_free_splits(
            annotation_validation_csv=self.manifests / "annotation_validation.csv",
            duplicate_clusters_csv=self.manifests / "duplicate_clusters_all.csv",
            instance_size_csv=self.data_reports / "instance_size_analysis.csv",
            classes=self.classes,
            manifests_dir=self.manifests,
            data_reports_dir=self.data_reports,
            splitting_cfg={"ratios": {"train": 0.7, "val": 0.15, "test": 0.15}, "min_verified_per_class_val": 1, "min_verified_per_class_test": 1, "min_verified_total_for_eval": 3},
            seed=42,
            human_review_csv=self.manifests / "human_review_queue.csv",
        )
        self.assertFalse(split_sum["is_sufficient_for_eval"])
        self.assertEqual(split_sum["human_verified_counts"]["total"], 0)
        self.assertEqual(split_sum["ai_pseudo_candidate_counts"]["cross_split_duplicate_cluster_leaks"], 0)

        gated_export = export_yolo_segmentation_dataset(
            manifests_dir=self.manifests,
            prepared_dir=self.prepared,
            classes=self.classes,
            export_cfg={"normalize_to_rgb": True},
            split_summary=split_sum,
            mode="verified_eval",
            show_progress=False,
        )
        self.assertFalse(gated_export["exported"])

        # Now simulate human verification of 12 distinct synthetic clean images (4 per class) and verify leakage-free split + export!
        v_dir = self.tmp / "VerifiedSynthetic"
        for cid, cls in enumerate(self.classes):
            for k in range(4):
                ip = v_dir / f"{cls.folder}/Labelled/Images/v_{k}.jpg"
                lp = v_dir / f"{cls.folder}/Labelled/Labels/v_{k}.txt"
                ip.parent.mkdir(parents=True, exist_ok=True)
                im = Image.new("RGB", (400, 400), ((cid * 70 + 20) % 255, (k * 60 + 30) % 255, 110))
                draw = ImageDraw.Draw(im)
                # Distinct spatial pattern per (cid, k) so dHashes are far apart
                x0 = ((k * 83 + cid * 37) % 240) + 10
                y0 = ((k * 97 + cid * 53) % 240) + 10
                if k % 2 == 0:
                    draw.rectangle([x0, y0, x0 + 130, y0 + 110], fill=(245, 245, 30))
                    draw.line([(0, y0), (399, 399 - y0)], fill=(15, 240, 240), width=12)
                else:
                    draw.ellipse([x0, y0, x0 + 130, y0 + 130], fill=(30, 240, 235))
                    draw.polygon([(10, 380), (200, 20 + k * 40), (380, 350)], fill=(230, 30, 180))
                im.save(ip)
                _write_poly(lp, [f"{cid} 0.2 0.2 0.6 0.2 0.6 0.6 0.2 0.6"])

        build_inventory(v_dir, self.classes, {".jpg"}, {"Visual_Bounded_Images"}, self.manifests)
        validate_images(self.manifests / "dataset_inventory.csv", self.manifests, {"supported_formats": ["JPEG"]}, resume=False, show_progress=False)
        detect_duplicates(self.manifests / "image_validation.csv", self.manifests, near_dup_hamming_threshold=4)
        validate_annotations(self.manifests / "dataset_inventory.csv", self.manifests / "image_validation.csv", self.classes, self.manifests, {}, show_progress=False)
        analyze_small_objects(self.manifests / "instance_metrics.csv", self.classes, self.data_reports, self.figures, {}, generate_plots=False)

        # Simulate manual human verification in review CSV
        inv_rows = read_csv(self.manifests / "dataset_inventory.csv")
        hr_csv = self.manifests / "human_verified_sim.csv"
        with open(hr_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["image_id", "verification_status"])
            w.writeheader()
            for ir in inv_rows:
                w.writerow({"image_id": ir["image_id"], "verification_status": "Verified"})

        split_ok = create_leakage_free_splits(
            annotation_validation_csv=self.manifests / "annotation_validation.csv",
            duplicate_clusters_csv=self.manifests / "duplicate_clusters_all.csv",
            instance_size_csv=self.data_reports / "instance_size_analysis.csv",
            classes=self.classes,
            manifests_dir=self.manifests,
            data_reports_dir=self.data_reports,
            splitting_cfg={"ratios": {"train": 0.7, "val": 0.15, "test": 0.15}, "min_verified_per_class_val": 1, "min_verified_per_class_test": 1, "min_verified_total_for_eval": 6},
            seed=42,
            human_review_csv=hr_csv,
        )
        self.assertTrue(split_ok["is_sufficient_for_eval"])
        self.assertEqual(split_ok["human_verified_counts"]["total"], 12)

        exp_ok = export_yolo_segmentation_dataset(
            manifests_dir=self.manifests,
            prepared_dir=self.prepared,
            classes=self.classes,
            export_cfg={"normalize_to_rgb": True},
            split_summary=split_ok,
            mode="verified_eval",
            show_progress=False,
        )
        self.assertTrue(exp_ok["exported"])
        self.assertEqual(exp_ok["total_exported_images"], 12)
        self.assertTrue(Path(exp_ok["dataset_yaml"]).is_file())
        self.assertTrue(Path(exp_ok["manifest_csv"]).is_file())

    def test_self_intersection_and_pseudo_train_only_export(self) -> None:
        # Bowtie self-intersecting polygon -> REVIEW
        _make_image(self.ds_root / "Battery/Labelled/Images/bat_bowtie.jpg", (250, 120, 40), seed_offset=70)
        _write_poly(self.ds_root / "Battery/Labelled/Labels/bat_bowtie.txt", ["0 0.2 0.2 0.6 0.6 0.6 0.2 0.2 0.6"])

        build_inventory(self.ds_root, self.classes, {".jpg", ".png"}, {"Visual_Bounded_Images"}, self.manifests)
        validate_images(self.manifests / "dataset_inventory.csv", self.manifests, {"supported_formats": ["JPEG", "PNG"]}, resume=False, show_progress=False)
        detect_duplicates(self.manifests / "image_validation.csv", self.manifests, near_dup_hamming_threshold=4)
        validate_annotations(self.manifests / "dataset_inventory.csv", self.manifests / "image_validation.csv", self.classes, self.manifests, {}, show_progress=False)
        analyze_small_objects(self.manifests / "instance_metrics.csv", self.classes, self.data_reports, self.figures, {}, generate_plots=False)

        anno_rows = {r["image_id"]: r for r in read_csv(self.manifests / "annotation_validation.csv")}
        bowtie_row = anno_rows["Battery/labelled/bat_bowtie.jpg"]
        self.assertEqual(bowtie_row["quality_status"], "REVIEW")
        self.assertIn("self_intersecting_polygon", bowtie_row["review_reasons"])

        split_sum = create_leakage_free_splits(
            annotation_validation_csv=self.manifests / "annotation_validation.csv",
            duplicate_clusters_csv=self.manifests / "duplicate_clusters_all.csv",
            instance_size_csv=self.data_reports / "instance_size_analysis.csv",
            classes=self.classes,
            manifests_dir=self.manifests,
            data_reports_dir=self.data_reports,
            splitting_cfg={"ratios": {"train": 0.7, "val": 0.15, "test": 0.15}},
            seed=42,
        )
        # Ensure pseudo_train_only exports PASS non-cross-class images to train only, leaving val/test empty
        pseudo_exp = export_yolo_segmentation_dataset(
            manifests_dir=self.manifests,
            prepared_dir=self.prepared,
            classes=self.classes,
            export_cfg={"normalize_to_rgb": True, "export_pass_only_for_pseudo_train": True},
            split_summary=split_sum,
            mode="pseudo_train_only",
            show_progress=False,
        )
        self.assertTrue(pseudo_exp["exported"])
        self.assertEqual(pseudo_exp["counts_by_split"]["val"], 0)
        self.assertEqual(pseudo_exp["counts_by_split"]["test"], 0)
        for img_p in (self.prepared / "pseudo_train_only/images/train").glob("*"):
            with Image.open(img_p) as im:
                self.assertEqual(im.mode, "RGB")


if __name__ == "__main__":
    unittest.main()
