"""Unit tests for Phase 3 visual review system, audit trail, and golden dataset gate."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.annotation_validator import validate_annotations
from src.data.common import ClassSpec, read_csv, write_csv
from src.data.duplicate_detector import detect_duplicates
from src.data.golden_dataset import prepare_golden_dataset
from src.data.image_validator import validate_images
from src.data.inventory import build_inventory
from src.data.review_batches import create_review_batches
from src.data.review_qa import QA_FIELDS, run_double_review_qa
from src.data.review_server import run_review_server
from src.data.review_store import ReviewStore, build_prioritized_review_queue, create_review_backup
from src.data.small_object_analyzer import analyze_small_objects


def _make_distinct_img(path: Path, cid: int, idx: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (320, 320), ((cid * 70 + 25) % 255, (idx * 55 + 20) % 255, 110))
    d = ImageDraw.Draw(im)
    x0 = ((idx * 67 + cid * 41) % 180) + 10
    y0 = ((idx * 83 + cid * 29) % 180) + 10
    if idx % 2 == 0:
        d.rectangle([x0, y0, x0 + 90, y0 + 80], fill=(240, 240, 20))
        d.line([(0, y0), (319, 319 - y0)], fill=(20, 240, 240), width=10)
    else:
        d.ellipse([x0, y0, x0 + 95, y0 + 95], fill=(20, 240, 220))
        d.polygon([(10, 300), (160, 20 + idx * 15), (300, 290)], fill=(230, 30, 170))
    im.save(path)


class TestReviewAndGoldenDataset(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="wv_p3_"))
        self.ds_root = self.tmp / "SourceDataset"
        self.ws = self.tmp / "Workspace"
        for sub in ("data/manifests", "data/reports", "data/review", "data/prepared", "reports/figures"):
            (self.ws / sub).mkdir(parents=True, exist_ok=True)

        self.classes = [
            ClassSpec(id=0, name="Battery", folder="Battery"),
            ClassSpec(id=1, name="Biological", folder="Biological"),
            ClassSpec(id=2, name="Trash", folder="Trash"),
        ]

        # Build 7 images per class so 70/15/15 split yields >= 1 val and >= 1 test per class when verified
        for c in self.classes:
            for k in range(7):
                ip = self.ds_root / f"{c.folder}/Labelled/Images/{c.name.lower()}_{k}.jpg"
                lp = self.ds_root / f"{c.folder}/Labelled/Labels/{c.name.lower()}_{k}.txt"
                _make_distinct_img(ip, c.id, k)
                lp.parent.mkdir(parents=True, exist_ok=True)
                lp.write_text(f"{c.id} 0.2 0.2 0.6 0.2 0.6 0.6 0.2 0.6\n", encoding="utf-8")

        build_inventory(self.ds_root, self.classes, {".jpg"}, {"Visual_Bounded_Images"}, self.ws / "data/manifests")
        validate_images(self.ws / "data/manifests/dataset_inventory.csv", self.ws / "data/manifests", {"supported_formats": ["JPEG"]}, resume=False, show_progress=False)
        detect_duplicates(self.ws / "data/manifests/image_validation.csv", self.ws / "data/manifests", near_dup_hamming_threshold=4)
        validate_annotations(self.ws / "data/manifests/dataset_inventory.csv", self.ws / "data/manifests/image_validation.csv", self.classes, self.ws / "data/manifests", {}, show_progress=False)
        analyze_small_objects(self.ws / "data/manifests/instance_metrics.csv", self.classes, self.ws / "data/reports", self.ws / "reports/figures", {}, generate_plots=False)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_prioritized_queue_review_server_and_golden_gate(self) -> None:
        q_sum = build_prioritized_review_queue(
            annotation_validation_csv=self.ws / "data/manifests/annotation_validation.csv",
            duplicate_clusters_csv=self.ws / "data/manifests/duplicate_clusters_all.csv",
            small_object_csv=self.ws / "data/reports/instance_size_analysis.csv",
            classes=self.classes,
            manifests_dir=self.ws / "data/manifests",
            review_dir=self.ws / "data/review",
            random_samples_per_class=2,
            seed=42,
        )
        self.assertEqual(q_sum["status_counts"]["Pending"], 21)
        q_rows = read_csv(self.ws / "data/manifests/human_review_queue.csv")
        # Trash must come before Battery, which must come before Biological
        self.assertEqual(q_rows[0]["priority_tier"], "1_trash")

        # Golden gate MUST fail when 0 are verified
        g_blocked = prepare_golden_dataset(self.ws, self.classes, min_val_per_class=1, min_test_per_class=1)
        self.assertFalse(g_blocked["golden_ready"])
        self.assertFalse(g_blocked["exported"])

        # Start HTTP review server on ephemeral port 0 and test GET + POST save
        server = run_review_server(self.ws, self.classes, host="127.0.0.1", port=0, open_browser=False)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/meta") as resp:
                meta = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(len(meta["classes"]), 3)

            first_id = q_rows[0]["image_id"]
            orig_lbl_path = Path(q_rows[0]["annotation_path"])
            orig_lbl_before = orig_lbl_path.read_text(encoding="utf-8")

            # Save item #0 as Corrected with a new polygon
            save_payload = {
                "image_id": first_id,
                "verification_status": "Corrected",
                "reviewer_name": "TestReviewer",
                "correction_notes": "Tightened polygon",
                "missing_objects_flagged": True,
                "incorrect_class_flagged": False,
                "expert_review_flagged": False,
                "polygons": [{"class_id": 2, "points": [[0.15, 0.15], [0.55, 0.15], [0.55, 0.55], [0.15, 0.55]]}],
                "polygons_modified": True,
            }
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/save",
                data=json.dumps(save_payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req) as resp:
                save_res = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(save_res["ok"])

            # Original label MUST be untouched!
            self.assertEqual(orig_lbl_path.read_text(encoding="utf-8"), orig_lbl_before)
            corr_p = Path(save_res["item"]["corrected_annotation_path"])
            self.assertTrue(corr_p.is_file())
            self.assertTrue(str(corr_p).startswith(str(self.ws / "data/review/corrected_labels")))
        finally:
            server.shutdown()
            server.server_close()

        # Verify remaining 20 items via ReviewStore directly
        store = ReviewStore(self.ws, self.classes)
        # Ensure 0-polygon Verified guard rejects empty-polygon Verified attempts
        with self.assertRaises(ValueError):
            store.save_review(
                {
                    "image_id": q_rows[1]["image_id"],
                    "verification_status": "Verified",
                    "reviewer_name": "TestReviewer",
                    "polygons": [],
                    "polygons_modified": False,
                }
            )
        for r in q_rows[1:]:
            store.save_review(
                {
                    "image_id": r["image_id"],
                    "verification_status": "Verified",
                    "reviewer_name": "TestReviewer",
                    "correction_notes": "Checked OK",
                    "polygons_modified": False,
                }
            )
        audit_lines = (self.ws / "data/review/audit_trail.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(audit_lines), 21)

        # Test progress dashboard export & backup
        prog = store.export_progress_reports()
        self.assertTrue(Path(prog["json"]).is_file())
        self.assertTrue(Path(prog["csv"]).is_file())
        self.assertTrue(Path(prog["markdown"]).is_file())
        bk = create_review_backup(self.ws, tag="unit_test")
        self.assertTrue((bk / "audit_trail.jsonl").is_file())

        # Test non-overlapping batch creation
        batch_sum = create_review_batches(self.ws, self.classes, target_per_class=5, reviewer_list=["revA", "revB"])
        self.assertEqual(batch_sum["overlap_between_batches"], 0)
        self.assertGreaterEqual(batch_sum["total_unique_images_in_batches"], 12)
        for b in batch_sum["batches"]:
            if b["class_name"] != "CROSS_CLASS_DUPLICATES":
                self.assertLessEqual(b["count"], 5)

        # Test 10% double-review QA & disagreement flagging
        qa1 = run_double_review_qa(self.ws, self.classes, sample_fraction=0.10, seed=42)
        self.assertEqual(qa1["double_review_sample_size"], 3)
        self.assertEqual(qa1["pending_second_reviews"], 3)
        self.assertIsNone(qa1["observed_agreement_pct"])

        qa_rows = read_csv(self.ws / "data/review/qa_double_review_queue.csv")
        qa_rows[0]["second_reviewer"] = "revB"
        qa_rows[0]["second_status"] = "Rejected"
        write_csv(self.ws / "data/review/qa_double_review_queue.csv", QA_FIELDS, qa_rows)
        qa2 = run_double_review_qa(self.ws, self.classes, sample_fraction=0.10, seed=42)
        self.assertEqual(qa2["disagreed_count"], 1)

        # Now golden dataset gate with min 1 val & 1 test per class MUST succeed cleanly!
        g_ok = prepare_golden_dataset(self.ws, self.classes, min_val_per_class=1, min_test_per_class=1, preferred_val_per_class=2, preferred_test_per_class=2)
        self.assertTrue(g_ok["golden_ready"])
        self.assertTrue(g_ok["exported"])
        self.assertEqual(g_ok["duplicate_cluster_leaks"], 0)
        self.assertTrue(Path(g_ok["dataset_yaml"]).is_file())
        self.assertTrue(Path(g_ok["traceability_csv"]).is_file())
        self.assertTrue((self.ws / "reports/GOLDEN_DATASET_STATUS.md").is_file())


if __name__ == "__main__":
    unittest.main()
