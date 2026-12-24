# WasteVision — Golden Dataset Policy

This document defines the strict scientific rules governing how human-verified evaluation data (`golden_yolo26_seg`) is constructed and gated before any YOLO26n-seg training or benchmarking.

---

## 1. Coverage Targets

- **Preferred Target (First Research Benchmark):** At least **25 human-verified validation images** and **25 human-verified test images** per class (`>= 300` val + `>= 300` test across 12 classes).
- **Initial Minimum Engineering Gate:** At least **10 human-verified validation images** and **10 human-verified test images** per class (`>= 120` val + `>= 120` test across 12 classes).

> **Scientific Note:** `10` validation and `10` test images per class is an initial engineering minimum to unlock early pipeline validation, **not** a guarantee of statistically strong evaluation. Rare classes (`Trash`, `Battery`, `Medical`, `Biological`) and small/overlapping objects should receive extra verified examples wherever possible.

---

## 2. Mandatory Inclusion & Exclusion Rules

1. **Human Verification Only:** Only images with `verification_status` = `Verified` or `Corrected` AND `>= 1` valid non-zero-area Shapely polygon may enter the golden dataset.
2. **No Pending or Rejected Data:** `Pending` and `Rejected` images are strictly excluded.
3. **No Zero-Polygon Verified Anomalies:** Unlabelled images (`0` polygons) marked `Verified` without drawing polygons are automatically blocked (`zero_polygon_or_unlabelled_marked_verified`).
4. **Zero Duplicate Cluster Leakage:** Splitting happens strictly by `duplicate_cluster_id` (SHA-256 + 64-bit dHash Hamming `<= 4`). No duplicate cluster may appear across `train`, `val`, and `test`.
5. **Cross-Class Duplicate Adjudication:** Any image belonging to one of the `62` cross-class duplicate clusters cannot enter golden splits unless explicitly adjudicated (`Corrected` or explicit adjudication note).
6. **Corrected Label Store Traceability:** All `Corrected` annotations must load from `data/review/corrected_labels/`, never from the read-only source dataset, and every golden image must have at least one record in `data/review/audit_trail.jsonl`.
7. **Honest Shortfall Reporting:** If any class lacks sufficient verified unique images to satisfy `10` val and `10` test, `scripts/prepare_golden_dataset.py` refuses to fabricate a golden split and prints exact per-class shortfalls in `reports/GOLDEN_DATASET_STATUS.md`.
8. **Separation from Pseudo-Labels:** AI pseudo-labelled training candidates (`data/manifests/ai_pseudo_labelled_candidates.csv`) remain completely separate from `data/prepared/golden_yolo26_seg/`.
