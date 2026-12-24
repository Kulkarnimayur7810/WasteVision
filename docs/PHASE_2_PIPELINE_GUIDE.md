# WasteVision — Phase 2 Dataset Engineering Pipeline Guide

This document explains the modular architecture, data flow, quality gates, and reproducibility guarantees implemented in `src/data/`, `configs/`, `scripts/`, and `tests/`.

---

## 1. Configuration Files (`configs/`)

- **`configs/classes.yaml`**: Single canonical mapping for class IDs `0..11` (`Battery` through `Trash`) and priority classes (`Trash`, `Battery`, `Medical`).
- **`configs/dataset.yaml`**: Read-only source paths (`WasteVision_Final_Dataset`, `WasteVision_Output`, `WasteVision_Recovery`), supported file extensions, excluded preview directories (`Visual_Bounded_Images`, `Reports`), and workspace output directories.
- **`configs/pipeline.yaml`**: Deterministic seed (`42`), image validation thresholds, dHash Hamming threshold (`4`), polygon quality rules, `640px` small-object thresholds, `70/15/15` split ratios, human-verification minimums, and YOLO26 export flags.

---

## 2. Pipeline Modules (`src/data/`)

1. **`inventory.py` (`build_inventory`)**:
   - Recursively walks `WasteVision_Final_Dataset` in read-only mode.
   - Skips `Visual_Bounded_Images/` (`13,456` generated preview files) so visual overlays are never treated as training images.
   - Reconciles `Labelled/Images` against `Labelled/Labels` and flags missing labels, orphan labels, and unexpected files in `Unlabelled/Images`.
   - Attaches provenance (`pseudo_pass1_conf0.12`, `pseudo_pass2_recovery_conf0.035`, or `unlabelled`) by reading Pass-1 and Pass-2 report CSVs.
2. **`image_validator.py` (`validate_images`)**:
   - Streams SHA-256 and MD5 hashes in 64 KB chunks without holding images in memory.
   - Opens each image with Pillow, applies EXIF orientation checking, records format (`JPEG`, `PNG`, `WEBP`, `GIF`, `BMP`, `MPO`), color mode (`RGB`, `RGBA`, `P`, `L`, `CMYK`), width/height, 64-bit perceptual `dhash64`, mean brightness, and Laplacian blur variance on a `<=256px` thumbnail.
   - Uses incremental JSONL checkpointing (`image_validation_cache.jsonl`) for resume safety.
3. **`duplicate_detector.py` (`detect_duplicates`)**:
   - Groups exact byte-identical duplicates via SHA-256.
   - Groups near-duplicates via chunked vectorized uint64 XOR + popcount Hamming distance (`<= 4` on `dhash64`) combined with Union-Find across **all 12 classes simultaneously**.
   - Assigns every image a unified `duplicate_cluster_id` and flags cross-class clusters (`is_cross_class_cluster`).
4. **`annotation_validator.py` (`validate_annotations`)**:
   - Parses every `.txt` polygon file and extracts bounding-box and Shapely polygon metrics (`instance_metrics.csv`).
   - Classifies each image strictly as:
     - `FAIL`: missing/empty annotation, `<3` points, odd tokens, non-numeric/non-finite values, invalid/mismatched class ID, out-of-bounds `[0,1]` coordinates, zero-area polygon, or unreadable image.
     - `REVIEW`: self-intersecting Shapely polygon, extremely small mask (`<20 px` or `<0.05%` area), extremely large mask (`>90%`), suspiciously large bbox (`>92%`), overlapping/duplicate annotations (`IoU > 0.65` / `0.90`), or heuristic mixed-class risk (`>=4` instances all stamped with one folder class ID).
     - `PASS`: structurally valid syntax and geometry (**not** human-verified ground truth).
5. **`class_analyzer.py` (`analyze_classes`)**:
   - Computes per-class totals, PASS/REVIEW/FAIL counts, Pass-1 vs. Pass-2 provenance shares, polygon instance counts, and max-to-min imbalance ratios.
6. **`small_object_analyzer.py` (`analyze_small_objects`)**:
   - Projects polygon-derived bounding boxes onto a `640px` longest-side scale and computes both `640px` pixel-area buckets (`< 32x32 px^2`, `32x32..96x96 px^2`, `>= 96x96 px^2`) and relative image-area % buckets (`<1%`, `1-5%`, `>=5%`).
   - Generates diagnostic charts in `reports/figures/`.
   - Explicitly states that pixel sizes do **not** correspond to physical `1–2 cm` dimensions without camera calibration.
7. **`quality_report.py` (`build_human_review_queue`, `write_quality_reports`)**:
   - Builds `data/manifests/human_review_queue.csv` sorted strictly by priority tier (`Trash/Battery/Medical` -> small objects -> overlapping objects -> cross-class duplicates -> large masks -> uncertain/mixed-class -> stratified random samples).
   - Initializes all rows with `verification_status = Pending` (never auto-verified).
8. **`dataset_splitter.py` (`create_leakage_free_splits`)**:
   - Performs deterministic SHA-256 hash splitting at the **duplicate-cluster** level (never splitting a duplicate cluster across train/val/test), stratified by primary class (`70% / 15% / 15%`).
   - Separates `human_verified_{train,val,test}.csv`, `ai_pseudo_labelled_candidates.csv`, `unlabelled_images.csv`, and `review_or_rejected_images.csv`.
   - Enforces a strict evaluation sufficiency gate (`is_sufficient_for_eval`).
9. **`dataset_exporter.py` (`export_yolo_segmentation_dataset`)**:
   - Supports `verified_eval` (blocked until human-verified `val`/`test` criteria pass) and `pseudo_train_only` (`PASS` candidates exported to `train/` only, keeping `val/` and `test/` empty).
   - Normalizes non-RGB or EXIF-rotated images to RGB only in the exported `data/prepared/` output, validates every exported polygon label, and writes `dataset.yaml` and `manifest.csv`.

---

## 3. Verification Status Workflow

To transition from Phase 2 audit to a valid benchmark:
1. Open `data/manifests/human_review_queue.csv`.
2. Visually inspect each image + polygon overlay (never rely solely on folder name).
3. Update `verification_status` to `Verified` (correct as-is), `Corrected` (after fixing labels in a working copy), or `Rejected` (unusable/wrongly labelled), and fill `reviewer_name` and `correction_notes`.
4. Re-run `scripts/create_splits.py` and `scripts/prepare_yolo_dataset.py --mode verified_eval`.
