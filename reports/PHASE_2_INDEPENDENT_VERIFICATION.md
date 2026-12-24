# WasteVision — Phase 2 Independent Verification Report

**Verified Workspace Root:** `C:\Users\mayur\OneDrive\Desktop\WasteVision`  
*(Note: `C:\Projects\WasteVision` does not exist on disk. All Phase 2 code, configs, manifests, and reports reside in `C:\Users\mayur\OneDrive\Desktop\WasteVision`, with Git root `C:/Users/mayur/OneDrive/Desktop/WasteVision`.)*

**Source Dataset Checked (Read-Only):** `C:\Users\mayur\Downloads\Waste Data set-20261121T125942Z-1-001\Waste Data set\WasteVision_Final_Dataset`

---

## Executive Summary

All Phase 2 counts were independently recalculated directly from the raw image/label files on disk, `data/manifests/*.csv`, and line-by-line inspection of `src/data/*.py`. Every core numerical claim from the Phase 2 audit is **verified**, with the earlier `41,429` vs. `37,429` polygon discrepancy and two subtle pipeline edge cases documented below.

---

## 1. Resolution of the 41,429 vs. 37,429 Polygon Discrepancy

- **Independent Raw Disk Count:** Reading every `.txt` file across all 12 class folders in `WasteVision_Final_Dataset` yields **`37,429` non-empty polygon lines** (`562 + 3,057 + 2,240 + 1,540 + 3,017 + 6,457 + 2,131 + 6,188 + 4,523 + 5,401 + 2,224 + 89 = 37,429`).
- **Cross-Check Against Provenance Logs:** Pass 1 (`WasteVision_Output/master_summary.json`: `18,842` masks) + Pass 2 (`WasteVision_Recovery/Reports/recovery_summary.json`: `18,587` masks) = **`37,429`** masks.
- **Cross-Check Against Phase 2 Output:** `sum(instance_count)` in `data/manifests/annotation_validation.csv` = **`37,429`**.
- **Root Cause of `41,429`:** Phase 1 planning notes (`docs/PROJECT_STATUS.md` and `docs/DATASET_RISKS.md`) contained a manual arithmetic addition error (`+4,000`) when summing the 12 per-class counts. **`37,429` is the exact, true polygon count.**

---

## 2. Overlap Between the 16 Unsupported Format Images and 4 Unreadable Images

Recalculated directly from `data/manifests/image_validation.csv` (`18,064` rows):

- **Unreadable Images (`readable == False`):** **`4`**
  1. `Cardboard/unlabelled/cardboard 2226.jpg` (cannot identify image file)
  2. `Cardboard/unlabelled/cardboard 596.jpg` (cannot identify image file)
  3. `Electronic_Waste/labelled/electronic_chips_electronic_chip 485.jpg` (invalid TIFF header)
  4. `Medical/unlabelled/gloves_gloves 332.jpg` (cannot identify image file)
- **Readable Unsupported Formats (`readable == True` and `format_supported == False`):** **`16`** (`11` `GIF` + `5` `MPO`).
- **Overlap:** **`0`** between `readable=False` (`4`) and `readable=True & format_supported=False` (`16`). Note that `format_supported == False` across *all* rows equals `20` (`16` readable `GIF`/`MPO` + `4` unreadable with `format=""`), while `image_validation_summary.json` reports `"unsupported_format_count": 16` specifically for readable-but-unsupported formats so unreadable files are not double-counted.

---

## 3. Source Images & Category Counts (18,064 Verified)

Recalculated directly from `WasteVision_Final_Dataset` on disk (excluding `Visual_Bounded_Images/` which contains `13,456` visual preview renders):

| ID | Category | Raw Total | Labelled Images | Label `.txt` Files | Unlabelled Images | Polygon Lines |
|---:|---|---:|---:|---:|---:|---:|
| 0 | `Battery` | 756 | 439 | 439 | 317 | 562 |
| 1 | `Biological` | 699 | 678 | 678 | 21 | 3,057 |
| 2 | `Cardboard` | 1,105 | 795 | 795 | 310 | 2,240 |
| 3 | `Clothes` | 1,528 | 1,493 | 1,493 | 35 | 1,540 |
| 4 | `Electronic_Waste` | 2,405 | 1,482 | 1,482 | 923 | 3,017 |
| 5 | `Glass` | 1,748 | 1,622 | 1,622 | 126 | 6,457 |
| 6 | `Medical` | 1,565 | 644 | 644 | 921 | 2,131 |
| 7 | `Metal` | 2,068 | 1,557 | 1,557 | 511 | 6,188 |
| 8 | `Paper` | 2,155 | 1,609 | 1,609 | 546 | 4,523 |
| 9 | `Plastic` | 2,133 | 1,626 | 1,626 | 507 | 5,401 |
| 10 | `Shoes` | 1,449 | 1,423 | 1,423 | 26 | 2,224 |
| 11 | `Trash` | 453 | 88 | 88 | 365 | 89 |
| **ALL** | **TOTAL** | **18,064** | **13,456** | **13,456** | **4,608** | **37,429** |

---

## 4. Annotated (13,456) and Unlabelled (4,608) Counts

- **Annotated:** `13,456` images in `*/Labelled/Images/` with exact 1-to-1 matching to `13,456` `.txt` files in `*/Labelled/Labels/` (`0` missing, `0` orphans).
- **Unlabelled:** `4,608` images in `*/Unlabelled/Images/` (`0` `.txt` files).
- **Sum:** `13,456 + 4,608 = 18,064` — **verified**.

---

## 5. Recalculated PASS, REVIEW, and FAIL Counts

Recalculated directly from `data/manifests/annotation_validation.csv`:
- **`PASS`:** **`10,293`** (structurally valid YOLO polygon syntax/geometry; **NOT** human-verified)
- **`REVIEW`:** **`3,162`** (flagged for `possible_mixed_class_single_label_stamped`, `self_intersecting_polygon`, `suspiciously_large_bbox`, or `extremely_large_mask`)
- **`FAIL`:** **`1`** (`Electronic_Waste/labelled/electronic_chips_electronic_chip 485.jpg` — `unreadable_image`)
- **`UNLABELLED`:** **`4,608`**
- **Total:** `10,293 + 3,162 + 1 + 4,608 = 18,064` — **verified**.

*(Edge-case note: `annotation_validator.py` checked `readable`, not `format_supported`, so the `16` readable `GIF`/`MPO` files were not marked `FAIL` at annotation validation time; `dataset_exporter.py` converts non-RGB/non-JPEG/PNG images to RGB `.jpg` on export.)*

---

## 6. Duplicate Clusters (473) and Cross-Class Clusters (62)

Recalculated directly from `data/manifests/duplicate_clusters_all.csv` (`18,064` rows):
- **Total clusters (`duplicate_cluster_id`):** `17,110`
- **Multi-image clusters (`len > 1`):** **`473`** clusters encompassing **`1,427`** images (`16,637` singletons; `16,637 + 1,427 = 18,064`).
- **Cross-class clusters (`> 1` class in cluster):** **`62`** clusters (including `1` exact SHA-256 cross-class duplicate: `Cardboard/labelled/cardboard 291.jpg` == `Paper/labelled/paper_paper 39.jpg`).

---

## 7. Verification That Duplicate Clusters Cannot Cross Splits

- **Code Check (`src/data/dataset_splitter.py`):** `_split_clusters_stratified()` groups records by `duplicate_cluster_id` into `by_cluster`, assigns a single split (`train`, `val`, or `test`) per cluster ID, and maps every cluster member to that same `cluster_split[cid]`.
- **Empirical Check (`data/manifests/ai_pseudo_labelled_candidates.csv`):** Recalculating `set(assigned_split)` per `duplicate_cluster_id` across all `13,004` rows confirms **`0` duplicate clusters appear in more than 1 split**.

---

## 8. Splitter & Exporter Inspection: Can `REVIEW` or `FAIL` Enter Trusted Evaluation Data?

Inspected `src/data/dataset_splitter.py` and `src/data/dataset_exporter.py`:
- **`FAIL` annotations:** Caught first by `elif v_status == "Rejected" or q_status == "FAIL":` in `dataset_splitter.py`, routing them exclusively to `review_or_rejected_images.csv`. They **cannot** enter `human_verified_{train,val,test}.csv` or `verified_eval`.
- **Unverified `REVIEW` annotations (`verification_status == "Pending"`):** Cannot enter `human_verified_*` because only `v_status in ("Verified", "Corrected")` enters `verified_pool`, and `verified_eval` only reads `human_verified_*.csv` after checking `is_sufficient_for_eval == True`.
- **Subtle Edge Case Identified:** If a `REVIEW` image had a `self_intersecting_polygon` and a human marked it `Verified` *without* fixing its polygon geometry, `dataset_exporter.py`'s `_validate_yolo_seg_label()` currently checks token/coord bounds and would copy the un-repaired polygon as-is. In Phase 3, the golden dataset builder and visual review system will enforce polygon geometry validity (`Polygon(pts).is_valid` or explicit repair/correction) before allowing any image into golden `val`/`test`.

---

## 9. Are Pseudo-Labelled `REVIEW` Samples Exported Into Training?

- **In `ai_pseudo_labelled_candidates.csv` (`13,004` rows):**
  - `train`: `6,877` `PASS` + **`2,222` `REVIEW`** = `9,099`
  - `val`: `1,525` `PASS` + `429` `REVIEW` = `1,954`
  - `test`: `1,484` `PASS` + `467` `REVIEW` = `1,951`
- **In `dataset_exporter.py` (`mode="pseudo_train_only"`):**
  - Controlled by `configs/pipeline.yaml`: `export_pass_only_for_pseudo_train: true` (`include_review_in_pseudo_train: false`).
  - With default config (`pass_only=True`), **`REVIEW` samples are NOT exported** — only the `6,877` `PASS` non-cross-class `train` images are eligible.
  - **Risk:** If `export_pass_only_for_pseudo_train` were changed to `false`, the `2,222` `REVIEW` training images (which include `self_intersecting_polygon`, `extremely_large_mask`, and `possible_mixed_class_single_label_stamped` items) would be exported into `train/`. Keep `export_pass_only_for_pseudo_train: true`.
