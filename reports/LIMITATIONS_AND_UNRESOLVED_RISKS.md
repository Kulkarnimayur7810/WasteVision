# WasteVision — Limitations and Unresolved Risks Report (Post-Phase 2 Audit)

**Audit Date:** 2026-12-07  
**Dataset Audited:** `WasteVision_Final_Dataset` (`18,064` source images, `13,456` annotated, `4,608` unlabelled)

---

## 1. Zero Human-Verified Ground Truth (`0 / 18,064`)
- **Finding:** `human_verified_count = 0`. All `13,456` labelled images are AI-generated pseudo-labels (`7,508` from Pass 1 at `conf=0.12`, `5,948` from Pass 2 recovery at `conf=0.035` + CLAHE as matched from Pass-1/Pass-2 logs).
- **Impact:** Validation and test benchmarking (`is_sufficient_for_eval = False`) **cannot** be run honestly yet. The YOLO26 `verified_eval` export was intentionally blocked so unverified pseudo-labels are not treated as ground truth.

## 2. Duplicate, Near-Duplicate & Cross-Class Contamination
- **Exact Duplicates:** `141` exact SHA-256 groups (`149` extra copies), including **1 cross-class exact duplicate** (`Cardboard/labelled/cardboard 291.jpg` == `Paper/labelled/paper_paper 39.jpg`).
- **Near-Duplicates:** `473` unified multi-image clusters (`1,427` images total) at `dhash64` Hamming distance `<= 4`, including **`62` cross-class clusters**.
- **Mitigation:** `dataset_splitter.py` groups all clusters so duplicates never leak across splits (`cross_split_duplicate_cluster_leaks = 0`) and excludes cross-class clusters until human review resolves their true labels.

## 3. Severe Class Imbalance & Scarcity of `Trash`
- **Finding:** Labelled image imbalance is **`18.48x`** (`Plastic`: `1,626` vs. `Trash`: `88`), and polygon instance imbalance is **`72.55x`** (`Glass`: `6,457` vs. `Trash`: `89`).
- **Underrepresented Classes Flagged:** `Battery` (`439`), `Biological` (`678`), `Medical` (`644`), and `Trash` (`88`).
- **Trash Provenance Risk:** All `88` labelled `Trash` images came from Pass-2 (`conf=0.035`) recovery; `365` `Trash` images (`80.57%`) remain unlabelled.

## 4. Single-Class Folder Stamping & Structural Review Flags
- **Finding:** `3,162` annotated images were placed in `REVIEW` (and `1` unreadable image failed `FAIL`), driven by:
  - `possible_mixed_class_single_label_stamped`: `2,331` images (`>= 4` instances all stamped with a single folder class ID)
  - `self_intersecting_polygon`: `1,160` images (repairable via `buffer(0)` if exported, but flagged for review rather than silently altered)
  - `suspiciously_large_bbox`: `209` images (`>92%` image area)
  - `extremely_large_mask`: `30` images (`>90%` image area)

## 5. Image Integrity, Color Mode & Low-Resolution Issues
- **Unreadable / Corrupted:** `4` unreadable images (`1` in `Labelled/Electronic_Waste`, `3` in `Unlabelled`).
- **Unsupported Formats:** `16` images are `GIF` (`11`) or `MPO` (`5`), plus `2` `BMP` and `312` `WEBP`.
- **Non-RGB Color Modes:** `501` images are `RGBA` (`334`), `P` palette (`109`), `L` grayscale (`42`), `CMYK` (`12`), or `UNKNOWN` (`4`). Our exporter normalizes images to `RGB` in `data/prepared/` without touching originals.
- **Low Resolution:** `8,440` images (`46.7%`) have shortest side `< 320 px` (median size `384 x 368`), and `203` failed the blur threshold (`Laplacian var < 30`).

## 6. Small-Object Distribution & Calibration Gap
- **Observed at 640px Projection (`37,429` polygons):** `1,129` small (`< 32x32 px^2`), `11,148` medium, `25,152` large (`5,178` instances occupy `< 1%` of image area).
- **Unresolved Calibration Gap:** No camera intrinsics, working distance, or mm-per-pixel calibration data exist in the dataset. **Physical 1–2 cm detection capability cannot be claimed or proved** until calibrated physical test images are collected and measured.
