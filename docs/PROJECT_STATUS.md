# WasteVision — Project Status (Phase 1)

**Project Title:** AI-Based Small-Object Waste Identification and Automated Segregation Using Computer Vision  
**Date Audited:** 2026-12-07  
**Current Phase:** Phase 1 — Development Workspace Preparation (Documentation & Audit Only)

---

## 1. Workspace Verification

> **Path Note:** Initial instructions referenced `C:\Projects\WasteVision`, which does not exist on disk. Per user confirmation, the active development workspace is **`C:\Users\mayur\OneDrive\Desktop\WasteVision`**.

- **Workspace Root:** `C:\Users\mayur\OneDrive\Desktop\WasteVision`
- **Git Repository Root (`git rev-parse --show-toplevel`):** `C:/Users/mayur/OneDrive/Desktop/WasteVision`
- **Current Top-Level Structure:**
  - `src/data/`, `src/training/`, `src/evaluation/`, `src/inference/` (empty scaffold)
  - `configs/`, `scripts/`, `api/`, `tests/`, `reports/`, `docs/`
  - `.gitignore` (excludes venvs, datasets, weights, runs, cache, secrets, temp files)
  - `README.md`

---

## 2. Available Hardware & Existing Python Environment (Read-Only Verified)

Inspected from the existing `Glass` project virtual environment (`C:\Users\mayur\Downloads\Waste Data set-20261121T125942Z-1-001\Waste Data set\Glass\.venv`):

| Component | Observed Value |
|---|---|
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU (`4096 MiB` / 4 GB VRAM) |
| NVIDIA Driver | `610.91` |
| Python (in `Glass\.venv`) | `3.11.15` |
| PyTorch | `2.6.0+cu124` (`torch.cuda.is_available() == True`) |
| Ultralytics | `8.4.218` |
| OpenCV (`cv2`) | `5.1.0` |

> No new packages were installed and no new virtual environment has been created in `C:\Users\mayur\OneDrive\Desktop\WasteVision` yet.

---

## 3. Read-Only Source Assets Located

1. **Consolidated Dataset (`WasteVision_Final_Dataset`):**  
   `C:\Users\mayur\Downloads\Waste Data set-20261121T125942Z-1-001\Waste Data set\WasteVision_Final_Dataset`
   - **12 classes:** `Battery` (0), `Biological` (1), `Cardboard` (2), `Clothes` (3), `Electronic_Waste` (4), `Glass` (5), `Medical` (6), `Metal` (7), `Paper` (8), `Plastic` (9), `Shoes` (10), `Trash` (11).
   - **18,064 unique-path source images:**
     - **13,456** images in `Labelled/Images/` with matching 1-to-1 `.txt` YOLO segmentation polygon files in `Labelled/Labels/` (**41,429** polygon instances total) and preview renders in `Labelled/Visual_Bounded_Images/` (13,456 preview images).
     - **4,608** images in `Unlabelled/Images/` (no `.txt` labels).
   - **Important:** `Reports/` expected by `verify_final_dataset.py` is not present inside `WasteVision_Final_Dataset/` on disk; instead, earlier pass reports live in `WasteVision_Output/` and `WasteVision_Recovery/Reports/`.
2. **Data Processing & Auto-Labelling Scripts (`Waste Data set\` and `Glass\`):**  
   `C:\Users\mayur\Downloads\Waste Data set-20261121T125942Z-1-001\Waste Data set\`
   - Contains `master_dataset_processor.py`, `full_second_pass_recovery.py`, `consolidate_dataset.py`, `verify_final_dataset.py`, `render_all_bounded_images.py`, and earlier `Glass/` prototypes (`full_dataset_processor.py`, `wastevision_processor.py`, `generate_reports.py`).
3. **Existing Web Application (`wastevision-ai-web-final`):**  
   `C:\Users\mayur\Downloads\wastevision-ai-web-final\wastevision-ai\`
   - Contains a Next.js web app (`web/`) and a Python job worker (`worker/wvworker/`).

---

## 4. Exact Dataset Breakdown (Verified on Disk)

| Class ID | Folder Name | Total Source Images | Labelled Images | Unlabelled Images | Polygon Instances | Labelled % |
|---:|---|---:|---:|---:|---:|---:|
| 0 | `Battery` | 756 | 439 | 317 | 562 | 58.07% |
| 1 | `Biological` | 699 | 678 | 21 | 3,057 | 97.00% |
| 2 | `Cardboard` | 1,105 | 795 | 310 | 2,240 | 71.95% |
| 3 | `Clothes` | 1,528 | 1,493 | 35 | 1,540 | 97.71% |
| 4 | `Electronic_Waste` | 2,405 | 1,482 | 923 | 3,017 | 61.62% |
| 5 | `Glass` | 1,748 | 1,622 | 126 | 6,457 | 92.79% |
| 6 | `Medical` | 1,565 | 644 | 921 | 2,131 | 41.15% |
| 7 | `Metal` | 2,068 | 1,557 | 511 | 6,188 | 75.29% |
| 8 | `Paper` | 2,155 | 1,609 | 546 | 4,523 | 74.66% |
| 9 | `Plastic` | 2,133 | 1,626 | 507 | 5,401 | 76.23% |
| 10 | `Shoes` | 1,449 | 1,423 | 26 | 2,224 | 98.21% |
| 11 | `Trash` | 453 | 88 | 365 | 89 | 19.43% |
| **ALL** | **TOTAL** | **18,064** | **13,456** | **4,608** | **41,429** | **74.49%** |

---

## 5. Current Readiness Verdict

- **Workspace & Git:** Ready (scaffold initialized, clean `.gitignore`, Git root verified).
- **Training Readiness:** **NOT READY.** Training must wait until:
  1. Exact and near-duplicate images are clustered and deduplicated before splitting.
  2. A human-verified golden validation and test set is created (cannot evaluate solely on AI pseudo-labels).
  3. The task format mismatch between dataset polygons (`-seg`) and the existing web worker (`detect` / `classify`) is explicitly resolved.
  4. Physical 1–2 cm small-object claims are deferred until camera calibration (pixel-to-mm scale) and size-bucketed evaluation exist.
