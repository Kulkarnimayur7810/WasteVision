# WasteVision — Phase 1 & Project Roadmap

This roadmap outlines the structured engineering phases for **WasteVision** from workspace preparation through verified model evaluation and application integration.

> **Current Gate:** We are in **Phase 1**. Do **not** start training or bulk data copying until Phase 2 data auditing and human-verified `val`/`test` splits are complete.

---

## Phase 1: Development Workspace Preparation (Current)
**Goal:** Establish a clean, reproducible workspace and complete read-only audits of existing assets.
- [x] Create `WasteVision/` directory structure (`src/`, `configs/`, `scripts/`, `api/`, `tests/`, `reports/`, `docs/`).
- [x] Initialize Git repository at workspace root (`C:/Users/mayur/OneDrive/Desktop/WasteVision`) with strict `.gitignore`.
- [x] Audit `WasteVision_Final_Dataset`, `Glass/`, and `wastevision-ai-web-final/` in read-only mode.
- [x] Document status, code inventory, dataset risks, reuse plan, and Phase 1 roadmap in `docs/`.
- **Exit Criteria:** User reviews `docs/` and approves environment setup & Phase 2 data audit script authoring.

---

## Phase 2: Read-Only Dataset Audit, Deduplication & Leakage-Free Split Design
**Goal:** Produce an exact, honest manifest of all 18,064 images and eliminate data leakage before any training.
1. **Python Environment Setup:** Create an isolated `.venv` in `WasteVision` (or confirm reuse of CUDA PyTorch + Ultralytics) and pin dependencies in `configs/` / `requirements.txt`.
2. **Dataset Manifest & Integrity Audit (`src/data/`):**
   - Scan `WasteVision_Final_Dataset` in read-only mode.
   - Record per-image metadata: MD5/SHA-256, 64-bit dHash, resolution, aspect ratio, blur score, brightness, polygon counts, and polygon bounding-box pixel sizes (flagging small objects `< 32×32 px` and tiny `< 16×16 px`).
   - Tag Pass-1 vs. Pass-2 provenance by cross-referencing `WasteVision_Output/` and `WasteVision_Recovery/` logs.
3. **Duplicate & Conflict Resolution:**
   - Cluster exact MD5 duplicates (`141` groups / `149` extras) and near-duplicate dHash clusters across all 12 classes.
   - Resolve the cross-class duplicate(s) and remove duplicate references from the split manifest (without deleting original files in `Downloads`).
4. **Stratified Group Split & Golden Holdout Creation:**
   - Split by duplicate cluster into `train` / `val` / `test` (stratified across all 12 classes).
   - Export visual preview sheets for the `val` and `test` candidates and perform **human verification & correction** (fixing mislabelled classes, adding missed objects in cluttered scenes, and labelling `Trash` / `Battery` / `Medical` samples—including selected `Unlabelled` cluttered images).
   - Lock `val` and `test` manifests permanently.
- **Exit Criteria:** Leakage-free manifest (`0` duplicate clusters crossing splits) and a human-verified Golden `val` + `test` set.

---

## Phase 3: Baseline Model Training & Small-Object Evaluation (RTX 3050 4 GB)
**Goal:** Establish an honest, reproducible baseline and measure small-object and cluttered-scene performance.
1. **Pipeline Smoke Test:** Run synthetic unit tests (`tests/`) and a 2–5 epoch tiny-subset dry run to verify VRAM (`< 4 GB`), AMP, logging, and checkpointing.
2. **Baseline Experiment (`yolo11n-seg` at `imgsz=640`, `batch=4`, `amp=True`):**
   - Train on clean/Pass-1 training split; evaluate on the **human-verified Golden `val` set**.
   - Log overall `mAP50`, `mAP50-95`, per-class AP (especially `Trash`, `Battery`, `Medical`), confusion matrix, and size-bucketed recall (small vs. medium vs. large).
3. **Controlled Ablations (Evaluate on Golden `val` Only):**
   - Pass-1-only vs. Pass-1 + Pass-2 pseudo-labels.
   - Class weighting / oversampling for `Trash` and `Battery`.
   - `yolo11s-seg` (VRAM permitting) and small-object strategies (higher `imgsz` or tiled/SAHI inference).
4. **Final Holdout Check:** Run the single best model **once** on the locked Golden `test` set and record final metrics in `reports/`.
- **Exit Criteria:** Verified benchmark report with honest per-class, cluttered-scene, and small-object metrics.

---

## Phase 4: Calibration, Inference & Application Integration
**Goal:** Bridge validated model weights to real-world segregation / web application testing.
1. **Physical Size Calibration (Optional/Required for 1–2 cm Claims):** Measure camera FOV, working distance, and mm/pixel GSD on a physical reference target before reporting centimeter-level detection limits.
2. **Inference & Latency Benchmarking (`src/inference/`):** Export and benchmark `best.pt` / ONNX latency on RTX 3050 and edge/CPU targets.
3. **Web App Integration (`api/` / `wastevision-ai-web-final`):** Either export weights in a format compatible with the existing web worker or update the worker handler cleanly for segmentation outputs.
