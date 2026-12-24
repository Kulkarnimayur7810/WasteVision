# WasteVision — Existing Code Inventory (Read-Only Audit)

This document catalogs existing code, configs, reports, and utilities inspected in read-only mode across the user's computer. **No source files were copied or modified.**

---

## 1. Existing Web Application & Python Worker (`wastevision-ai-web-final`)

**Location:** `C:\Users\mayur\Downloads\wastevision-ai-web-final\wastevision-ai\`

### 1.1 Python Worker (`worker/wvworker/`)

| File | Purpose | Reusability Assessment |
|---|---|---|
| `worker/wvworker/handlers/train.py` | Runs Ultralytics YOLO training (`yolov8n/s`, `yolo11n/s`, `-cls`), logs per-epoch `train_loss`, `val` metrics, LR, handles cancellation & `best.pt`/`last.pt` saving. | **High** (training loop patterns, `pick_device`, `_num`, epoch callback). **Gap:** Only allows `detect` and `classify`, not `*-seg` segmentation models. |
| `worker/wvworker/handlers/evaluate.py` | Evaluates `best.pt` on a specified split (`val` or `test`), computes mAP50, mAP50-95, per-class precision/recall/AP, confusion matrix, and fixed-threshold (`conf=0.25`, `iou=0.5`) FP/FN error analysis. | **High** (solid, honest evaluation pattern). **Gap:** Error analysis parser expects 5-token detection boxes (`c cx cy w h`), not variable-length polygon lines. |
| `worker/wvworker/handlers/predict.py` | Runs inference on image or sampled video frames (~2 fps, <= 60s), records per-frame latency (`latencyMs`), `conf`, `iou`, and detections. | **High** (clean inference & timing wrapper). **Gap:** Returns `boxes` only; needs mask/polygon extraction if using segmentation. |
| `worker/wvworker/handlers/export.py` | Exports frozen dataset versions with SHA-256 `manifest.json` and `classes.txt`. | **Medium** (good reproducibility/manifest pattern). |
| `worker/wvworker/dataset.py` | Materializes dataset splits (`train`/`val`/`test`) and writes Ultralytics `data.yaml`. | **Medium** (layout logic reusable; currently coupled to Postgres/S3 storage and writes box labels rather than polygons). |
| `worker/wvworker/config.py` | Environment-driven worker config (`.env.worker`). | **Reference** (useful if integrating back into the web platform later). |
| `worker/tests/test_pipeline.py` | End-to-end pytest suite using synthetic images for train/evaluate/predict/export. | **High** (pattern for fast synthetic smoke tests in `tests/`). |
| `worker/requirements.txt` | Minimal worker deps (`ultralytics>=8.3`, `psycopg[binary]>=3.2`, `boto3>=1.34`, `pillow>=10`, `pytest>=8`). | **Reference**. |

### 1.2 Web Backend Logic (`web/lib/server/`)

| File | Purpose | Reusability Assessment |
|---|---|---|
| `web/lib/server/quality.ts` | Computes 64-bit dHash near-duplicate groups via union-find (`NEAR_DUP_DISTANCE = 4`), checks low resolution (`<320 px`), blur (Laplacian variance), brightness, tiny boxes (`<8 px`), duplicate boxes (`IoU > 0.9`), and thin classes. | **High (Logic)** — Port these exact quality checks into Python in `src/data/` for pre-training dataset auditing. |
| `web/lib/server/versions.ts` | `assignSplits`: deterministic SHA-256 hash splitting where near-duplicate groups stay in the same split and previously locked `test` IDs remain locked in `test`. | **High (Logic)** — Port this leakage-free, group-aware splitting pattern into Python in `src/data/`. |
| `web/lib/server/ingest.ts` | Image inspection (EXIF orientation handling, SHA-256, 64-bit dHash, brightness, Laplacian blur). | **Medium (Logic)** — Useful reference for Python image integrity checks. |
| `web/lib/server/training.ts` | Hyperparameter schema & defaults (`epochs=50`, `imgsz=640`, `batch=16`, `lr0=0.01`, `patience=50`, `device="auto"`). | **Reference** (note `batch=16` is too high for 4 GB VRAM on segmentation models; adjust in `configs/`). |
| `web/lib/server/annotations.ts` & `web/components/annotate/annotator.tsx` | Axis-aligned bounding-box (`cx, cy, w, h`) annotation UI and `clipBox` validation (`MIN_SIDE = 0.0005`). | **Important Constraint:** Web app annotator supports **bounding boxes and classification only**, NOT polygon masks. |

---

## 2. Dataset Creation & Auto-Labelling Scripts (`Waste Data set\` and `Glass\`)

**Locations:**
- `C:\Users\mayur\Downloads\Waste Data set-20261121T125942Z-1-001\Waste Data set\`
- `C:\Users\mayur\Downloads\Waste Data set-20261121T125942Z-1-001\Waste Data set\Glass\`

| File | Purpose | Reusability Assessment |
|---|---|---|
| `verify_final_dataset.py` | Audits `WasteVision_Final_Dataset` for 1-to-1 image/label matching, >= 3 polygon vertices, class ID match, `[0, 1]` bounds, and expected reports. | **High** — Adapt into `src/data/` / `scripts/` as a read-only dataset validator (update report checks so it works cleanly with current folder layout). |
| `render_all_bounded_images.py` | Multi-threaded OpenCV script drawing filled polygon masks, yellow bounding rectangles, and labels onto preview images. | **Medium** — Useful for generating visual verification sheets during human review of validation/test splits. |
| `consolidate_dataset.py` | Merged Pass 1 (`WasteVision_Output`) and Pass 2 (`WasteVision_Recovery`) into `WasteVision_Final_Dataset` and generated CSV/JSON reports + `data.yaml`. | **Reference / Caution** — Reveals how the dataset was built; note it logged MD5 duplicates without removing them and wrote a `data.yaml` with `train` == `val`. Do **not** reuse `data.yaml` generation as-is. |
| `master_dataset_processor.py` | Pass 1 pseudo-labeller (`yolov8m-worldv2.pt` + `yolo11m-seg.pt` + `sam2.1_t.pt`, `conf=0.12`, `avg_conf < 0.18` review gate). | **Archive / Provenance Only** — Explains Pass-1 labels (7,508 images). Not needed for training, though helpful for provenance tracking. |
| `full_second_pass_recovery.py` | Pass 2 recovery (`conf=0.035` on YOLO-World + CLAHE + `conf=0.05` COCO fallback + SAM 2.1 Tiny). | **Archive / Provenance Only** — Explains why Pass-2 labels (5,948 images) have higher false-positive risk. |
| `Glass/full_dataset_processor.py` & `Glass/wastevision_processor.py` | Early single-category (`Glass`) prototypes of the Pass 1 pipeline. | **Low** — Superseded by `master_dataset_processor.py`. |
| `Glass/generate_reports.py` | Small JSON-to-CSV/TXT report helper for a 10-image batch test. | **Low** — Superseded. |
| `select_and_test_phase7.py`, `generate_previews.py`, `build_preview_viewer.py`, `test_render.py` | Preview sampling and static HTML viewer generator (hardcoded paths to an earlier artifact folder). | **Low** — Visual inspection reference only. |
| `Glass/WasteVision_Output/Glass/Reports/*`, `WasteVision_Output/master_*`, `WasteVision_Recovery/Reports/*` | JSON/CSV/TXT logs from Pass 1 and Pass 2 processing. | **High (Audit Reference)** — Crucial for reconstructing Pass 1 vs. Pass 2 label provenance without guessing. |

### 2.1 Existing Pretrained Weights Observed in `Glass\` (Read-Only)
- `yolov8m-worldv2.pt`
- `yolo11m-seg.pt`
- `yolo11n-seg.pt`
- `sam2.1_t.pt`

*(Also note `C:\Users\mayur\Downloads\Waste Data set-20261121T125942Z-1-002\Waste Data set\Glass\` contains raw `glass *.jpg` images only, no scripts.)*
