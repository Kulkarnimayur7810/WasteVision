# WasteVision — Reuse Plan

This plan defines what to reuse from the existing projects (`Glass` / `Waste Data set` scripts and `wastevision-ai-web-final`), what must be adapted, and what should **not** be brought into the new `WasteVision` workspace.

---

## 1. Key Integration Decision: Task Format Mismatch

Before copying or writing pipeline code, note a critical architectural difference discovered during the audit:

- **`WasteVision_Final_Dataset` labels:** YOLO **instance segmentation polygons** (`<class_id> x1 y1 x2 y2 ...`).
- **`wastevision-ai-web-final` (`web/` + `worker/`):** Currently supports **object detection boxes** (`<class_id> cx cy w h`) and **image classification** only (`ALLOWED_DETECT`, `ALLOWED_CLASSIFY`).

### Recommended Resolution
- Keep **`src/` in `WasteVision`** cleanly modular so polygon labels are the primary source of truth (since polygons can always be converted losslessly to tight axis-aligned bounding boxes `[min_x, min_y, max_x, max_y]`, whereas boxes cannot recover polygons):
  - **Option A (Recommended for research & cluttered/overlapping small waste):** Train **YOLO instance segmentation (`yolo11n-seg`)** on polygons—segmentation handles overlapping waste objects much better than rectangular boxes.
  - **Option B (For direct drop-in compatibility with `wastevision-ai-web-final`):** Derive bounding boxes from verified polygons and train **YOLO detection (`yolo11n` / `yolov8n`)**, or later extend `wvworker` to allow `yolo11n-seg` / `yolov8n-seg`.

---

## 2. What to Reuse & Adapt into `WasteVision`

| Existing Source | Target Location in `WasteVision` | How to Reuse / Adapt |
|---|---|---|
| `verify_final_dataset.py` | `src/data/` & `scripts/` | Reuse polygon/coordinate/matching validation logic as a read-only audit script (parameterize dataset root via `configs/` instead of hardcoding `Downloads` paths). |
| `web/lib/server/quality.ts` (dHash union-find, blur, brightness, low-res checks) | `src/data/` | Port the 64-bit dHash union-find clustering, Laplacian blur variance, brightness, and tiny-object checks into Python (OpenCV/PIL/imagehash) to audit all 18,064 images. |
| `web/lib/server/versions.ts` (`assignSplits`) | `src/data/` | Port deterministic SHA-256 group-aware splitting + locked-test-set persistence to Python so duplicate clusters never cross splits. |
| `render_all_bounded_images.py` | `scripts/` or `src/data/` | Reuse OpenCV polygon + bbox overlay rendering to produce visual review sheets for human verification of the `val` and `test` sets. |
| `worker/wvworker/handlers/train.py` | `src/training/` | Reuse `pick_device`, `_num` NaN-safe metric serialization, epoch callback logging, and `amp` / `workers` config handling; add `-seg` model support and local YAML config loading (decoupled from Postgres/S3 for standalone experiments). |
| `worker/wvworker/handlers/evaluate.py` | `src/evaluation/` | Reuse `model.val(...)` confusion matrix, per-class metrics, and fixed-threshold FP/FN error analysis; extend label parser to handle polygon labels (or polygon-to-bbox conversion) and add **object-size bucketed metrics** (small vs. medium vs. large pixel area). |
| `worker/wvworker/handlers/predict.py` | `src/inference/` | Reuse single-image and video frame-sampling inference + latency measurement (`latencyMs`); add optional mask/polygon output and tiled/SAHI inference hook for small objects later. |
| `worker/tests/test_pipeline.py` | `tests/` | Reuse the idea of synthetic-image unit/smoke tests (96×96 generated images) to verify data loaders, splitters, and metric scripts without touching the real 18k dataset. |

---

## 3. What NOT to Reuse Directly

- **`consolidate_dataset.py`'s `data.yaml` generator:** It set `train:` and `val:` to the **exact same folder**, which causes 100% data leakage. Never reuse that YAML generation logic.
- **Unmodified `master_dataset_processor.py` / `full_second_pass_recovery.py`:** Keep them in their original read-only folder as historical provenance; do not re-run `conf=0.035` blind folder-stamping in the new pipeline.
- **Hardcoded paths & web-app DB/S3 coupling in `src/`:** Standalone training/evaluation in `src/` should read local manifests and YAML configs from `configs/`, while `api/` can later bridge trained weights back to `wastevision-ai-web-final` (or expose a clean inference API) once models are validated.
- **`wastevision-ai-web-final` web UI & DB migrations:** Leave the existing web app completely untouched during Phases 1–3; only integrate or serve exported weights in a later deployment phase.

---

## 4. Recommended First Model & Training Approach (RTX 3050 Laptop GPU — 4 GB VRAM)

### Hardware Constraint Summary
Verified GPU: **NVIDIA GeForce RTX 3050 Laptop GPU (`4096 MiB` VRAM)** with PyTorch `2.6.0+cu124` and Ultralytics `8.4.218`.
With only **4 GB VRAM**, medium/large models (`yolov8m`, `yolo11m-seg`) and large batches (`batch=16` at `imgsz=640+`) risk CUDA Out-Of-Memory (OOM) errors or heavy CPU/shared-memory thrashing.

### First Baseline Recommendation
1. **Model to test first:**
   - **Primary (Segmentation, native to dataset polygons):** **`yolo11n-seg`** (pre-trained COCO weights; local `yolo11n-seg.pt` already exists in `Glass\` for reference when ready).
   - **Alternative (Detection, if prioritizing web-app box compatibility):** **`yolo11n`** (with tight bounding boxes derived from verified polygons).
   - *Why Nano (`11n-seg` / `11n`) first?* ~2.8M parameters, fast epoch times on RTX 3050 4 GB, gives a clean, reproducible baseline in minutes/hours rather than days, and verifies the entire pipeline end-to-end before spending compute on larger variants.
2. **Safe Starting Hyperparameters for 4 GB VRAM:**
   - `imgsz`: **`640`** (test `imgsz=800` or tiled inference only after `640` baseline is measured)
   - `batch`: **`4`** (or **`8`** if VRAM headroom allows during a short smoke check; use `amp=True` mixed precision)
   - `workers`: **`0` or `2`** (Windows multiprocessing DataLoader can spike RAM or hang; `wvworker` explicitly uses `workers=0`)
   - `cache`: **`False`** (do not cache 18k images in RAM/disk unintentionally)
   - `patience`: **`20–30`** with `epochs`: **`50`** (after an initial 2–5 epoch sanity run on a tiny subset)
3. **Progression Strategy After Baseline:**
   - **Step A (Sanity Check):** Overfit / run 3–5 epochs on a tiny verified subset to confirm loss drops, VRAM stays `< 3.5 GB`, and metrics compute cleanly.
   - **Step B (Clean Baseline):** Train `yolo11n-seg` on the leakage-free split (evaluating on the human-verified Golden `val` set).
   - **Step C (Small-Object & Imbalance Improvements):** Only after Step B is logged:
     - Compare Pass-1-only vs. Pass-1 + Pass-2 training sets.
     - Test class-balanced sampling / augmentation tuning (careful with `mosaic` and `copy_paste` so tiny objects aren't shrunk out of existence).
     - Test **`yolo11s-seg`** (`batch=2` or `4` with `amp=True`) or higher resolution / **SAHI sliced inference** for small, cluttered waste objects.
     - Test physical-size calibration separately using known camera distance/reference scale before making any `1–2 cm` claims.
