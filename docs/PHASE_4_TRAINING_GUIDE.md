# WasteVision — Phase 4 Training & Evaluation Guide (YOLO26n-seg)

**Target Model:** `yolo26n-seg` (Ultralytics `8.4.218`, ~3.13M parameters)  
**Target GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (`4095.5 MiB` / 4 GB VRAM, CUDA compute capability `8.6`)

> **Important Scientific Disclosure:** By user decision, full human verification was skipped for this baseline. All data in `data/prepared/pseudo_pass_yolo26_seg/` consists of **AI-generated structural `PASS` pseudo-labels**, NOT human-verified ground truth. Evaluation metrics measure consistency with those pseudo-labels and **must not** be presented as independently verified accuracy.

---

## 1. Prepared Dataset (`pseudo_pass_split`)

- **Included:** Only images passing ALL checks: `quality_status == "PASS"`, `readable == True`, `format_supported == True`, and non-cross-class duplicate cluster.
- **Excluded:** `REVIEW` (`3,162`), `FAIL` (`1`), `UNLABELLED` (`4,608`), unsupported `GIF`/`MPO` (`10` in `PASS`), and cross-class duplicate clusters (`407` in `PASS`).
- **Splitting:** Deterministic (`seed=42`) 70% / 15% / 15% split grouped strictly by `duplicate_cluster_id` (`0` cross-split duplicate cluster leaks).
- **Output Path:** `data/prepared/pseudo_pass_yolo26_seg/` (kept separate from `data/review/`, `data/review/batches/`, and `golden_yolo26_seg/`).

---

## 2. Conservative 4 GB VRAM Configuration (`configs/train_yolo26n_seg.yaml`)

- `weights: "yolo26n-seg.pt"`
- `imgsz: 640`
- `batch: 1` (conservative default to prevent CUDA OOM on 4 GB VRAM; can be tested at `2` or `4` later)
- `workers: 0` (Windows DataLoader stability)
- `amp: true` (FP16 mixed precision enabled on Ampere RTX 3050)
- `cache: false` (prevents RAM/VRAM spikes across ~6.9k training images)
- `device: "cuda:0"`
- `epochs: 50`, `patience: 15`, `seed: 42`

---

## 3. Exact PowerShell Commands (Run When Ready)

```powershell
cd C:\Users\mayur\OneDrive\Desktop\WasteVision
$PY = "C:\Users\mayur\Downloads\Waste Data set-20261121T125942Z-1-001\Waste Data set\Glass\.venv\Scripts\python.exe"

# 1. Dry-run verification (checks GPU, AMP, YOLO26n-seg compatibility, and dataset counts without training)
& $PY scripts\train_yolo26_seg.py --dry-run

# 2. Start baseline training (downloads yolo26n-seg.pt on first run if not cached)
& $PY scripts\train_yolo26_seg.py --config configs\train_yolo26n_seg.yaml

# 3. Evaluate best checkpoint on validation and test pseudo-label splits
& $PY scripts\evaluate_yolo26_seg.py --weights runs\pseudo_pass_yolo26n_seg\<RUN_FOLDER>\weights\best.pt --split val --results-csv runs\pseudo_pass_yolo26n_seg\<RUN_FOLDER>\results.csv
& $PY scripts\evaluate_yolo26_seg.py --weights runs\pseudo_pass_yolo26n_seg\<RUN_FOLDER>\weights\best.pt --split test --results-csv runs\pseudo_pass_yolo26n_seg\<RUN_FOLDER>\results.csv
```

---

## 4. Known Limitations from Skipping Human Verification

1. **No Ground-Truth Validation:** `val` and `test` metrics measure agreement with YOLOv8m-worldv2 + YOLO11m-seg + SAM2.1-t pseudo-labels, not true human ground truth.
2. **Single-Class Folder Stamping:** Every `PASS` image contains polygons carrying only its source folder's class ID; other waste objects in cluttered scenes may be missing or mislabelled.
3. **Class Imbalance (`Trash` Scarcity):** Only `85` clean `PASS` `Trash` images exist (`~59` train / `~13` val / `~13` test) vs. `1,353` `Clothes` and `1,221` `Paper`.
4. **Hardest Samples Excluded:** `4,608` unlabelled and `3,162` `REVIEW` images (many of which are cluttered, overlapping, or small-object scenes) are excluded from `PASS`-only training.
5. **No Physical 1–2 cm Calibration:** Size-bucketed evaluation (`small < 32x32 px^2 @ 640px`) measures pixel area only, not real-world centimeters.
