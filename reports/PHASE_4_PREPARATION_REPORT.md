# WasteVision — Phase 4 Preparation Report (YOLO26n-seg on Structural PASS Pseudo-Labels)

**Workspace Root:** `C:\Users\mayur\OneDrive\Desktop\WasteVision`  
**Target Model:** `yolo26n-seg` (`yolo26n-seg.yaml` / `yolo26n-seg.pt`)  
**Target Hardware:** `NVIDIA GeForce RTX 3050 Laptop GPU` (`4095.5 MiB` VRAM, CUDA compute capability `8.6`)

> **Important Scientific Disclosure:** By project decision, full manual annotation verification was skipped for this baseline. All `9,876` images in `data/prepared/pseudo_pass_yolo26_seg/` use **AI-generated structural `PASS` pseudo-labels**, NOT human-verified ground truth.

---

## 1. Dataset Export & Split Statistics (`pseudo_pass_split`)

- **Exported Dataset Path:** `data/prepared/pseudo_pass_yolo26_seg/`
- **Total Exported Images:** `9,876` (`13,520` polygon instances; `0` skipped; `0` duplicate-cluster leaks across splits)
- **Split Counts:** `train = 6,914` (`70%`), `val = 1,481` (`15%`), `test = 1,481` (`15%`)
- **Excluded Records (`8,188` total, summing with `9,876` to `18,064`):**
  - `REVIEW`: `3,162`
  - `FAIL`: `1`
  - `UNLABELLED`: `4,608`
  - `unsupported_format` (`GIF`/`MPO` in `PASS`): `10`
  - `cross_class_cluster` (in `PASS`): `407`

| ID | Class | Train | Val | Test | Total Clean PASS |
|---:|---|---:|---:|---:|---:|
| 0 | `Battery` | 260 | 56 | 56 | 372 |
| 1 | `Biological` | 224 | 48 | 48 | 320 |
| 2 | `Cardboard` | 400 | 86 | 86 | 572 |
| 3 | `Clothes` | 947 | 203 | 203 | 1,353 |
| 4 | `Electronic_Waste` | 809 | 174 | 174 | 1,157 |
| 5 | `Glass` | 749 | 160 | 160 | 1,069 |
| 6 | `Medical` | 352 | 75 | 75 | 502 |
| 7 | `Metal` | 684 | 146 | 146 | 976 |
| 8 | `Paper` | 855 | 183 | 183 | 1,221 |
| 9 | `Plastic` | 793 | 170 | 170 | 1,133 |
| 10 | `Shoes` | 782 | 167 | 167 | 1,116 |
| 11 | `Trash` | 59 | 13 | 13 | 85 |

---

## 2. Compatibility & GPU Readiness

- **Ultralytics:** `8.4.218` (includes `cfg/models/26/yolo26-seg.yaml`)
- **PyTorch:** `2.6.0+cu124` (`torch.cuda.is_available() == True`)
- **Offline Architecture Build:** `YOLO('yolo26n-seg.yaml')` -> `task='segment'`, `3,126,280` parameters
- **AMP Support:** Enabled (`compute_capability = 8.6`)
- **Configured Training Hyperparameters (`configs/train_yolo26n_seg.yaml`):** `imgsz=640`, `batch=1`, `workers=0`, `amp=True`, `cache=False`, `device=cuda:0`, `epochs=50`, `patience=15`, `seed=42`.

---

## 3. Limitations of Skipping Human Verification

1. Metrics on `val` and `test` measure agreement with AI pseudo-labels (`YOLOv8m-worldv2` + `YOLO11m-seg` + `SAM2.1-t`), not human ground truth.
2. `Trash` contains only `85` clean `PASS` images (`59` train / `13` val / `13` test).
3. Single-class folder stamping remains uncorrected inside multi-object scenes.
4. `7,770` harder/cluttered images (`3,162` `REVIEW` + `4,608` `UNLABELLED`) are excluded from this `PASS`-only split.
5. Pixel-area size buckets (`<32x32 px^2 @640`) do not imply `1–2 cm` physical detection without camera calibration.
