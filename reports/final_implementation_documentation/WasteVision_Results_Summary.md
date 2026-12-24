# WasteVision — Verified Experimental & Implementation Results Summary

**Project Title:** AI-Based Small-Object Waste Identification and Automated Segregation Using Computer Vision  
**Model:** `YOLO26n-seg` (Ultralytics `8.4.218`, `3,126,280` un-fused / `2,689,274` fused params, `9.1 GFLOPs`)  
**Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU (`4,095.5 MiB` VRAM, CUDA `8.6`, `amp=True`, `batch=1`, `imgsz=640`)

---

## 1. Dataset & Quality Control Summary
- **Source Images:** `18,064` (`13,456` AI polygon-labelled with `37,429` polygons; `4,608` unlabelled; `13,456` preview files excluded)
- **Readability & Integrity:** `18,060` readable, `4` unreadable, `16` readable unsupported (`11` GIF, `5` MPO), `501` non-RGB
- **Duplicates:** `141` exact SHA-256 groups (`149` extra); `473` unified dHash clusters (`62` cross-class)
- **Annotation QC:** `PASS=10,293`, `REVIEW=3,162`, `FAIL=1`, `UNLABELLED=4,608`
- **Small Objects (@ 640px):** `1,129` small (`< 32x32 px^2`), `11,148` medium, `25,152` large (`5,178` occupy `< 1%` image area)
- **Prepared Clean PASS Dataset (`data/prepared/pseudo_pass_yolo26_seg/`):** `9,876` images (`6,914` train / `1,481` val / `1,481` test), `0` cross-split cluster leaks
- **Human Review Progress:** `201` `Trash` images reviewed by `mayur` (`146` Verified, `4` Corrected, `51` Rejected, `4,553` Pending in queue)

---

## 2. Initial 2-Epoch Training Metrics (`results.csv`)
> **Caveat:** Measured against AI-generated structural `PASS` pseudo-labels (not human-verified ground truth). Two epochs represent initial baseline training only.

| Metric | Epoch 1 | Epoch 2 |
|---|---:|---:|
| Time (s) | 2295.99 | 3959.43 |
| `train/box_loss` | 0.9195 | 0.86057 |
| `train/seg_loss` | 1.60121 | 1.28666 |
| `train/cls_loss` | 5.8964 | 2.08648 |
| `val/box_loss` | 1.04382 | 0.84497 |
| `val/seg_loss` | 1.22626 | 1.09907 |
| `val/cls_loss` | 3.05234 | 2.04676 |
| Box Precision `(B)` | 0.31939 | 0.41529 |
| Box Recall `(B)` | 0.34114 | 0.39198 |
| Box `mAP50(B)` | 0.25075 | 0.34223 |
| Box `mAP50-95(B)` | 0.18222 | 0.27139 |
| Mask Precision `(M)` | 0.3132 | 0.39776 |
| Mask Recall `(M)` | 0.33355 | 0.38671 |
| Mask `mAP50(M)` | 0.23984 | 0.32878 |
| Mask `mAP50-95(M)` | 0.19387 | 0.27525 |

- **Best Epoch-2 Per-Class Mask AP50 (`MaskPR_curve.png`):** `Clothes=0.879`, `Shoes=0.677`, `Glass=0.456`, `Paper=0.452`, `Metal=0.302`, `Cardboard=0.299`, `Electronic_Waste=0.212`, `Biological=0.210`, `Plastic=0.201`, `Battery=0.194`, `Medical=0.055`, `Trash=0.010`.
