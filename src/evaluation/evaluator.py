"""Comprehensive YOLO26 instance segmentation evaluation with pseudo-label provenance warnings and small-object metrics."""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml
from PIL import Image

from src.data.common import read_csv, write_csv, write_json
from src.training.trainer import pick_device

LOGGER = logging.getLogger("wastevision.evaluator")
PSEUDO_WARNING = "WARNING: Metrics computed against AI-generated pseudo-label annotations (structural PASS only), NOT human-verified ground truth."


def _num(val: Any) -> float | None:
    try:
        f = float(val)
        return None if f != f else round(f, 6)
    except Exception:
        return None


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1])
    ub = (b[2] - b[0]) * (b[3] - b[1])
    denom = ua + ub - inter
    return inter / denom if denom > 0.0 else 0.0


def _bucket_640(area_640: float) -> str:
    if area_640 < 1024.0:
        return "small"
    if area_640 < 9216.0:
        return "medium"
    return "large"


def _load_gt_boxes_with_size(label_path: Path, w: int, h: int, ref_imgsz: int = 640) -> list[dict[str, Any]]:
    if not label_path.is_file():
        return []
    out: list[dict[str, Any]] = []
    scale = ref_imgsz / float(max(w, h)) if max(w, h) > 0 else 1.0
    for ln in label_path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = ln.strip().split()
        if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
            continue
        cid = int(parts[0])
        coords = [float(x) for x in parts[1:]]
        xs = [coords[i] * w for i in range(0, len(coords), 2)]
        ys = [coords[i + 1] * h for i in range(0, len(coords), 2)]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        area_640 = ((x2 - x1) * scale) * ((y2 - y1) * scale)
        out.append({"class_id": cid, "box": (x1, y1, x2, y2), "size_bucket": _bucket_640(area_640)})
    return out


def _plot_loss_curves(results_csv: Path, out_png: Path) -> str | None:
    if not results_csv.is_file():
        return None
    rows = read_csv(results_csv)
    if not rows:
        return None
    # Strip Ultralytics CSV whitespace from keys
    cleaned = [{k.strip(): v.strip() for k, v in r.items()} for r in rows]
    epochs = [int(float(r["epoch"])) for r in cleaned if "epoch" in r]
    if not epochs:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for col, label in [("train/box_loss", "train box"), ("train/seg_loss", "train seg"), ("val/box_loss", "val box"), ("val/seg_loss", "val seg")]:
        if col in cleaned[0]:
            axes[0].plot(epochs, [float(r[col]) for r in cleaned], label=label)
    axes[0].set_title("Training & Validation Losses")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    for col, label in [("metrics/mAP50(B)", "Box mAP50"), ("metrics/mAP50(M)", "Mask mAP50"), ("metrics/mAP50-95(M)", "Mask mAP50-95")]:
        if col in cleaned[0]:
            axes[1].plot(epochs, [float(r[col]) for r in cleaned], label=label)
    axes[1].set_title("Validation Segmentation Metrics (Pseudo-Labels)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].legend()

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return str(out_png)


def evaluate_checkpoint(
    workspace_root: Path,
    checkpoint_path: str | Path,
    dataset_yaml: str | Path,
    split: str = "val",
    imgsz: int = 640,
    batch: int = 1,
    device_req: str = "cuda:0",
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.50,
    training_results_csv: str | Path | None = None,
    output_dir: str | Path | None = None,
    is_human_verified: bool = False,
) -> dict[str, Any]:
    """Evaluate a YOLO26 segmentation checkpoint on a chosen split with small-object and per-class reporting."""
    from ultralytics import YOLO

    ckpt = Path(checkpoint_path)
    if not ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
    ds_yaml = Path(dataset_yaml)
    if not ds_yaml.is_file():
        raise FileNotFoundError(f"dataset.yaml not found: {ds_yaml}")

    with open(ds_yaml, "r", encoding="utf-8") as f:
        ds_cfg = yaml.safe_load(f) or {}
    ds_root = Path(ds_cfg["path"]) if Path(ds_cfg.get("path", "")).is_absolute() else (ds_yaml.parent / ds_cfg.get("path", "")).resolve()
    names = {int(k): str(v) for k, v in (ds_cfg.get("names") or {}).items()}

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%SZ")
    out_root = Path(output_dir) if output_dir else (workspace_root / "reports" / "experiments" / f"eval_{split}_{ts}")
    out_root.mkdir(parents=True, exist_ok=False)

    device = pick_device(device_req)
    model = YOLO(str(ckpt))

    # Build a temporary split-specific YAML pointing Ultralytics val() to the requested split
    split_rel = ds_cfg.get(split, f"images/{split}")
    eval_yaml = out_root / f"_eval_{split}.yaml"
    eval_cfg = {
        "path": str(ds_root.as_posix()),
        "train": split_rel,
        "val": split_rel,
        "nc": len(names),
        "names": names,
    }
    eval_yaml.write_text(yaml.safe_dump(eval_cfg, sort_keys=False), encoding="utf-8")

    res = model.val(
        data=str(eval_yaml),
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=0,
        plots=True,
        verbose=False,
        project=str(out_root),
        name="ultralytics_val",
        exist_ok=True,
    )

    box_m = {
        "precision": _num(res.box.mp),
        "recall": _num(res.box.mr),
        "map50": _num(res.box.map50),
        "map50_95": _num(res.box.map),
    }
    mask_m = {
        "precision": _num(res.seg.mp) if hasattr(res, "seg") else None,
        "recall": _num(res.seg.mr) if hasattr(res, "seg") else None,
        "map50": _num(res.seg.map50) if hasattr(res, "seg") else None,
        "map50_95": _num(res.seg.map) if hasattr(res, "seg") else None,
    }

    per_class_rows: list[dict[str, Any]] = []
    if hasattr(res, "seg") and hasattr(res.seg, "ap_class_index"):
        for i, ci in enumerate(res.seg.ap_class_index.tolist()):
            per_class_rows.append(
                {
                    "class_id": int(ci),
                    "class_name": names.get(int(ci), str(ci)),
                    "box_precision": _num(res.box.p[i]),
                    "box_recall": _num(res.box.r[i]),
                    "box_ap50": _num(res.box.ap50[i]),
                    "box_ap50_95": _num(res.box.ap[i]),
                    "mask_precision": _num(res.seg.p[i]),
                    "mask_recall": _num(res.seg.r[i]),
                    "mask_ap50": _num(res.seg.ap50[i]),
                    "mask_ap50_95": _num(res.seg.ap[i]),
                }
            )
    write_csv(
        out_root / "per_class_metrics.csv",
        [
            "class_id",
            "class_name",
            "box_precision",
            "box_recall",
            "box_ap50",
            "box_ap50_95",
            "mask_precision",
            "mask_recall",
            "mask_ap50",
            "mask_ap50_95",
        ],
        per_class_rows,
    )

    # Save confusion matrix CSV
    cm_labels = [names[i] for i in sorted(names)] + ["background"]
    cm_matrix = res.confusion_matrix.matrix.tolist() if getattr(res, "confusion_matrix", None) is not None else []
    cm_rows = []
    for r_idx, row_vals in enumerate(cm_matrix):
        lbl = cm_labels[r_idx] if r_idx < len(cm_labels) else f"row_{r_idx}"
        rec = {"row_label": lbl}
        for c_idx, val in enumerate(row_vals):
            col_lbl = cm_labels[c_idx] if c_idx < len(cm_labels) else f"col_{c_idx}"
            rec[col_lbl] = int(val)
        cm_rows.append(rec)
    if cm_rows:
        write_csv(out_root / "confusion_matrix.csv", ["row_label", *cm_labels], cm_rows)

    # Small / Medium / Large size-bucketed recall & precision against split labels
    img_dir = ds_root / split_rel
    lbl_dir = ds_root / split_rel.replace("images", "labels", 1)
    bucket_stats = {b: {"gt": 0, "tp": 0, "fp": 0} for b in ("small", "medium", "large")}
    img_files = sorted(p for p in img_dir.iterdir() if p.is_file())
    scale_fn = lambda w, h: (imgsz / float(max(w, h))) if max(w, h) > 0 else 1.0

    for ip in img_files:
        with Image.open(ip) as im:
            w, h = im.size
        gt_items = _load_gt_boxes_with_size(lbl_dir / f"{ip.stem}.txt", w, h, ref_imgsz=imgsz)
        for g in gt_items:
            bucket_stats[g["size_bucket"]]["gt"] += 1

        pred_res = model.predict(str(ip), conf=conf_thresh, iou=0.7, imgsz=imgsz, device=device, verbose=False)[0]
        preds = []
        if pred_res.boxes is not None and len(pred_res.boxes):
            for c, xy, s in zip(pred_res.boxes.cls.tolist(), pred_res.boxes.xyxy.tolist(), pred_res.boxes.conf.tolist()):
                preds.append((int(c), tuple(xy), float(s)))

        used_gt: set[int] = set()
        sc = scale_fn(w, h)
        for pc, pbox, _ps in sorted(preds, key=lambda x: -x[2]):
            best_j = None
            best_iou = 0.0
            for j, g in enumerate(gt_items):
                if j in used_gt or g["class_id"] != pc:
                    continue
                iou = _box_iou(pbox, g["box"])
                if iou >= iou_thresh and iou > best_iou:
                    best_iou = iou
                    best_j = j
            if best_j is not None:
                used_gt.add(best_j)
                bucket_stats[gt_items[best_j]["size_bucket"]]["tp"] += 1
            else:
                p_area_640 = ((pbox[2] - pbox[0]) * sc) * ((pbox[3] - pbox[1]) * sc)
                bucket_stats[_bucket_640(p_area_640)]["fp"] += 1

    size_rows: list[dict[str, Any]] = []
    for b in ("small", "medium", "large"):
        gt_n = bucket_stats[b]["gt"]
        tp_n = bucket_stats[b]["tp"]
        fp_n = bucket_stats[b]["fp"]
        fn_n = max(0, gt_n - tp_n)
        prec = round(tp_n / (tp_n + fp_n), 4) if (tp_n + fp_n) > 0 else None
        rec = round(tp_n / gt_n, 4) if gt_n > 0 else None
        size_rows.append({"size_bucket_640": b, "gt_instances": gt_n, "tp": tp_n, "fp": fp_n, "fn": fn_n, "precision": prec, "recall": rec})
    write_csv(out_root / "size_bucket_metrics.csv", ["size_bucket_640", "gt_instances", "tp", "fp", "fn", "precision", "recall"], size_rows)

    loss_plot = _plot_loss_curves(Path(training_results_csv), out_root / "loss_and_metric_curves.png") if training_results_csv else None

    summary = {
        "provenance_warning": (
            "Human-verified ground truth." if is_human_verified else PSEUDO_WARNING
        ),
        "is_human_verified_ground_truth": is_human_verified,
        "checkpoint": str(ckpt),
        "dataset_yaml": str(ds_yaml),
        "split": split,
        "images_evaluated": len(img_files),
        "device": device,
        "imgsz": imgsz,
        "box_metrics": box_m,
        "mask_metrics": mask_m,
        "size_bucket_metrics": size_rows,
        "loss_curve_plot": loss_plot,
        "output_dir": str(out_root),
    }
    write_json(out_root / "evaluation_summary.json", summary)

    md_lines = [
        f"# WasteVision — YOLO26n-seg Evaluation Report (`{split}` split)",
        "",
        f"> **{summary['provenance_warning']}**",
        "",
        f"- **Checkpoint:** `{ckpt}`",
        f"- **Images Evaluated:** `{len(img_files)}` | **Device:** `{device}` | **imgsz:** `{imgsz}`",
        f"- **Box Metrics:** Precision=`{box_m['precision']}`, Recall=`{box_m['recall']}`, mAP50=`{box_m['map50']}`, mAP50-95=`{box_m['map50_95']}`",
        f"- **Mask Metrics:** Precision=`{mask_m['precision']}`, Recall=`{mask_m['recall']}`, mAP50=`{mask_m['map50']}`, mAP50-95=`{mask_m['map50_95']}`",
        "",
        f"## Small-Object Performance (`conf={conf_thresh}`, `IoU>={iou_thresh}`, projected @ {imgsz}px)",
        "",
        "| Size Bucket | Instances | TP | FP | FN | Precision | Recall |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for sr in size_rows:
        md_lines.append(f"| {sr['size_bucket_640']} | {sr['gt_instances']} | {sr['tp']} | {sr['fp']} | {sr['fn']} | {sr['precision']} | {sr['recall']} |")

    md_lines.extend(["", "## Per-Class Segmentation Metrics", "", "| ID | Class | Mask P | Mask R | Mask AP50 | Mask AP50-95 |", "|---:|---|---:|---:|---:|---:|"])
    for cr in per_class_rows:
        md_lines.append(f"| {cr['class_id']} | {cr['class_name']} | {cr['mask_precision']} | {cr['mask_recall']} | {cr['mask_ap50']} | {cr['mask_ap50_95']} |")

    (out_root / "evaluation_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary
