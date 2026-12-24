"""Config-driven YOLO26n-seg trainer tailored for 4 GB VRAM GPUs and pseudo-label provenance tracking."""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import yaml

from src.data.common import load_yaml, resolve_workspace_path, set_deterministic_seed, write_csv, write_json

LOGGER = logging.getLogger("wastevision.trainer")


def pick_device(requested: str) -> str:
    """Select compute device cleanly; raise if CUDA was requested without GPU."""
    req = (requested or "auto").strip()
    if req in ("", "auto"):
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if req.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU was requested in config, but torch.cuda.is_available() is False.")
    return req


def _num(val: Any) -> float | None:
    try:
        f = float(val)
        return None if f != f else round(f, 6)
    except Exception:
        return None


def check_yolo26_and_gpu(device_req: str = "cuda:0", offline_arch_yaml: str = "yolo26n-seg.yaml") -> dict[str, Any]:
    """Verify Ultralytics YOLO26n-seg architecture support and CUDA/AMP availability without downloading weights."""
    import ultralytics
    from ultralytics import YOLO

    device = pick_device(device_req)
    cuda_ok = torch.cuda.is_available()
    gpu_info: dict[str, Any] = {"cuda_available": cuda_ok, "selected_device": device}
    if cuda_ok:
        props = torch.cuda.get_device_properties(0)
        gpu_info.update(
            {
                "gpu_name": props.name,
                "vram_mb": round(props.total_memory / (1024**2), 1),
                "compute_capability": f"{props.major}.{props.minor}",
                "amp_supported": props.major >= 7,
            }
        )

    model = YOLO(offline_arch_yaml)
    params = sum(p.numel() for p in model.model.parameters())
    return {
        "ultralytics_version": ultralytics.__version__,
        "torch_version": torch.__version__,
        "yolo26_yaml_loaded": offline_arch_yaml,
        "yolo26_task": model.task,
        "yolo26_params": int(params),
        "gpu": gpu_info,
    }


def run_training(
    workspace_root: Path,
    train_cfg_path: str | Path,
    dry_run: bool = False,
    epochs_override: int | None = None,
    batch_override: int | None = None,
    imgsz_override: int | None = None,
    weights_override: str | None = None,
    device_override: str | None = None,
) -> dict[str, Any]:
    """Validate environment and run (or dry-run) YOLO26n-seg training without overwriting prior runs."""
    cfg = load_yaml(resolve_workspace_path(workspace_root, train_cfg_path))
    m_cfg = cfg.get("model", {})
    d_cfg = cfg.get("data", {})
    t_cfg = cfg.get("training", {})
    o_cfg = cfg.get("outputs", {})

    seed = int(t_cfg.get("seed", 42))
    set_deterministic_seed(seed)

    dataset_yaml = resolve_workspace_path(workspace_root, d_cfg["dataset_yaml"])
    if not dataset_yaml.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {dataset_yaml}. Run prepare_yolo_dataset.py --mode pseudo_pass_split first.")

    with open(dataset_yaml, "r", encoding="utf-8") as f:
        ds_meta = yaml.safe_load(f) or {}
    ds_root = Path(ds_meta["path"]) if Path(ds_meta.get("path", "")).is_absolute() else (dataset_yaml.parent / ds_meta.get("path", "")).resolve()
    train_imgs_dir = ds_root / ds_meta.get("train", "images/train")
    val_imgs_dir = ds_root / ds_meta.get("val", "images/val")
    if not train_imgs_dir.is_dir() or not val_imgs_dir.is_dir():
        raise FileNotFoundError(f"Expected train and val directories under {ds_root}")

    n_train = sum(1 for p in train_imgs_dir.iterdir() if p.is_file())
    n_val = sum(1 for p in val_imgs_dir.iterdir() if p.is_file())
    if n_train == 0 or n_val == 0:
        raise RuntimeError(f"Dataset requires non-empty train ({n_train}) and val ({n_val}) splits.")

    device_req = device_override or str(t_cfg.get("device", "cuda:0"))
    compat = check_yolo26_and_gpu(device_req=device_req, offline_arch_yaml=str(m_cfg.get("offline_arch_yaml", "yolo26n-seg.yaml")))

    epochs = int(epochs_override if epochs_override is not None else t_cfg.get("epochs", 50))
    batch = int(batch_override if batch_override is not None else t_cfg.get("batch", 1))
    imgsz = int(imgsz_override if imgsz_override is not None else t_cfg.get("imgsz", 640))
    workers = int(t_cfg.get("workers", 0))
    amp_req = bool(t_cfg.get("amp", True))
    amp_enabled = amp_req and compat["gpu"]["selected_device"] != "cpu"
    cache_enabled = bool(t_cfg.get("cache", False))
    weights_ref = weights_override or str(m_cfg.get("weights", "yolo26n-seg.pt"))

    run_base = resolve_workspace_path(workspace_root, o_cfg.get("runs_dir", "runs/pseudo_pass_yolo26n_seg"))
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%SZ")
    exp_name = f"{cfg.get('experiment_name', 'yolo26n_seg')}_{ts}"
    run_dir = run_base / exp_name

    summary: dict[str, Any] = {
        "dry_run": dry_run,
        "experiment_name": exp_name,
        "label_provenance_warning": cfg.get(
            "label_provenance",
            "AI_PSEUDO_LABELS_PASS_ONLY_NOT_HUMAN_VERIFIED",
        ),
        "dataset_yaml": str(dataset_yaml),
        "dataset_counts": {"train": n_train, "val": n_val},
        "compatibility": compat,
        "resolved_hyperparameters": {
            "weights": weights_ref,
            "pretrained": bool(m_cfg.get("pretrained", True)),
            "epochs": epochs,
            "patience": int(t_cfg.get("patience", 15)),
            "imgsz": imgsz,
            "batch": batch,
            "workers": workers,
            "device": compat["gpu"]["selected_device"],
            "amp": amp_enabled,
            "cache": cache_enabled,
            "seed": seed,
            "deterministic": bool(t_cfg.get("deterministic", True)),
            "lr0": float(t_cfg.get("lr0", 0.01)),
            "optimizer": str(t_cfg.get("optimizer", "auto")),
            "close_mosaic": int(t_cfg.get("close_mosaic", 10)),
        },
        "run_dir": str(run_dir),
    }

    if dry_run:
        LOGGER.info("Dry-run passed: device=%s, batch=%d, imgsz=%d, train=%d, val=%d", compat["gpu"]["selected_device"], batch, imgsz, n_train, n_val)
        return summary

    from ultralytics import YOLO

    run_dir.mkdir(parents=True, exist_ok=False)
    write_json(run_dir / "experiment_metadata.json", summary)

    model = YOLO(weights_ref)
    epoch_rows: list[dict[str, Any]] = []

    def on_fit_epoch_end(trainer: Any) -> None:
        ep = int(trainer.epoch) + 1
        if ep > epochs:
            return
        metrics = {k: _num(v) for k, v in (trainer.metrics or {}).items()}
        try:
            losses = {k.replace("train/", ""): _num(v) for k, v in trainer.label_loss_items(trainer.tloss, prefix="train").items()}
        except Exception:
            losses = {}
        row = {
            "epoch": ep,
            "box_loss": losses.get("box_loss"),
            "seg_loss": losses.get("seg_loss"),
            "cls_loss": losses.get("cls_loss"),
            "dfl_loss": losses.get("dfl_loss"),
            "l1_loss": losses.get("l1_loss"),
            "sem_loss": losses.get("sem_loss"),
            "val_box_precision": metrics.get("metrics/precision(B)"),
            "val_box_recall": metrics.get("metrics/recall(B)"),
            "val_box_map50": metrics.get("metrics/mAP50(B)"),
            "val_box_map50_95": metrics.get("metrics/mAP50-95(B)"),
            "val_mask_precision": metrics.get("metrics/precision(M)"),
            "val_mask_recall": metrics.get("metrics/recall(M)"),
            "val_mask_map50": metrics.get("metrics/mAP50(M)"),
            "val_mask_map50_95": metrics.get("metrics/mAP50-95(M)"),
            "lr": _num(trainer.optimizer.param_groups[0]["lr"]) if trainer.optimizer else None,
        }
        epoch_rows.append(row)
        write_csv(run_dir / "epoch_metrics.csv", list(row.keys()), epoch_rows)

    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)

    model.train(
        data=str(dataset_yaml),
        epochs=epochs,
        patience=int(t_cfg.get("patience", 15)),
        imgsz=imgsz,
        batch=batch,
        workers=workers,
        device=compat["gpu"]["selected_device"],
        amp=amp_enabled,
        cache=cache_enabled,
        seed=seed,
        deterministic=bool(t_cfg.get("deterministic", True)),
        lr0=float(t_cfg.get("lr0", 0.01)),
        optimizer=str(t_cfg.get("optimizer", "auto")),
        close_mosaic=int(t_cfg.get("close_mosaic", 10)),
        plots=bool(t_cfg.get("plots", True)),
        project=str(run_base),
        name=exp_name,
        exist_ok=True,
        verbose=True,
    )

    best_pt = run_dir / "weights" / "best.pt"
    last_pt = run_dir / "weights" / "last.pt"
    summary["artifacts"] = {
        "best_pt": str(best_pt) if best_pt.is_file() else "",
        "last_pt": str(last_pt) if last_pt.is_file() else "",
        "epoch_metrics_csv": str(run_dir / "epoch_metrics.csv"),
    }
    summary["epochs_completed"] = len(epoch_rows)
    write_json(run_dir / "training_summary.json", summary)
    LOGGER.info("Training completed (%d epochs). Best checkpoint: %s", len(epoch_rows), summary["artifacts"]["best_pt"])
    return summary
