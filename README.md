# WasteVision

**AI-Based Small-Object Waste Identification and Automated Segregation Using Computer Vision.**

## Purpose

WasteVision aims to identify and classify waste objects using computer vision (targeting YOLO26 instance segmentation), with special emphasis on small objects, overlapping items, and cluttered waste scenes.

## Waste Categories (12 Classes)

0. `Battery`
1. `Biological`
2. `Cardboard`
3. `Clothes`
4. `Electronic_Waste`
5. `Glass`
6. `Medical`
7. `Metal`
8. `Paper`
9. `Plastic`
10. `Shoes`
11. `Trash`

## Workspace Structure

```text
WasteVision/
├── api/
├── configs/
│   ├── classes.yaml
│   ├── dataset.yaml
│   └── pipeline.yaml
├── data/
│   ├── manifests/
│   ├── review/
│   │   ├── backups/
│   │   ├── batches/
│   │   └── corrected_labels/
│   ├── reports/
│   └── prepared/
├── docs/
├── reports/
│   └── figures/
├── scripts/
│   ├── run_dataset_audit.py
│   ├── run_quality_checks.py
│   ├── create_splits.py
│   ├── create_review_batches.py
│   ├── launch_review_ui.py
│   ├── run_review_qa.py
│   ├── prepare_golden_dataset.py
│   ├── check_readiness.py
│   └── prepare_yolo_dataset.py
├── src/
│   ├── data/
│   ├── training/
│   ├── evaluation/
│   └── inference/
└── tests/
```

## Exact Windows Commands

Run all commands from `C:\Users\mayur\OneDrive\Desktop\WasteVision` using the existing Python 3.11 environment (no extra packages required):

```powershell
$PY = "C:\Users\mayur\Downloads\Waste Data set-20261121T125942Z-1-001\Waste Data set\Glass\.venv\Scripts\python.exe"

# 1. Run unit tests
& $PY -m unittest discover -s tests -v

# 2. Run read-only dataset audit & quality checks
& $PY scripts/run_dataset_audit.py
& $PY scripts/run_quality_checks.py
& $PY scripts/create_splits.py

# 3. Create non-overlapping review batches & launch Visual Annotation Review Studio
& $PY scripts/create_review_batches.py --target-per-class 50
& $PY scripts/launch_review_ui.py

# 4. Run 10% Double-Review QA, Golden Dataset Gate, and Training-Readiness Gate
& $PY scripts/run_review_qa.py
& $PY scripts/prepare_golden_dataset.py
& $PY scripts/check_readiness.py

# 5. Phase 4 (PASS-only AI pseudo-label baseline preparation, dry-run, training & evaluation)
& $PY scripts/prepare_yolo_dataset.py --mode pseudo_pass_split
& $PY scripts/train_yolo26_seg.py --dry-run
& $PY scripts/train_yolo26_seg.py --config configs/train_yolo26n_seg.yaml
& $PY scripts/evaluate_yolo26_seg.py --weights runs/pseudo_pass_yolo26n_seg/<RUN_FOLDER>/weights/best.pt --split val
```

### After Completing Manual Verification

Once you have manually reviewed and verified/corrected at least 10 validation + 10 test images per class (prefer 25 + 25) in the Visual Annotation Review Studio (`data\review\review_decisions.csv` and `data\review\corrected_labels\`):

```powershell
& $PY scripts/run_review_qa.py
& $PY scripts/prepare_golden_dataset.py
& $PY scripts/check_readiness.py
```

## Documentation & Reports

- [Phase 4 Training & Evaluation Guide](docs/PHASE_4_TRAINING_GUIDE.md)
- [Human Annotation Guide](docs/HUMAN_ANNOTATION_GUIDE.md)
- [Golden Dataset Policy](docs/GOLDEN_DATASET_POLICY.md)
- [Team Review Workflow](docs/TEAM_REVIEW_WORKFLOW.md)
- [Review Progress Report](reports/REVIEW_PROGRESS_REPORT.md)
- [Golden Dataset Status Report](reports/GOLDEN_DATASET_STATUS.md)
- [Review Disagreement Report](reports/REVIEW_DISAGREEMENT_REPORT.md)
- [Model Readiness Report (YOLO26n-seg Gate)](reports/MODEL_READINESS_REPORT.md)
- [Phase 2 Independent Verification Report](reports/PHASE_2_INDEPENDENT_VERIFICATION.md)
- [Phase 2 Technical Pipeline Guide](docs/PHASE_2_PIPELINE_GUIDE.md)
- [Dataset Audit Report](reports/dataset_audit_report.md)
- [Quality Control & Small-Object Report](reports/quality_control_report.md)
- [Limitations and Unresolved Risks](reports/LIMITATIONS_AND_UNRESOLVED_RISKS.md)
- [Phase 1 Audit & Roadmap Docs](docs/PROJECT_STATUS.md)
