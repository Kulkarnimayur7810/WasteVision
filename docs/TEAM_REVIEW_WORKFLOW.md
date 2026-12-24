# WasteVision — Team Review & QA Workflow

This workflow coordinates safe, duplicate-free human annotation review across team members on Windows without modifying original dataset files.

---

## Step 1: Protect & Back Up Existing Review Work

Before generating batches or rebuilding queues, create a timestamped backup (automatic in batch scripts, or run manually):

```powershell
cd C:\Users\mayur\OneDrive\Desktop\WasteVision
$PY = "C:\Users\mayur\Downloads\Waste Data set-20261121T125942Z-1-001\Waste Data set\Glass\.venv\Scripts\python.exe"
& $PY scripts\launch_review_ui.py --rebuild-queue --build-only
```

Backups are stored under `data\review\backups\backup_<timestamp>\`.

---

## Step 2: Create and Assign Non-Overlapping Review Batches

Generate ~50-image batches per class (prioritized by `Trash`, `Battery`, `Medical`, `Biological`, small objects, overlapping objects, large polygons, and a dedicated cross-class duplicate batch):

```powershell
& $PY scripts\create_review_batches.py --target-per-class 50 --reviewers "mayur,teammate1,teammate2"
```

Or assign a specific batch to one reviewer:

```powershell
& $PY scripts\create_review_batches.py --assign-batch batch_01_Trash --reviewer mayur
```

Batch manifests are written to `data\review\batches\batch_*.csv`, guaranteeing zero overlap across active batches and preserving `duplicate_cluster_id`.

---

## Step 3: Launch the Visual Annotation Review Studio

```powershell
& $PY scripts\launch_review_ui.py
```

1. Open `http://127.0.0.1:8765/`.
2. Select your assigned batch in the **All Batches** filter (or filter by **Priority Tier** / **Class**).
3. Enter your **Reviewer name** once (saved in browser localStorage).
4. Click **Resume Pending** to jump straight to the next unreviewed image.
5. Verify, edit/draw polygons, and save decisions (`Verified [1]`, `Save Corrected [2]`, `Rejected [3]`).
6. Click **Progress Dashboard** or **Export Progress CSV/JSON** at any time to check unique-image progress.

---

## Step 4: Run 10% Independent Double-Review QA

Once a batch is reviewed, sample ~10% for an independent second reviewer (`data\review\qa_double_review_queue.csv`) and compute true agreement/disagreements:

```powershell
& $PY scripts\run_review_qa.py
```

Any disagreements (`status_mismatch`, `class_mismatch`, `low_polygon_iou`) are flagged for expert adjudication in `reports\REVIEW_DISAGREEMENT_REPORT.md`.

---

## Step 5: Build the Golden Dataset & Check Model Readiness

```powershell
& $PY scripts\prepare_golden_dataset.py
& $PY scripts\check_readiness.py
```

Review `reports\GOLDEN_DATASET_STATUS.md` and `reports\MODEL_READINESS_REPORT.md`. Model training remains gated (`NO-GO`) until all readiness checks pass.
