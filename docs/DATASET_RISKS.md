# WasteVision — Dataset Risks & Mitigation Plan

**Source Inspected (Read-Only):** `C:\Users\mayur\Downloads\Waste Data set-20261121T125942Z-1-001\Waste Data set\WasteVision_Final_Dataset`  
**Total Unique-Path Images:** 18,064 (13,456 labelled with 41,429 polygons; 4,608 unlabelled)

Training directly on `WasteVision_Final_Dataset` without addressing these risks will produce unreliable metrics and misleading conclusions.

---

## 1. AI-Generated Pseudo-Label Provenance (Not Ground Truth)

### What We Observed
None of the 13,456 `.txt` label files were created or fully verified by human annotators. Inspecting `master_dataset_processor.py` and `full_second_pass_recovery.py` shows they were generated in two automated passes:
- **Pass 1 (`WasteVision_Output` — 7,508 images, 18,842 masks):** Open-vocabulary `yolov8m-worldv2.pt` + COCO `yolo11m-seg.pt` at `conf=0.12`, segmented with `sam2.1_t.pt`. Images with average confidence `< 0.18`, overlapping masks (`> 0.65` of smaller mask), or mask area `> 95%` were sent to `Review` or `Failed`.
- **Pass 2 (`WasteVision_Recovery` — +5,948 images, +18,587 masks):** Re-ran on the 10,553 Pass-1 `Failed`/`Review` images after **lowering YOLO-World confidence to `0.035`**, adding CLAHE contrast enhancement, lowering COCO fallback confidence to `0.05`, and suppressing overlaps via mask NMS instead of flagging for review.

*(Note: Pass 1 + Pass 2 mask counts in summary JSONs total 37,429, while `WasteVision_Final_Dataset` contains 41,429 polygons across 13,456 files—confirming consolidation re-counted/included masks per the final label files.)*

### Why This Is Risky
- At `conf=0.035`, open-vocabulary detectors frequently fire on background textures, shadows, hands, tables, or unrelated objects.
- SAM 2.1 faithfully segments whatever box it is prompted with—meaning a false-positive box becomes a sharp, valid-looking polygon with the wrong label.
- Evaluating a newly trained YOLO model against these pseudo-labels only measures how well the student imitates YOLO-World/SAM, **not** true real-world accuracy.

---

## 2. Severe Class Imbalance

### What We Observed
While raw images vary from `453` (`Trash`) to `2,405` (`Electronic_Waste`), the **labelled** subset is far more skewed because automated pseudo-labelling succeeded at wildly different rates across classes (e.g., `98.21%` on `Shoes` vs. `19.43%` on `Trash` and `41.15%` on `Medical`):

- **Most represented (labelled images / polygons):**
  - `Plastic`: 1,626 images / 5,401 polygons
  - `Glass`: 1,622 images / 6,457 polygons
  - `Paper`: 1,609 images / 4,523 polygons
  - `Metal`: 1,557 images / 6,188 polygons
- **Least represented (labelled images / polygons):**
  - `Trash`: **88 images / 89 polygons** (0 images passed Pass 1; all 88 came from Pass 2 at `conf=0.035`!)
  - `Battery`: 439 images / 562 polygons
  - `Medical`: 644 images / 2,131 polygons
  - `Biological`: 678 images / 3,057 polygons

That is an **~18.5× imbalance in labelled images** (`1,626` vs. `88`) and a **~72.5× imbalance in polygon instances** (`6,457` vs. `89`).

### Why This Is Risky
- Models trained naively will over-predict dominant classes (`Glass`, `Plastic`, `Metal`, `Paper`) and collapse on `Trash` and `Battery`.
- Overall `mAP50` can look artificially high while rare/hazardous classes like `Battery` and `Medical` fail silently.

---

## 3. Duplicate and Near-Duplicate Images

### What We Observed
1. An MD5 byte-hash scan across all **18,064** source images found:
   - **17,915** unique MD5 hashes
   - **141** exact duplicate groups (**149** extra duplicate files)
   - **1 cross-class exact duplicate group** (the exact same image stored under two different waste categories)
2. `consolidate_dataset.py` detected MD5 duplicates for reporting **but still copied duplicate files into `WasteVision_Final_Dataset`**.
3. Near-duplicates (slightly cropped, resized, rotated, or re-compressed copies of the same photo) are not caught by MD5 and require perceptual hashing (e.g., 64-bit dHash).

### Why This Is Risky
- **Train/Val/Test Leakage:** If one copy lands in `train` and an identical or near-identical copy lands in `val` or `test`, validation metrics become falsely inflated due to memorization.
- Cross-class duplicates create contradictory supervision (identical pixels assigned two different class IDs).

---

## 4. Mixed-Class Images, Single-Class Stamping & Missing Annotations

### What We Observed
Inspecting every `.txt` label file across all 12 folders (`13,456` files, `41,429` polygons) confirmed that **100% of polygons in a folder carry only that folder's single class ID** (e.g., every polygon in `Metal/` is class `7`; every polygon in `Plastic/` is class `9`).

### Why This Is Risky
- **False Class Labels in Cluttered Scenes:** If an image in the `Plastic` folder also contains a metal can, cardboard box, or background item, any box proposed by YOLO-World (`"plastic wrapper"`, `"cup"`, etc.) or COCO (`bottle`, `cup`) is stamped as `Plastic` (`9`).
- **Missing Annotations (False Negatives):** Other waste objects of different categories in a cluttered pile are either unannotated (teaching the model to treat real waste as background!) or mislabelled as the folder's category.
- **Small-Object Filtering:** Pass 1 dropped masks smaller than `max(25, 0.001 * w * h)` pixels and Pass 2 dropped `max(20, 0.001 * w * h)`. Very small fragments (e.g., shards, screws, micro-bits of litter) in high-res or cluttered scenes may have been silently discarded, creating missing labels on small objects—the exact target of this project.

---

## 5. Unlabelled Images (4,608 Images — 25.51% of Dataset)

### What We Observed
**4,608** images remain in `Unlabelled/Images/` because both Pass 1 and Pass 2 failed to produce a validated polygon mask. These are **not** random:
- `Trash`: 80.57% unlabelled (365 / 453)
- `Medical`: 58.85% unlabelled (921 / 1,565)
- `Battery`: 41.93% unlabelled (317 / 756)
- `Electronic_Waste`: 38.38% unlabelled (923 / 2,405)
- `Cardboard`: 28.05% unlabelled (310 / 1,105)

### Why This Is Risky
- The images where YOLO-World + COCO + SAM failed are disproportionately **cluttered scenes, small objects, overlapping waste, unusual angles, or low-contrast items**.
- Dropping all 4,608 unlabelled images biases the dataset toward easy, clean, single-object studio photos—hurting real-world generalization on cluttered waste.

---

## 6. Critical Need for a Human-Verified Validation and Test Set

1. **Evaluation Integrity:** You cannot report valid research metrics (`mAP50`, `mAP50-95`, per-class precision/recall, small-object recall) on unverified Pass-1/Pass-2 pseudo-labels.
2. **Minimum Requirement Before Benchmarking:**
   - Curate a **human-verified Golden Validation Set** and **Golden Test Set** stratified across all 12 classes, explicitly including **cluttered, overlapping, multi-class, and small-object images** (including samples drawn from the `Unlabelled` pool!).
   - Every validation and test image must have all visible waste objects labelled with their **true** class (not stamped by folder name) and verified/corrected polygons (or bounding boxes).
3. **Physical Size Claim Guardrail:**
   - Do **not** claim physical `1–2 cm` object detection until you measure pixel dimensions against a calibrated camera setup (known distance, focal length / field of view, and mm-per-pixel ground sample distance) on real test samples.

---

## 7. Recommended Leakage-Free Train / Validation / Test Split Strategy

Follow this exact order (mirroring and extending `web/lib/server/quality.ts` + `web/lib/server/versions.ts` in Python):

1. **Build a Full Image Manifest (Read-Only Index):**
   - Index all 18,064 source images with `image_id`, original path, folder class, width, height, MD5/SHA-256, 64-bit dHash, Laplacian blur score, brightness, label provenance (`pass1`, `pass2`, `unlabelled`), instance count, and polygon areas.
2. **Exact & Near-Duplicate Clustering FIRST (Before Splitting):**
   - Group exact MD5 matches (`141` groups / `149` extras). Remove exact duplicates within the same class (keep highest-quality / Pass-1 labelled copy) and **quarantine/resolve cross-class duplicates** (`1` exact group found; also check near-duplicates).
   - Run 64-bit dHash union-find clustering (e.g., Hamming distance `<= 4` to `6`, verifying visually at the boundary) across **all 12 classes combined** (not class-by-class) so near-identical photos across folders are caught.
3. **Group-Aware Stratified Split:**
   - Assign split (`train` / `val` / `test`, e.g., **70% / 15% / 15%** or **75% / 12.5% / 12.5%**) at the **duplicate-cluster level**, never individual files, so near-duplicates cannot leak across splits.
   - Stratify by class and provenance so scarce classes (`Trash`, `Battery`, `Medical`) have enough test/val samples (aim for at least ~30–50 human-verified images per class in `val` and `test`, supplementing `Trash` from its 365 unlabelled images via manual annotation!).
4. **Lock Golden `val` and `test` Sets:**
   - Freeze the image hashes/IDs of `val` and `test` in a versioned manifest (just like `lockedTest` in `versions.ts`) so future dataset additions or active-learning rounds **never** move a test image into `train`.
   - Human-verify and correct 100% of `val` and `test` annotations (including multi-class objects in the same image) before running model comparisons.
5. **Handle `train` Provenance Cleanly:**
   - Track Pass-1 vs. Pass-2 origin per image. Run baseline experiments with Pass-1-only vs. Pass-1 + filtered Pass-2 vs. human-corrected/active-learning additions on the **same locked human-verified `val` set** to see whether Pass-2 (`conf=0.035`) helps or hurts.
