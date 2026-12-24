# WasteVision — Human Annotation & Verification Guide

This guide explains how to accurately review, verify, and correct polygon segmentation labels in the **Visual Annotation Review Studio** (`scripts/launch_review_ui.py`).

---

## 1. The 12 WasteVision Classes

| ID | Class Name | Typical Examples |
|---:|---|---|
| 0 | `Battery` | AA/AAA/9V cells, button cells, lithium packs, car batteries |
| 1 | `Biological` | Food scraps, fruit peels, leaves, organic waste |
| 2 | `Cardboard` | Corrugated shipping boxes, brown cartons, flat cardboard sheets |
| 3 | `Clothes` | Shirts, trousers, fabrics, rags, textile garments |
| 4 | `Electronic_Waste` | Circuit boards, cables/wires, phones, laptops, chargers, small appliances |
| 5 | `Glass` | Glass bottles, jars, cups, broken glass shards |
| 6 | `Medical` | Face masks, surgical gloves, syringes, pill blister packs, bandages |
| 7 | `Metal` | Beverage cans, spray cans, foil, metal scrap, lids |
| 8 | `Paper` | Newspapers, paper sheets, paper cups, Tetra Pak cartons, magazines |
| 9 | `Plastic` | Plastic bottles, polythene bags, food containers, wrappers, cigarette butts |
| 10 | `Shoes` | Sneakers, boots, sandals, slippers |
| 11 | `Trash` | Mixed/unrecyclable litter, dirty wrappers, styrofoam debris |

---

## 2. How to Identify a Correct Polygon

A polygon is ready to be marked **`Verified [1]`** when ALL of the following are true:
1. **Tight Boundary:** The polygon closely follows the visible outline of the waste object without wrapping huge patches of table, floor, hand, or background.
2. **Valid Geometry:** Edges do not twist across each other (no self-intersecting "bowtie" shapes) and there are at least 3 vertices.
3. **Accurate Class:** Every polygon's class ID matches the **actual object** inside it (not blindly assumed from the folder name).
4. **Complete Coverage:** All clearly visible waste objects in the image have their own polygons.

> **Important Rule:** An unlabelled image with **0 polygons** can **never** be marked `Verified`. Either draw polygons for the waste items and click **`Save Corrected [2]`**, or mark **`Rejected [3]`** if the image is unusable.

---

## 3. Identifying Common Annotation Errors

### A. Missing Waste Objects
- **What to look for:** Small fragments (bottle caps, glass shards, screws, cigarette butts, pills) or secondary items in cluttered piles that the AI pseudo-labeller missed.
- **What to do:**
  1. Scroll the mouse wheel to zoom in (`Shift+Drag` to pan).
  2. Check **"Potentially missing waste objects"**.
  3. Select the correct class in **Active Class**, click **`+ Add Polygon`**, click around the missed item, and click **`Finish Polygon [Enter]`**.
  4. Click **`Save Corrected [2]`**.

### B. Overlapping Objects
- **What to look for:** Two cans, bottles, or wrappers lying on top of each other merged into one giant blob—or duplicate overlapping polygons covering the exact same object.
- **What to do:**
  - If two identical polygons cover the same object, click one and press **Delete Selected**.
  - If two distinct objects were merged into one polygon, reshape the first polygon around object #1 (drag the white vertex dots), then draw a new polygon for object #2, and click **`Save Corrected [2]`**.

### C. Wrong Class Assignments (Folder-Stamping Errors)
- **What to look for:** Because AI pseudo-labels were stamped using each folder's single class ID, a cluttered photo from the `Plastic` folder may also contain a `Metal` can or `Paper` cup mislabelled as `Plastic`.
- **What to do:**
  1. Check **"Incorrect class assignment"**.
  2. Click the mislabelled polygon, choose the true class in **Active Class**, and save as **`Corrected [2]`**.
  3. For **cross-class duplicate clusters** (`batch_13_Cross_Class_Duplicates`), write a short note explaining which class is truly shown in the image.

### D. Uncertain Annotations (Flag for Expert Review)
- **What to look for:** Extremely blurry items, heavy occlusion where material type (e.g., clear plastic vs. glass, cardboard vs. thick paper) cannot be told reliably, or ambiguous medical/e-waste components.
- **What to do:**
  1. Check **"Flag uncertain image for expert review"**.
  2. Explain the ambiguity in **Correction notes**.
  3. Leave as **`Keep Pending [4]`** (or **`Rejected [3]`** if completely unreadable/corrupted/unrelated non-waste).
