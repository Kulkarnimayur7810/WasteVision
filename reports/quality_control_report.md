# WasteVision — Annotation Quality Control, Imbalance & Small-Object Report

> **Important:** Structural `PASS` only certifies valid YOLO segmentation polygon syntax and geometry. All labels remain AI-generated pseudo-labels (`human_verified_count = 0`) until manually reviewed.

## Annotation Validation Summary

- **Annotated Files Checked:** 13,456
- **PASS (Structurally Valid):** 10,293
- **REVIEW (Requires Human Inspection):** 3,162
- **FAIL (Structurally Invalid):** 1
- **UNLABELLED:** 4,608
- **Total Valid Polygon Instances:** 37,429
- **Review Reason Counts:** `{'extremely_large_mask': 30, 'possible_mixed_class_single_label_stamped': 2331, 'self_intersecting_polygon': 1160, 'suspiciously_large_bbox': 209}`
- **Fail Reason Counts:** `{'unreadable_image': 1}`

## Class Distribution & Imbalance

- **Labelled Image Imbalance Ratio (max / min):** 18.48x
- **Polygon Instance Imbalance Ratio (max / min):** 72.55x
- **Underrepresented Classes:** `['Battery', 'Biological', 'Medical', 'Trash']`

| ID | Class | Total | Labelled | Unlabelled | PASS | REVIEW | FAIL | Polygons |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | Battery | 756 | 439 | 317 | 387 | 52 | 0 | 562 |
| 1 | Biological | 699 | 678 | 21 | 321 | 357 | 0 | 3057 |
| 2 | Cardboard | 1105 | 795 | 310 | 578 | 217 | 0 | 2240 |
| 3 | Clothes | 1528 | 1493 | 35 | 1429 | 64 | 0 | 1540 |
| 4 | Electronic_Waste | 2405 | 1482 | 923 | 1171 | 310 | 1 | 3017 |
| 5 | Glass | 1748 | 1622 | 126 | 1147 | 475 | 0 | 6457 |
| 6 | Medical | 1565 | 644 | 921 | 509 | 135 | 0 | 2131 |
| 7 | Metal | 2068 | 1557 | 511 | 1065 | 492 | 0 | 6188 |
| 8 | Paper | 2155 | 1609 | 546 | 1265 | 344 | 0 | 4523 |
| 9 | Plastic | 2133 | 1626 | 507 | 1190 | 436 | 0 | 5401 |
| 10 | Shoes | 1449 | 1423 | 26 | 1145 | 278 | 0 | 2224 |
| 11 | Trash | 453 | 88 | 365 | 86 | 2 | 0 | 89 |

## Small-Object Analysis

- **Disclaimer:** Pixel and area-percentage thresholds do NOT map to physical dimensions (such as 1-2 cm) without camera calibration and ground-sample-distance (mm/px) measurements.
- **Counts Projected at 640px Longest Side:** `{'small': 1129, 'medium': 11148, 'large': 25152}`
- **Counts by Relative BBox Area %:** `{'small': 5178, 'medium': 11110, 'large': 21141}`
- **Area % Percentiles (p10 / p50 / p90):** `{'p10': 0.7669, 'p50': 6.6939, 'p90': 44.1177}`

## Human Verification Queue

- **Total Candidates Flagged:** 9,825
- **Queue Rows Exported:** 5,000
- **Initial Verification Status:** `Pending (0 auto-verified)`
- **Queue File:** `C:\Users\mayur\OneDrive\Desktop\WasteVision\data\manifests\human_review_queue.csv`
