# WasteVision — Golden Dataset Status Report

- **Golden Gate Ready (`>= 10` val & `>= 10` test per class):** **False**
- **Meets Preferred Target (`>= 25` val & `>= 25` test per class):** **False**
- **Golden Export Created:** **False**
- **Eligible Human-Verified Images (with valid polygons + audit record):** `72`
- **Excluded During Policy Checks:** `{'invalid_or_self_intersecting_geometry_poly_0': 1, 'unadjudicated_cross_class_duplicate': 3, 'zero_polygon_or_unlabelled_marked_verified': 61}`
- **Duplicate Cluster Leaks Across Splits:** `0`

## Per-Class Golden Coverage

| ID | Class | Eligible Verified | Train (70%) | Val (15%) | Test (15%) | Initial Min (10/10) | Preferred (25/25) |
|---:|---|---:|---:|---:|---:|---|---|
| 0 | Battery | 0 | 0 | 0 | 0 | INSUFFICIENT | BELOW_TARGET |
| 1 | Biological | 0 | 0 | 0 | 0 | INSUFFICIENT | BELOW_TARGET |
| 2 | Cardboard | 0 | 0 | 0 | 0 | INSUFFICIENT | BELOW_TARGET |
| 3 | Clothes | 0 | 0 | 0 | 0 | INSUFFICIENT | BELOW_TARGET |
| 4 | Electronic_Waste | 0 | 0 | 0 | 0 | INSUFFICIENT | BELOW_TARGET |
| 5 | Glass | 0 | 0 | 0 | 0 | INSUFFICIENT | BELOW_TARGET |
| 6 | Medical | 0 | 0 | 0 | 0 | INSUFFICIENT | BELOW_TARGET |
| 7 | Metal | 0 | 0 | 0 | 0 | INSUFFICIENT | BELOW_TARGET |
| 8 | Paper | 0 | 0 | 0 | 0 | INSUFFICIENT | BELOW_TARGET |
| 9 | Plastic | 0 | 0 | 0 | 0 | INSUFFICIENT | BELOW_TARGET |
| 10 | Shoes | 0 | 0 | 0 | 0 | INSUFFICIENT | BELOW_TARGET |
| 11 | Trash | 72 | 50 | 11 | 11 | PASS | BELOW_TARGET |

> **Gate Status:** Golden dataset NOT created: insufficient human-verified validation/test coverage across classes.
