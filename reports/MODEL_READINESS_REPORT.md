# WasteVision — Model Training Readiness Report (YOLO26n-seg Gate)

## Overall Gate Decision: **NO-GO: Do NOT start YOLO26n-seg training yet**

Training remains **blocked** until human verification establishes a duplicate-free, traceable golden validation and test set meeting minimum class coverage.

## Readiness Checklist

| Requirement | Status | Observed Evidence |
|---|---|---|
| 1. Dataset integrity | **NEEDS REVIEW** | 18,064 source images, 0 missing/orphan labels; 4 unreadable, 16 readable unsupported (GIF/MPO), 501 non-RGB modes. |
| 2. Annotation validity | **NEEDS REVIEW** | PASS=10,293, REVIEW=3,162, FAIL=1, UNLABELLED=4,608. Structural PASS != semantic verification. |
| 3. Human verification coverage | **NOT READY** | Eligible verified (with polygons)=72, raw Verified/Corrected=137 (excluded policy checks={'invalid_or_self_intersecting_geometry_poly_0': 1, 'unadjudicated_cross_class_duplicate': 3, 'zero_polygon_or_unlabelled_marked_verified': 61}), Rejected=42, Pending=4,575. |
| 4. Class representation | **NOT READY** | Golden shortfalls=11 / 12 classes; source labelled imbalance=18.48x; underrepresented=['Battery', 'Biological', 'Medical', 'Trash']. |
| 5. Duplicate leakage | **NEEDS REVIEW** | Cross-split duplicate leaks=0; 473 clusters (62 cross-class clusters require adjudication). |
| 6. Small-object coverage | **NEEDS REVIEW** | 1,129 small instances (<32x32 px^2 @640px) and 5,178 (<1% area); no verified small-object eval set or mm/px calibration. |
| 7. Train/validation/test separation | **NOT READY** | golden_ready=False; golden val=11, test=11. |
| 8. YOLO segmentation label compatibility | **NEEDS REVIEW** | All 37,429 lines parse as YOLO polygons; 1,160 files have Shapely self-intersection warnings requiring review/repair. |
| 9. Traceability & Double-Review QA | **READY / QA: NEEDS REVIEW** | audit_trail events=268; double-review completed=0/18, disagreements=0. |
| 10. Export reproducibility | **NOT READY** | Golden YOLO26 export created=False; generic verified_eval export=False. |

## Required Actions Before Recommending `YOLO26n-seg` Training

1. Review and resolve any `zero_polygon_or_unlabelled_marked_verified` anomalies (`63` unlabelled Trash images currently marked Verified with 0 polygons) by drawing polygons and saving as `Corrected`, or marking `Rejected`.
2. Complete verification of review batches in `data/review/batches/` using `scripts/launch_review_ui.py` until every class meets at least **10 val + 10 test** (prefer **25 val + 25 test**) eligible verified images.
3. Run `scripts/run_review_qa.py` and resolve any double-review disagreements.
4. Run `scripts/prepare_golden_dataset.py` until `golden_ready == True` and `exported == True`.
5. Re-run `scripts/check_readiness.py` to confirm all training-gate checks clear.

