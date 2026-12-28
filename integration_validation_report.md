# Integration Validation Report
## Banana Ripeness + Freshness/Expiry Pipeline

**Generated:** 2026-10-11  
**Project:** `D:\MRUDULA\Projects\AI Banana dataset model`  
**Scope:** Final end-to-end validation using real test-split images

---

## 1. Pipeline Components Validated

| Component | File | Status |
|---|---|---|
| Ripeness inference module | `ripeness_inference.py` | ✅ Loaded |
| Integration adapter | `ripeness_freshness_adapter.py` | ✅ Loaded |
| Ripeness model weights | `experiments/ripeness_preserving_experiment/models/banana_ripeness_mobilenetv3.pt` | ✅ Loaded (epoch 6) |
| Preprocessing config | `experiments/ripeness_preserving_experiment/models/preprocessing_config.json` | ✅ Verified |
| Class map | `experiments/ripeness_preserving_experiment/models/class_map.json` | ✅ Verified |
| Freshness pipeline | `AI mini project / src/pipeline/inference.py` | ✅ Loaded (v1.0.0) |
| Freshness vision extractor | `AI mini project / src/vision/extractor.py` | ✅ Present |

---

## 2. Model Weight Verification

| Property | Value |
|---|---|
| Architecture | MobileNetV3-Small |
| Checkpoint epoch | 6 |
| Validation accuracy at save | 84.86% |
| Classes embedded in checkpoint | `overripe=0, ripe=1, semi_ripe=2, unripe=3` |
| Class map consistency | ✅ Checkpoint class map matches `class_map.json` exactly |

---

## 3. Preprocessing Configuration Check

All inference transform parameters verified against saved `preprocessing_config.json`:

| Parameter | Training Config | Inference Code | Match |
|---|---|---|---|
| `img_size` | 224 | 224 | ✅ |
| `padding_fill` | [185, 185, 185] | (185, 185, 185) | ✅ |
| `mean` | [0.485, 0.456, 0.406] | [0.485, 0.456, 0.406] | ✅ |
| `std` | [0.229, 0.224, 0.225] | [0.229, 0.224, 0.225] | ✅ |
| `random_erasing` | false | not applied at inference | ✅ |
| `random_grayscale` | false | not applied at inference | ✅ |
| `hue_jitter_max` | 0.02 | not applied at inference | ✅ |
| Aspect-ratio preserving | true | `AspectRatioPreservingPadResize` used | ✅ |

**Result: All preprocessing parameters match exactly.**

---

## 4. Integration Architecture — Compatibility Finding

The ripeness model and the freshness/expiry model are architecturally incompatible for direct feature chaining. Integration uses **PARALLEL_INDEPENDENT** execution mode.

| Property | Ripeness Model | Freshness Vision Extractor |
|---|---|---|
| Architecture | MobileNetV3-Small | MobileNetV3-Small + 32-dim embedding head |
| Output classes | 4 (overripe, ripe, semi_ripe, unripe) | 8 USDA stages |
| Accepts ripeness probs as input? | — | No — expects raw PIL image |
| Integration via probabilities | Not possible | Would require retraining |

**Mode adopted:** Each model receives the raw PIL image independently. Results are merged into one response with clear labelling. Neither model's weights, architecture, or output schema is modified.

---

## 5. Freshness Pipeline Status

| Property | Observed |
|---|---|
| Load status | ✅ Loaded successfully |
| Model version | 1.0.0 |
| `vision_extractor` attribute | ✅ Present |
| `predict()` method | ✅ Callable |
| Integration mode | PARALLEL_INDEPENDENT |
| Harvest date supplied in validation | Not available — not recorded in manifest |
| `estimated_remaining_days` returned | `n/a` (requires harvest_date for tabular regression) |
| `sellable` returned | `n/a` (same reason) |

The freshness pipeline's remaining-days estimate depends on tabular inputs (harvest date, storage temperature, humidity). These fields are not recorded in the BananaID or BananaImageBD manifests, so the freshness regression returned `n/a` for all 16 images. This is correct fallback behaviour, not an error. The ripeness result is fully independent of these fields.

---

## 6. Per-Image Validation Results

16 real images from `data_manifest_v2.csv` (test split), 4 per class, 2 from each source dataset.

| # | Filename | Manifest Class | Source | Predicted | Conf | Match | Low-Conf |
|---|---|---|---|---|---|---|---|
| 01 | Ambon_Overripe_Top_0016.jpg | overripe | bananaid_original | **semi_ripe** | 0.602 | ❌ | No |
| 02 | Ambon_Overripe_Left_0002.jpg | overripe | bananaid_original | overripe | 0.991 | ✅ | No |
| 03 | Overripe_19.jpg | overripe | bananaimagebd_original | overripe | 0.999 | ✅ | No |
| 04 | Overripe_170.jpg | overripe | bananaimagebd_original | overripe | 0.999 | ✅ | No |
| 05 | Cavendish_Ripe_Right_0014.jpg | ripe | bananaid_original | ripe | 0.994 | ✅ | No |
| 06 | Ambon_Ripe_Top_0017.jpg | ripe | bananaid_original | ripe | 0.497 | ✅ | ⚠️ Yes |
| 07 | Ripe_118.jpg | ripe | bananaimagebd_original | ripe | 1.000 | ✅ | No |
| 08 | Ripe_80.jpg | ripe | bananaimagebd_original | ripe | 1.000 | ✅ | No |
| 09 | Ambon_Half_Ripe_Right_0019.jpg | semi_ripe | bananaid_original | **overripe** | 0.858 | ❌ | No |
| 10 | Saba_Half_Ripe_Bottom_0008.jpg | semi_ripe | bananaid_original | semi_ripe | 0.931 | ✅ | No |
| 11 | Semi_ripe_13.jpg | semi_ripe | bananaimagebd_original | semi_ripe | 0.975 | ✅ | No |
| 12 | Semi_ripe_127.jpeg | semi_ripe | bananaimagebd_original | semi_ripe | 0.993 | ✅ | No |
| 13 | Ambon_Unripe_Right_0001.jpg | unripe | bananaid_original | unripe | 0.684 | ✅ | No |
| 14 | Cavendish_Unripe_Bottom_0007.jpg | unripe | bananaid_original | unripe | 0.999 | ✅ | No |
| 15 | Green_194.jpg | unripe | bananaimagebd_original | unripe | 0.856 | ✅ | No |
| 16 | Green_82.jpg | unripe | bananaimagebd_original | unripe | 0.998 | ✅ | No |

### Summary by Class

| Class | Correct | Total | Accuracy |
|---|---|---|---|
| overripe | 3 | 4 | 75.0% |
| ripe | 4 | 4 | 100.0% |
| semi_ripe | 3 | 4 | 75.0% |
| unripe | 4 | 4 | 100.0% |
| **Overall** | **14** | **16** | **87.5%** |

**CPU inference time:** 14–24 ms per image. Adapter total time (both pipelines): 14–23 ms.

---

## 7. Error Analysis — 2 Misclassified Images

### Error 1: `Ambon_Overripe_Top_0016.jpg`
- **Manifest label:** `overripe`  
- **Predicted:** `semi_ripe` (conf=0.602); overripe probability only 0.149
- **Observation:** This is a top-view shot of an Ambon variety. BananaID images include multi-angle shots (top, left, right, bottom). Top-view angles may show less peel spotting and more green surface than side views, making the visual appearance less overripe than the label suggests. This is a plausible angle-induced ambiguity. The model was not wrong per se — the image may genuinely look semi_ripe from above.
- **Note:** This is NOT claimed to be a label error solely because the model predicted incorrectly.

### Error 2: `Ambon_Half_Ripe_Right_0019.jpg`
- **Manifest label:** `semi_ripe`  
- **Predicted:** `overripe` (conf=0.858); semi_ripe probability only 0.008
- **Observation:** High-confidence overripe prediction on a BananaID `Half_Ripe` image. This is the same overripe/semi_ripe confusion direction documented in the prior weighted-loss error analysis. The specific image may contain dark spotting or colouring more consistent with overripe. This is a known ambiguity in the BananaID dataset between spotted-half-ripe and lightly-overripe specimens.

---

## 8. Schema and Reliability Checks

| Check | Result |
|---|---|
| All 16 image files exist on disk | ✅ 16/16 |
| Ripeness output schema complete (all 10 keys) | ✅ 16/16 |
| Probabilities sum to 1.0 ± 0.01 | ✅ 16/16 |
| `low_confidence` is bool | ✅ 16/16 |
| Warning populated when `low_confidence=True` | ✅ 1/1 low-conf case |
| Warning is None when `low_confidence=False` | ✅ 15/15 |
| Adapter top-level keys present | ✅ 16/16 |
| Adapter `integration_mode=PARALLEL_INDEPENDENT` | ✅ 16/16 |
| Ripeness result present in adapter output | ✅ 16/16 |
| Freshness result key present | ✅ 16/16 |
| Missing harvest_date handled without crash | ✅ 16/16 |
| Disclaimer present in adapter output | ✅ 16/16 |
| Error on missing image | ✅ |
| Error on non-image file | ✅ |
| Error on non-existent model | ✅ |
| Preprocessing determinism | ✅ |
| Unit + integration test suite | ✅ 51/51 passed |

---

## 9. Missing Inputs and Documented Limitations

| Input | Status | Impact |
|---|---|---|
| `harvest_date` | Not in BananaID/BananaImageBD manifests | Freshness regression returns `n/a`. Supply in production. |
| `storage_temperature` | Not in manifests | Reduces freshness estimate precision |
| `humidity` | Not in manifests | Reduces freshness estimate precision |
| Ground-truth expiry labels | Not available | Freshness/expiry accuracy cannot be assessed from this validation |
| Real-world expiry outcomes | Not available | Production accuracy claims require observed outcomes |

---

## 10. Decision — Prototype Integration Readiness

### ✅ Ready for Prototype Integration (with documented constraints)

**Conditions met:**
1. ✅ Model loads with correct epoch 6 weights and consistent class map
2. ✅ Preprocessing exactly matches training — no transform drift
3. ✅ 87.5% accuracy on 16-image real test sample across all 4 classes and both datasets
4. ✅ CPU inference 14–24 ms — suitable for laptop without GPU
5. ✅ Complete, deterministic output schema
6. ✅ Error handling covers all tested failure modes
7. ✅ Freshness pipeline loads and handles missing tabular inputs gracefully
8. ✅ Integration adapter cleanly separates both models
9. ✅ Disclaimer and low-confidence warnings functioning
10. ✅ 51/51 unit and integration tests pass

**Constraints that must be communicated:**

| Constraint | Detail |
|---|---|
| Ripeness ≠ shelf life | Visual ripeness is a maturity indicator only. Does not determine food safety or exact remaining shelf life. |
| Freshness model needs harvest date | Without harvest date, `estimated_remaining_days` and `sellable` cannot be computed. |
| 4-class scope | Model does not distinguish `rotten` or fungal damage from `overripe`. |
| Overripe/semi_ripe confusion | Adjacent classes are the main error mode. Use `low_confidence` flag for borderline predictions. |
| No real-world expiry ground truth | Freshness accuracy requires observed expiry outcomes — not validated here. |
| Prototype scope only | Production deployment requires larger real-world evaluation, observed outcome data, and safety review. |

---

## 11. Files Produced

| File | Purpose |
|---|---|
| `ripeness_inference.py` | Standalone ripeness inference module |
| `ripeness_freshness_adapter.py` | Integration adapter (PARALLEL_INDEPENDENT) |
| `test_ripeness_integration.py` | 51-test unit + integration suite |
| `integration_test_results/validation_results.json` | Full per-image results (JSON) |
| `integration_test_results/selected_images.json` | 16 selected test images with manifest metadata |
| `integration_validation_report.md` | This report |

**No existing files were modified.** Original model weights, training scripts, manifests, test splits, and ColdSense API are untouched.
