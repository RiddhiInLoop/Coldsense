# Cold Storage Expiry AI Dataset & Pipeline Audit Report

**Date of Audit**: October 2, 2026  
**Pipeline Status**: PROCESSED & VERIFIED (Zero Leakage)  
**Artifact Directory**: `data/processed/`  
**Preprocessor State**: `data/processed/preprocessor_state.json`  

---

## 1. Executive Summary & Dataset Integrity

This report documents the statistical properties, missingness profiles, outlier handling, and leakage-prevention guarantees for the Expiry Model training dataset.

- **Total Longitudinal Observations**: 995 records
- **Total Unique Cold Storage Batches**: 150 batches
- **Primary Target (Regression)**: `remaining_shelf_life_days` ($\mu = 22.21$, $\sigma = 24.95$, Range: $[0.0, 88.5]$ days)
- **Secondary Target (Classification)**: `sellable` (711 Sellable [71.46%] vs 284 Unsellable [28.54%])
- **Multimodal Visual Inputs**: 82% batches with MobileNetV3 visual features; 18% with missing-photo zero-imputation.

---

## 2. Leakage-Free Partitioning Audit

To avoid longitudinal autocorrelation leakage where the same physical produce lot is evaluated across splits:
- All observations for any single `batch_id` are isolated strictly within **one split**.

| Partition | Record Count | Percentage | Unique Batches | Specimen/Batch Leakage Overlap |
|---|---|---|---|---|
| **Train Set** | 719 | 72.3% | 105 | **0 (Zero)** |
| **Validation Set** | 139 | 14.0% | 22 | **0 (Zero)** |
| **Test Set** | 137 | 13.8% | 23 | **0 (Zero)** |
| **Total** | **995** | **100.0%** | **150** | **Zero Overlap Verified** |

---

## 3. Commodity Category Distribution

| Commodity Category | Record Count | Percentage of Dataset | Baseline Typical Shelf Life |
|---|---|---|---|
| **`banana`** | 318 | 32.0% | 24.0 days |
| **`apple`** | 280 | 28.1% | 90.0 days |
| **`avocado`** | 163 | 16.4% | 21.0 days |
| **`tomato`** | 128 | 12.9% | 18.0 days |
| **`leafy_greens`** | 106 | 10.7% | 12.0 days |

---

## 4. Missingness & Imputation Strategy

| Feature | Raw Missing Count (%) | Imputation Strategy Applied | Indicator Feature Created |
|---|---|---|---|
| `temperature_c` | 28 (2.81%) | Category-conditional median (learned on Train) | `is_missing_temperature` |
| `humidity_pct` | 24 (2.41%) | Category-conditional median (learned on Train) | `is_missing_humidity` |
| `manufacturing_date` | 168 (16.88%) | Retained as NaN (harvest date is primary anchor) | `is_missing_mfg_date` |
| `storage_zone` | 48 (4.82%) | Imputed with `"UNKNOWN_ZONE"` category | `is_missing_storage_zone` |
| `has_photo` (Photo omitted) | 184 (18.5%) | 32-d zero vector + uniform stage probabilities | `has_photo` (binary flag) |

---

## 5. Outlier Detection & Winsorization Clamping

Features were clamped to bounds computed from the 1st and 99th percentiles of the training partition:

| Feature Name | P1 Clamping Bound | P99 Clamping Bound | Scaling Center (Median) | Scaling Scale (IQR) |
|---|---|---|---|---|
| `batch_age_days` | 1.00 | 29.82 | 11.00 | 12.00 |
| `temperature_c` | 0.69 | 16.83 | 8.00 | 10.07 |
| `humidity_pct` | 78.20 | 97.90 | 89.30 | 6.35 |
| `typical_shelf_life_days` | 12.00 | 90.00 | 24.00 | 69.00 |
| `historical_category_mean` | 12.00 | 90.00 | 24.00 | 69.00 |
| `historical_category_std` | 2.00 | 10.00 | 3.50 | 7.00 |
| `supplier_reliability_score` | 0.75 | 0.95 | 0.88 | 0.08 |

---

## 6. Engineered Features Summary

1. `temp_deviation_c`: Deviation from commodity optimal cold storage setpoint (T - T_opt).
2. `kinetic_acceleration_factor`: Exponential Arrhenius biological rate factor (2.0 ^ (Delta_T / 10)).
3. `age_to_shelf_life_ratio`: Normalized produce aging velocity (batch_age_days / typical_shelf_life).
4. `low_humidity_stress`: Binary alert flag triggered when RH < 80.0%.
5. One-Hot Encoded Storage Zones & Commodity Categories.

---

## 7. Model Readiness Confirmation

- All features are formatted as numerical / one-hot encoded tensors with zero unhandled nulls.
- The preprocessor state is exported to `data/processed/preprocessor_state.json`.
- The dataset is **fully prepared and certified for Expiry Model training**.
