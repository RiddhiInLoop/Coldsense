# AI-Powered Smart Cold Storage Inventory & Expiry Management System
# Data Dictionary: Multimodal Expiry AI Dataset

**Document Version**: 1.0.0  
**Status**: APPROVED CANONICAL SPECIFICATION  
**Author**: Expiry AI Model Team  
**Dataset Path**: `data/synthetic/cold_storage_expiry_synthetic.csv` (Synthetic Prototype) & `data/processed/`  

---

## 1. Overview & Provenance Disclosure

This data dictionary formally defines all features, data types, allowable ranges, business semantics, missingness strategies, and system sources for the Expiry AI Model.

> [!IMPORTANT]
> **Data Separation & Provenance Protocol**:
> - Real external datasets (`saeraj/banana-image-dataset` and `prekshad2166/food-expiry-tracker`) are preserved under `data/real/`.
> - Because existing public datasets do not measure biological postharvest cold storage degradation kinetics, development and validation for remaining shelf life (RSL) and dynamic expiry are executed on a physiologically calibrated **Synthetic Prototype Dataset** (`data/synthetic/`).
> - Processed, scaled, and encoded model-ready features are placed in `data/processed/`.

---

## 2. Feature Dictionary

### 2.1 Identification Keys
| Feature Name | Data Type | Example Value | Source / Origin | Description | Missing Strategy |
|---|---|---|---|---|---|
| `observation_id` | String | `OBS-0012-03` | Inspection System | Unique record identifier for each monitoring inspection event. | Mandatory (None allowed) |
| `batch_id` | String | `BATCH-2026-0012` | WMS / ERP | Cold storage intake pallet/lot identifier grouping longitudinal observations. | Mandatory (Used for leakage prevention) |

---

### 2.2 PRODUCT Features
| Feature Name | Data Type | Example Value | Source / Origin | Description | Missing Strategy |
|---|---|---|---|---|---|
| `product_name` | String | `Cavendish Banana` | ERP Commodity Master | Commercial produce cultivar name. | Impute `"UNKNOWN"` |
| `product_category` | Categorical (Enum) | `banana`, `apple`, `avocado`, `tomato`, `leafy_greens` | ERP Commodity Master | High-level commodity category determining baseline respiration and $Q_{10}$ rate. | Mandatory |
| `supplier_name` | String | `GreenValley Farms` | Vendor Registry | Trading name of farm, grower cooperative, or wholesale supplier. | Impute `"UNKNOWN_SUPPLIER"` |
| `supplier_id` | Categorical (String) | `SUP-101` | Vendor Registry | Unique supplier identifier used for vendor-level performance indexing. | Impute `"UNKNOWN_SUPPLIER"` |

---

### 2.3 DATE & Chronological Features
| Feature Name | Data Type | Example Value | Source / Origin | Description | Missing Strategy |
|---|---|---|---|---|---|
| `harvest_date` | Date (ISO 8601) | `2026-08-14` | Intake Bill of Lading | Official date of harvest at origin farm. | Compute from `manufacturing_date` or median offset |
| `manufacturing_date` | Date (ISO 8601) | `2026-08-16` | Packhouse Label | Date of washing, packing, or grading (optional). | Impute NaN (encoded as missing indicator) |
| `observation_date` | Date (ISO 8601) | `2026-08-25` | Chamber Inspection Clock | Timestamp of current inspection or sensor telemetry logging. | Mandatory (Current inspection time) |
| `batch_age_days` | Float (Days) | `11.0` | Derived | Chronological elapsed days since harvest: $\text{observation\_date} - \text{harvest\_date}$. | Mandatory derived feature |

---

### 2.4 STORAGE & Environmental Features
| Feature Name | Data Type | Allowable Range | Source / Origin | Description | Missing Strategy |
|---|---|---|---|---|---|
| `temperature_c` | Float (°C) | $[-5.0, 35.0]$ | IoT Cold Chamber Probe | 24-hour rolling average chamber temperature. Key driver of Arrhenius $Q_{10}$ senescence rate. | Median imputation by `product_category` + indicator flag |
| `humidity_pct` | Float (% RH) | $[40.0, 100.0]$ | IoT Humidity Sensor | 24-hour rolling average chamber relative humidity. Low RH induces weight loss and browning. | Median imputation by `product_category` + indicator flag |
| `storage_zone` | Categorical (String) | `Zone_A_MainChamber`, `Zone_B_PreCooling`, etc. | Warehouse Floor Plan | Specific refrigerated room or zone where batch is located. | Impute `"UNKNOWN_ZONE"` |

---

### 2.5 HISTORICAL & Prior Baseline Features
| Feature Name | Data Type | Example Value | Source / Origin | Description | Missing Strategy |
|---|---|---|---|---|---|
| `typical_shelf_life_days` | Float (Days) | `24.0` | Postharvest Handbook | Standard commercial shelf life of the commodity under ideal cold storage conditions. | Category lookup table |
| `historical_category_mean` | Float (Days) | `24.0` | Facility Historical Database | Historical average observed longevity for this commodity category across past seasons. | Category lookup table |
| `historical_category_std` | Float (Days) | `3.5` | Facility Historical Database | Historical variance/standard deviation of longevity across past batches. | Category lookup table |
| `supplier_reliability_score` | Float | $[0.0, 1.0]$ | Supplier QA Scorecard | Historical ratio of batches meeting grade without premature decay. | Impute `0.80` (Neutral baseline) |

---

### 2.6 VISUAL Condition Features (from MobileNetV3 Tier 1)
| Feature Name | Data Type | Dimensions / Range | Source / Origin | Description | If Photo is Missing |
|---|---|---|---|---|---|
| `has_photo` | Binary (0 / 1) | $\{0, 1\}$ | Camera Inspection Ingestion | Flag indicating whether an inspection photo was uploaded for this batch. | Mandatory binary flag |
| `vis_predicted_stage` | Integer (1–8) | $[1, 8]$ | Tier 1 CNN Model | Most likely USDA ripeness stage predicted from visual appearance. | Impute `None` (or 0) |
| `vis_stage_prob_1` to `8` | Float | 8 features ($[0.0, 1.0]$) | Tier 1 Softmax Output | Probability distribution across USDA Stages 1 through 8. | Uniform prior $[0.125, \dots, 0.125]$ |
| `vis_defect_score` | Float | $[0.0, 1.0]$ | Tier 1 Defect Head | Estimated surface necrosis, bruising, chilling injury, or mold coverage risk. | Impute `0.0` |
| `vis_emb_0` to `vis_emb_31` | Float | 32 dense features | Tier 1 L2-Normalized Embedding | Compact latent representation capturing texture, curvature, and pigment distribution. | All zeros vector $\mathbf{0}_{32}$ |

---

### 2.7 TARGET Variables (Supervised Learning Objectives)
| Target Variable | Data Type | Allowable Range | Primary ML Task | Definition & Business Meaning |
|---|---|---|---|---|
| `remaining_shelf_life_days` | Float (Days) | $[0.0, \infty)$ | **Regression** (Quantile & Median) | Ground truth days remaining until produce transitions into unmarketable/rotten status ($RSL \le 0$). |
| `expiry_window_min_days` | Float (Days) | $[0.0, \infty)$ | **Quantile Regression** ($\alpha = 0.10$) | Conservative early expiration boundary (10th percentile). |
| `expiry_window_max_days` | Float (Days) | $[0.0, \infty)$ | **Quantile Regression** ($\alpha = 0.90$) | Optimistic late expiration boundary (90th percentile). |
| `sellable` | Binary (0 / 1) | $\{0, 1\}$ | **Binary Classification** | Commercial marketability decision ($1 = \text{Marketable}$, $0 = \text{Expired / Reject / Spoilage}$). |

---

## 3. Data Leakage Prevention Guarantees

In longitudinal cold storage tracking, multiple observations are recorded for the exact same produce batch over time ($t_1, t_2, \dots, t_k$).

> [!CAUTION]
> **Zero-Leakage Constraint**:
> - Train, Validation, and Test partitions must **never** be generated using random row shuffling (`train_test_split(df)`).
> - All observations belonging to a given `batch_id` must reside **exclusively in exactly one split**.
> - Splitting must be enforced using `GroupShuffleSplit` or `GroupKFold` grouped on `batch_id`.
