# AI-Powered Smart Cold Storage Inventory & Expiry Management System
# Sub-Module: Expiry AI Model — Pipeline Architecture & Technical Design Specification

**Document Version**: 1.0.0  
**Status**: APPROVED ARCHITECTURAL SPECIFICATION  
**Author / Team**: Expiry AI Model Team  
**Workspace**: `d:\MRUDULA\Projects\AI mini project`  
**Companion Audit**: [`DATASET_AUDIT.md`](file:///d:/MRUDULA/Projects/AI%20mini%20project/DATASET_AUDIT.md)

---

## 1. Problem Formulation & System Requirements

In a smart cold storage facility, relying on static manufacturer calendar dates is fundamentally flawed:
1. Agricultural produce (e.g., bananas, apples, avocados) arrives with **unknown or unverified biological age** post-harvest.
2. Cold room temperature/humidity fluctuations accelerate or retard biological senescence.
3. Premature discard causes catastrophic inventory loss, while undetected rotting contaminates entire storage chambers.

### 1.1 Core Business Objectives
- **Dynamic Remaining Shelf Life (RSL)**: Estimate the remaining days until the product transitions into an unmarketable/senescent state ($RSL \in [0, \infty)$ days).
- **Expiry Window Estimation**: Output a bounded probabilistic date window $[\text{Expiry}_{\min}, \text{Expiry}_{\max}]$ (e.g., 10th and 90th percentiles) rather than a fragile single point estimate.
- **Sellability Classification**: Predict a binary decision $\hat{y}_{\text{sellable}} \in \{0, 1\}$ (0 = expired/damaged/unmarketable, 1 = sellable) with an associated calibration confidence score.
- **Missing Modality Resilience**: The system must gracefully produce predictions whether all inputs are available or when optional fields (e.g., photo, harvest date, IoT chamber sensor) are missing.
- **CPU-Optimized Execution**: Cold storage edge controllers and local server gateways require inference on standard commodity CPUs with $< 50\text{ ms}$ latency per item.

> [!CAUTION]
> **Ground Rule Established in Dataset Audit**:
> Image features (e.g., "ripeness stage 5" or "yellow with green tips") MUST NOT be hard-mapped to a static number of days. Visual appearance reflects physiological state, but actual remaining shelf life depends heavily on cold chain storage kinetics ($Q_{10}$ temperature acceleration). The model architecture must fuse visual stage features with environmental storage parameters and batch metadata.

---

## 2. Hybrid Multimodal Architecture

The pipeline uses a **two-tier decoupled multimodal architecture**:

```mermaid
flowchart TD
    subgraph Inputs ["1. System Inputs"]
        IMG["Optional Product Photo (RGB Image)"]
        META["Batch Metadata:\n• Product Category\n• Harvest / Mfg Date\n• Supplier\n• Historical Batch Shelf-Life"]
        ENV["Storage Environment Telemetry:\n• Rolling Avg Temp (°C)\n• Relative Humidity (% RH)\n• Storage Condition Profile"]
    end

    subgraph Tier1 ["2. Tier 1: Lightweight Visual Feature Extractor (CPU)"]
        PRE["Image Preprocessing:\nResize 224x224, Normalization"]
        BACKBONE["MobileNetV3-Small Backbone\n(ImageNet Pre-trained / Produce Fine-Tuned)"]
        GAP["Global Avg Pool (576-d) -> Linear Projection (32-d)"]
        CLF_HEAD["Ripeness & Defect Head:\n• 8-Stage Ripeness Probabilities (USDA Scale)\n• Defect Risk Score (Bruise, Crown Rot)"]
        FALLBACK["Zero-Vector Imputation + 'has_photo=0' Flag"]
    end

    subgraph Tier2 ["3. Tier 2: Multimodal Expiry & Sellability Engine"]
        FUSION["Feature Engineering & Concatenation Layer:\nTabular Features + IoT Features + Visual Embeddings"]
        
        subgraph Models ["Ensemble / GBDT Core (LightGBM / XGBoost)"]
            REG_MED["Quantile Regressor (α=0.50): Median RSL (Days)"]
            REG_LOW["Quantile Regressor (α=0.10): Min RSL (Days)"]
            REG_HIGH["Quantile Regressor (α=0.90): Max RSL (Days)"]
            CLF_SELL["Calibrated Binary Classifier: Sellability Probability"]
        end
    end

    subgraph Outputs ["4. System Outputs"]
        OUT_RSL["Estimated RSL: X.X Days"]
        OUT_WIN["Expiry Window: [Date_Min, Date_Max]"]
        OUT_SELL["Sellable Status: TRUE / FALSE"]
        OUT_CONF["Prediction Confidence: XX.X%"]
    end

    IMG -->|Photo Present| PRE --> BACKBONE --> GAP --> CLF_HEAD --> FUSION
    IMG -->|Photo Missing| FALLBACK --> FUSION
    META --> FUSION
    ENV --> FUSION

    FUSION --> REG_MED --> OUT_RSL
    FUSION --> REG_LOW --> OUT_WIN
    FUSION --> REG_HIGH --> OUT_WIN
    FUSION --> CLF_SELL --> OUT_SELL
    CLF_SELL --> OUT_CONF
```

---

## 3. Tier 1: Visual Perception Sub-Pipeline

### 3.1 Model Selection for CPU Vision
Deep transformers (ViT, Swin) or heavy ConvNets (ResNet50) require significant GPU acceleration and add 100–300 ms latency on CPU. For lightweight edge and cold storage gateway deployment:
- **Selected Backbone**: **MobileNetV3-Small** (quantized to INT8 or ONNX FP32).
  - Parameter count: $\sim 2.5\text{M}$ parameters.
  - Image size: $224 \times 224 \times 3$.
  - CPU Inference time: $12 - 18\text{ ms}$ on standard Intel Core i5 / AMD Ryzen.
- **Output Representations**:
  1. `visual_embedding`: Compact 32-dimensional dense embedding (projected from 576-d Global Average Pooling).
  2. `ripeness_stage_probs`: 8-dimensional softmax distribution corresponding to the USDA Von Loesecke 8-stage scale defined in `configs/banana_ripeness_scale.yaml` (Stage 1 All Green to Stage 8 Senescent/Spoiled).
  3. `visual_defect_score`: Scalar $[0.0, 1.0]$ representing probability of active mechanical bruising, chilling injury, or crown rot.

### 3.2 Handling Missing / Optional Photos
When an operator registers a batch without an image:
- `has_photo` flag is set to `0` (vs `1` when present).
- `visual_embedding` is set to a constant zero vector $\mathbf{0}_{32}$.
- `ripeness_stage_probs` is set to uniform distribution $[0.125, \dots, 0.125]$ or prior historical distribution.
- `visual_defect_score` is imputed as `0.0`.
- Decision trees natively leverage the `has_photo` indicator to split and branch accordingly.

---

## 4. Tier 2: Model Comparison & Selection for Expiry Prediction

Based on our dataset audit:
- The initial external dataset (`saeraj`) contains **96 images** across 12 specimens.
- The consumer tracker dataset contains **500 rows**.
- The cold storage dataset is in pre-collection / early-collection phase ($N < 2,000$ records expected initially).

### 4.1 Comparative Matrix

| Evaluation Dimension | 1. Random Forest | 2. XGBoost / LightGBM (Selected) | 3. Small Neural Network (MLP) |
|---|---|---|---|
| **Performance on Small $N$ ($100 \le N \le 2,000$)** | ⭐⭐⭐⭐⭐ High. Hard to overfit, robust bagging. | ⭐⭐⭐⭐⭐ Exceptional. Fast convergence, strong regularization (`reg_alpha`, `reg_lambda`). | ⭐⭐ Poor. High tendency to memorize small samples and noise. |
| **Native Missing Value Handling** | ⭐⭐⭐ Requires explicit imputation (median/mode) or surrogate splits. | ⭐⭐⭐⭐⭐ Outstanding. Natively branches missing features during split finding without imputation. | ⭐ Requires careful input masking or imputation pipelines. |
| **Uncertainty / Expiry Window** | ⭐⭐⭐ Possible via leaf variance or quantile regression forests, but memory-heavy. | ⭐⭐⭐⭐⭐ Native Quantile Loss (`objective='quantile'`) produces sharp, calibrated $\alpha$-intervals. | ⭐⭐⭐ Requires Monte Carlo Dropout or Deep Ensembles (computationally slow). |
| **CPU Inference Latency** | ⭐⭐⭐ $15 - 35\text{ ms}$ (depends on tree depth & count). | ⭐⭐⭐⭐⭐ **$< 2\text{ ms}$** (compiled C++ tree traversal). | ⭐⭐⭐ $5 - 12\text{ ms}$. |
| **Model Disk Size** | ⭐⭐ $10 - 50\text{ MB}$ (deep unpruned trees). | ⭐⭐⭐⭐⭐ **$< 1 - 3\text{ MB}$** (highly compact tree structures). | ⭐⭐⭐ $3 - 10\text{ MB}$. |
| **Interpretability / Feature Importance** | ⭐⭐⭐⭐ Good (Gini/Permutation importance). | ⭐⭐⭐⭐⭐ Outstanding (TreeSHAP provides exact per-batch explanation). | ⭐ Poor (requires Grad-CAM / Integrated Gradients). |

### 4.2 Architectural Decision
**Selected Approach**: **LightGBM (with XGBoost as drop-in interchangeable engine)**.
- **Why over Small Neural Net?** At small-to-medium dataset sizes, gradient boosted trees consistently outperform neural nets on tabular/mixed features, require zero feature scaling, handle missing dates or sensors out of the box, and train in seconds on CPU.
- **Why over Random Forest?** LightGBM natively implements **Quantile Regression** ($L_\alpha$ pinball loss) for estimating bounded expiry windows ($\alpha = 0.10, 0.50, 0.90$) within a single ultra-compact file ($< 2\text{ MB}$), running in $< 2\text{ ms}$ per sample.

---

## 5. Input Feature Schema

The feature vector $\mathbf{x}$ fed into the Tier-2 model consists of **5 distinct feature groups**:

```
Feature Vector = [ Category (Cat) | Chronological (Num) | Historical (Num) | Environmental (Num) | Visual (Dense) | Indicators (Binary) ]
```

### 5.1 Tabular & Environmental Schema
| Feature Name | Data Type | Permissible Range / Enum | Description | Missing Imputation Strategy |
|---|---|---|---|---|
| `product_category` | Categorical (String / Int) | `["banana", "apple", "mango", "citrus", "leafy_greens"]` | High-level commodity category | Mandatory (Fail if missing) |
| `product_variety` | Categorical (String / Int) | `["cavendish", "robusta", "red_dacca", "unknown"]` | Sub-cultivar | Default to `"unknown"` |
| `supplier_id` | Categorical (String / Int) | Supplier registry code | Source farm/wholesaler ID | Default to `"unknown_supplier"` |
| `days_since_harvest` | Float (Days) | $[0.0, 60.0]$ | $\text{Observation Date} - \text{Harvest Date}$ | If missing: compute from `days_since_mfg` or LightGBM native NaN |
| `days_since_mfg` | Float (Days) | $[0.0, 60.0]$ | $\text{Observation Date} - \text{Mfg/Pack Date}$ | If missing: LightGBM native NaN |
| `days_in_storage` | Float (Days) | $[0.0, 60.0]$ | Current duration inside cold facility | Mandatory (Calculated from intake timestamp) |
| `historical_shelf_life_days`| Float (Days) | $[3.0, 60.0]$ | Baseline expected shelf life for this category under standard cold conditions | Lookup default from commodity registry |
| `supplier_quality_score` | Float (Normalized) | $[0.0, 1.0]$ | Historical reliability rating of the supplier | Default: `0.50` (Neutral) |
| `storage_temperature_c` | Float (°C) | $[-5.0, 35.0]$ | 24-hour rolling average temperature of chamber | Default to chamber setpoint ($13.5^\circ\text{C}$ for bananas) |
| `temp_deviation_from_target`| Float (°C) | $[-10.0, 15.0]$ | $|\text{storage\_temp} - \text{target\_temp}|$ | Derived feature: zero if temp unknown |
| `relative_humidity_percent` | Float (%) | $[20.0, 100.0]$ | 24-hour rolling average humidity | Default to chamber setpoint ($90\%$ for bananas) |
| `ethylene_detected` | Binary (0 / 1) | $\{0, 1\}$ | Ethylene sensor alert threshold exceeded | Default to `0` |
| `thermal_acceleration_factor`| Float | $[0.5, 8.0]$ | Postharvest kinetic factor: $Q_{10}^{(T - 13.5)/10}$ ($Q_{10} \approx 2.0$) | Derived from temperature |

### 5.2 Visual Features (from Tier-1 Model)
| Feature Name | Data Type | Dimensions | Description | If Photo is Missing |
|---|---|---|---|---|
| `has_photo` | Binary (0 / 1) | 1 | Flag indicating whether photo was provided | Set to `0` |
| `vis_stage_prob_1` to `8` | Float ($[0, 1]$) | 8 | Softmax probabilities across USDA Stages 1–8 | Uniform $[0.125, \dots, 0.125]$ |
| `vis_dominant_stage` | Integer | $[1, 8]$ | $\text{argmax}(\text{vis\_stage\_probs})$ | Impute with stage estimated from `days_since_harvest` |
| `vis_defect_score` | Float ($[0, 1]$) | 1 | Estimated visual blemish / decay score | Set to `0.0` |
| `vis_embedding_0` to `31` | Float | 32 | Dense latent visual representation | All zeros $\mathbf{0}_{32}$ |

---

## 6. Target Schema & Prediction Outputs

The model produces a structured inference payload for every batch or item queried:

```json
{
  "batch_id": "BATCH-2026-10-02-001",
  "product_category": "banana",
  "prediction_timestamp": "2026-10-02T19:53:15Z",
  "remaining_shelf_life": {
    "estimated_days": 14.2,
    "confidence_interval_90": {
      "min_days": 11.8,
      "max_days": 16.5
    },
    "expiry_date_window": {
      "earliest": "2026-10-14",
      "expected": "2026-10-16",
      "latest": "2026-10-19"
    }
  },
  "sellability": {
    "is_sellable": true,
    "probability": 0.942,
    "classification_threshold": 0.50,
    "action_recommendation": "STANDARD_STORAGE"
  },
  "diagnostics": {
    "has_visual_input": true,
    "dominant_ripeness_stage": 2,
    "dominant_stage_label": "G2_GREEN_TRACE_YELLOW",
    "environmental_risk_factor": "NORMAL",
    "fefo_priority_rank": 42
  }
}
```

### 6.1 Formal Target Definitions
1. **Continuous Target: `remaining_shelf_life_days` ($y_{\text{rsl}}$)**
   - Float $\ge 0.0$.
   - Defined as: $\text{Date of Terminal Senescence (Stage 8 / Unmarketable)} - \text{Observation Date}$.
2. **Binary Target: `is_sellable` ($y_{\text{sellable}}$)**
   - Binary integer $\{0, 1\}$.
   - Defined by commercial marketability standards:
     $$y_{\text{sellable}} = \begin{cases} 1 & \text{if USDA Stage } \le 7 \text{ and defect coverage } < 20\% \\ 0 & \text{if USDA Stage } = 8 \text{ or severe rot/chilling injury} \end{cases}$$
3. **Probabilistic Window: $[\hat{y}_{10}, \hat{y}_{90}]$**
   - Derived using multi-quantile loss:
     $$\mathcal{L}_{\alpha}(y, \hat{y}) = \max(\alpha (y - \hat{y}), (1 - \alpha)(\hat{y} - y))$$
     trained at $\alpha = 0.10, 0.50, 0.90$.

---

## 7. Training Pipeline Design

To prevent the data leakage issues identified in our audit, the training pipeline enforces **specimen-isolated and batch-isolated partitioning**:

```mermaid
flowchart TD
    RAW["Raw Multimodal Observations (Images + Metadata + Sensors)"]
    
    subgraph Split ["Specimen-Isolated Group Partitioning"]
        SPLIT_LOGIC["GroupKFold / GroupShuffleSplit by specimen_id / batch_id\n(NO individual row shuffling!)"]
        TRAIN_SET["Train Set (70% Specimens)"]
        VAL_SET["Validation Set (15% Specimens)"]
        TEST_SET["Holdout Test Set (15% Specimens)"]
    end

    subgraph Augment ["Modality Dropout Augmentation (Training Time)"]
        MOD_DROP["Randomly drop image inputs for 20% of training samples\n(Simulates missing photos during real-world inference)"]
    end

    subgraph TrainTier1 ["Tier 1 Training: Vision Backbone"]
        V_OPT["MobileNetV3-Small Fine-Tuning:\nCross-Entropy Loss on 8 USDA Ripeness Stages\n+ BCE Loss on Defect Detection"]
    end

    subgraph TrainTier2 ["Tier 2 Training: LightGBM Multimodal Ensemble"]
        EXTRACT["Extract Visual Embeddings & Stage Probabilities"]
        LGBM_Q["Train 3 Quantile Regressors:\n• LightGBM α=0.10\n• LightGBM α=0.50 (Median RSL)\n• LightGBM α=0.90"]
        LGBM_C["Train Calibrated Binary Classifier:\n• LightGBM (objective='binary', metric='binary_logloss')\n• Platt Scaling / Isotonic Calibration on Validation Set"]
    end

    RAW --> SPLIT_LOGIC
    SPLIT_LOGIC --> TRAIN_SET
    SPLIT_LOGIC --> VAL_SET
    SPLIT_LOGIC --> TEST_SET

    TRAIN_SET --> MOD_DROP --> TrainTier1
    TrainTier1 --> EXTRACT
    TRAIN_SET --> EXTRACT
    EXTRACT --> LGBM_Q
    EXTRACT --> LGBM_C
```

### 7.1 Key Training Protocols
1. **Modality Dropout (Critical for Multimodal Robustness)**:
   - During Tier-2 training, randomly replace visual features with zero-vectors and set `has_photo = 0` for $20\%$ of training samples. This guarantees the tree model does not become overly reliant on photos when metadata alone is available.
2. **Specimen-Grouped Cross-Validation**:
   - 5-fold cross-validation grouped strictly on `specimen_id` (or `batch_id`). Zero specimens are shared between folds.
3. **Probability Calibration**:
   - The sellability classifier output is calibrated using Isotonic Regression or Platt scaling on the validation split to ensure raw scores represent true probabilities of commercial acceptance.

---

## 8. Inference Pipeline Design

```mermaid
sequenceDiagram
    autonumber
    actor Client as Warehouse Edge App / API Client
    participant API as FastAPI Ingestion Gateway
    participant FE as Tier 1: Vision Worker (MobileNetV3)
    participant PP as Multimodal Feature Assembler
    participant ML as Tier 2: LightGBM Core
    participant FEFO as Inventory & Dispatch Rules Engine

    Client->>API: POST /api/v1/expiry/predict (JSON Metadata + Optional Photo)
    
    alt Photo Provided
        API->>FE: Forward Image Buffer
        FE->>FE: Preprocess (224x224) -> MobileNetV3 Inference
        FE-->>PP: [visual_embedding (32d), stage_probs (8d), defect_score]
    else Photo Omitted
        API->>PP: Pass has_photo=0 (Zero Vectors)
    end

    API->>PP: Pass Batch Dates, Category, Supplier & Sensor Telemetry
    PP->>PP: Compute Kinetic Factors: days_elapsed, Q10 acceleration
    PP->>ML: Assembled Vector x (48 features)

    par Quantile Regressors
        ML->>ML: Predict RSL Lower Bound (α=0.10)
        ML->>ML: Predict RSL Median (α=0.50)
        ML->>ML: Predict RSL Upper Bound (α=0.90)
    and Sellability Classifier
        ML->>ML: Predict is_sellable Probability
    end

    ML-->>FEFO: Raw Predictions (RSL, Window, Sellability Score)
    FEFO->>FEFO: Compute Earliest/Latest Calendar Dates + FEFO Dispatch Priority
    FEFO-->>API: Structured Response Payload
    API-->>Client: 200 OK (JSON Result < 25 ms)
```

### 8.1 Performance Budget (CPU Only)
| Step | Method | Target Latency (CPU) |
|---|---|---|
| Image Decode & Normalization | Pillow + NumPy (SIMD) | $4 - 6\text{ ms}$ |
| Vision Forward Pass | MobileNetV3-Small (ONNX Runtime FP32/INT8) | $12 - 18\text{ ms}$ |
| Feature Assembly & Imputation | Vectorized NumPy / Dict lookup | $< 1\text{ ms}$ |
| LightGBM Multi-Head Inference | C-API Tree Traversal (4 heads) | $1 - 2\text{ ms}$ |
| Date Calculations & Response Format | Python Native `datetime` + Pydantic | $< 1\text{ ms}$ |
| **Total End-to-End Latency** | | **$< 28\text{ ms}$** (Well within $50\text{ ms}$ SLA) |

---

## 9. Evaluation Metrics & Validation Strategy

The pipeline requires distinct evaluation metrics tailored to regression, classification, and inventory operations:

### 9.1 Remaining Shelf Life (Regression) Metrics
- **Mean Absolute Error (MAE)**:
  $$\text{MAE} = \frac{1}{N} \sum_{i=1}^N |y_i - \hat{y}_i| \quad (\text{Target: } \le 1.5\text{ days for bananas})$$
- **Root Mean Squared Error (RMSE)**: Penalizes severe expiry overestimations.
- **Pinball Loss / Quantile Loss ($\mathcal{L}_{0.10}, \mathcal{L}_{0.90}$)**: Assesses calibration of the upper and lower expiry boundaries.
- **Prediction Interval Coverage Probability (PICP)**:
  $$\text{PICP} = \frac{1}{N} \sum_{i=1}^N \mathbb{I}(y_i \in [\hat{y}_{10, i}, \hat{y}_{90, i}]) \quad (\text{Target: } \ge 80\% \text{ coverage for 80% CI})$$

### 9.2 Sellability (Classification) Metrics
- **Area Under ROC Curve (ROC-AUC)**: Measures discrimination between sellable vs expired batches across thresholds.
- **Brier Score**: Measures probability calibration reliability:
  $$\text{BS} = \frac{1}{N} \sum_{i=1}^N (p_i - y_i)^2 \quad (\text{Target: } \le 0.08)$$
- **Recall on Unsellable/Expired Class ($y=0$)**: False negatives (declaring spoiled produce as "sellable") are far more costly to warehouse operations than false positives. Target Recall $\ge 95\%$.

### 9.3 Operational Inventory Metric: FEFO Spearman Rank Correlation
- **Spearman's $\rho$ on Batch Priority**:
  $$\rho = 1 - \frac{6 \sum d_i^2}{N(N^2 - 1)}$$
  Compares the predicted FEFO dispatch queue order against true biological expiration order. Target $\rho \ge 0.85$.

---

## 10. Model Serialization, Packaging & Directory Layout

To maintain production stability, versioning, and reproducibility, models are serialized in standardized, cross-platform formats:

### 10.1 Serialization Formats
1. **Vision Backbone**:
   - Format: **ONNX (Open Neural Network Exchange)** (`.onnx`), FP32 or dynamic INT8 quantization.
   - Benefit: Executable directly via `onnxruntime` on CPU without PyTorch overhead.
2. **Tabular GBDT Regressors & Classifiers**:
   - Format: **Native LightGBM Model File** (`.txt` / `.json`) or serialized with `joblib` / `treelite`.
   - Benefit: Instantaneous loading time, zero pickle version conflicts across Python updates.
3. **Preprocessors & Encoders**:
   - Format: Standard JSON configuration (`preprocessor_config.json`) defining category mappings, median fallback values, and scaling factors.

### 10.2 Recommended Repository Directory Layout

```
AI mini project/
├── DATASET_AUDIT.md                     # Dataset audit report
├── EXPIRY_MODEL_DESIGN.md               # This architectural specification
├── pyproject.toml / requirements.txt    # Project dependencies
├── configs/
│   ├── model_config.yaml                # Hyperparameters, quantile targets, thresholds
│   └── feature_schema.json              # Canonical schema definitions
├── data/
│   ├── raw/                             # Intake datasets (read-only)
│   └── processed/                       # Processed splits & extracted feature caches
├── models/
│   ├── vision_backbone.onnx             # Serialized Tier-1 ONNX vision model
│   ├── rsl_quantile_10.lgb              # Serialized LightGBM lower bound regressor
│   ├── rsl_quantile_50.lgb              # Serialized LightGBM median RSL regressor
│   ├── rsl_quantile_90.lgb              # Serialized LightGBM upper bound regressor
│   ├── sellability_classifier.lgb       # Serialized LightGBM sellability model
│   └── preprocessor.json                # Categorical mappings and fallback statistics
├── src/
│   ├── __init__.py
│   ├── api/                             # FastAPI endpoints for inference & WMS integration
│   │   ├── app.py
│   │   └── schemas.py                   # Pydantic request/response schemas
│   ├── features/                        # Multimodal feature engineering & extraction
│   │   ├── vision_extractor.py
│   │   ├── kinetic_features.py
│   │   └── preprocessor.py
│   ├── models/                          # Model wrappers & inference logic
│   │   ├── vision_model.py
│   │   ├── expiry_regressor.py
│   │   └── sellability_classifier.py
│   ├── pipeline/                        # End-to-end training & evaluation pipelines
│   │   ├── train_vision.py
│   │   ├── train_expiry.py
│   │   └── evaluate.py
│   └── utils/                           # Logging, metric calculation, IO helpers
└── tests/                               # Comprehensive unit & regression test suites
    ├── test_api.py
    ├── test_inference.py
    ├── test_leakage.py
    └── test_schema.py
```

---

## 11. Next Implementation Steps

With the architecture, schemas, and pipelines formally specified:
1. Initialize project dependency definitions (`requirements.txt` / `pyproject.toml`) focusing on CPU performance (`onnxruntime`, `lightgbm`, `scikit-learn`, `pillow`, `pydantic`, `fastapi`).
2. Implement canonical Pydantic schemas for feature inputs and inference payloads (`src/api/schemas.py`).
3. Construct the multimodal feature preprocessor (`src/features/`) capable of seamlessly handling missing photos and missing sensor fields.
4. Integrate the prototype model wrappers and offline validation suites.
