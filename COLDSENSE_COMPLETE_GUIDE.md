# ColdSense — Complete Technical Guide

> Everything about how this project works, how every file connects,
> how the models were trained, and what every function does.
> Written from actual source code — nothing invented.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Project Structure](#2-project-structure)
3. [The Two Tracks — What They Are](#3-the-two-tracks)
4. [Track A — Cold Storage AI](#4-track-a--cold-storage-ai)
   - 4.1 Dataset Generation
   - 4.2 Formulas Used
   - 4.3 Features (13)
   - 4.4 Training Code
   - 4.5 Hyperparameters
   - 4.6 Evaluation Metrics
5. [Track B — Banana Ripeness AI](#5-track-b--banana-ripeness-ai)
   - 5.1 Dataset
   - 5.2 Features (26)
   - 5.3 Training Code
   - 5.4 Hyperparameters
   - 5.5 Evaluation Metrics
6. [Inference Pipeline — How Prediction Works](#6-inference-pipeline)
   - 6.1 Track A Prediction (8 steps)
   - 6.2 Track B Prediction
7. [File-by-File Code Reference](#7-file-by-file-code-reference)
8. [API Reference](#8-api-reference)
9. [How Everything Connects](#9-how-everything-connects)
10. [How to Run](#10-how-to-run)
11. [Exact Model Metrics](#11-exact-model-metrics)
12. [Limitations & Honest Disclaimers](#12-limitations)

---

## 1. Project Overview

ColdSense is an AI-powered cold storage monitoring system. It predicts how
fresh a fruit batch is, how long it has left, and whether it is at risk of
spoiling — based on cold room sensor readings.

**Two completely independent AI tracks:**

| | Track A | Track B |
|---|---|---|
| Purpose | Freshness, shelf life, spoilage for 11 fruits | Banana ripeness stage |
| Data | Synthetic (simulation-generated) | Real (University of Bath) |
| Algorithm | HistGradientBoosting | Random Forest |
| Output | Freshness %, remaining days, spoilage risk | Ripeness stage 1–5 |
| Validation | On synthetic test data only | GroupKFold on 26,885 real observations |
| Status | PROTOTYPE — not real-world validated | Scientifically validated |

**These two tracks are never blended or combined. They are always returned
as separate labelled predictions.**

---

## 2. Project Structure

```
d:\Ai_project\
│
├── README.md                    ← quick start guide
├── COLDSENSE_COMPLETE_GUIDE.md  ← this file
├── requirements.txt             ← pip dependencies
├── .gitignore                   ← GitHub config
├── fruit_params.csv             ← per-fruit parameters (T_ref, L_ref, Q10, etc.)
│
├── src/                         ← INFERENCE CODE (what runs at prediction time)
│   ├── freshness_predictor.py   ← Track A main entry point
│   ├── predict_banana.py        ← Track B main entry point
│   ├── feature_engineering.py  ← builds 13-feature vector from sensor inputs
│   ├── validation.py            ← validates all inputs before prediction
│   ├── model_loader.py          ← loads and caches .joblib models
│   └── explanations.py          ← builds human-readable output strings
│
├── models/                      ← TRACK A TRAINED MODEL FILES
│   ├── freshness_regression/
│   │   ├── model.joblib         ← HistGB freshness model
│   │   ├── metadata.json        ← metrics, hyperparams, creation date
│   │   ├── feature_list.json    ← 13 feature names in order
│   │   └── training_ranges.json ← min/max per feature for input validation
│   ├── shelf_life_regression/   ← same structure
│   └── spoilage_classification/ ← same structure
│
├── banana_model/                ← TRACK B MODEL + TRAINING
│   ├── final_banana_model.joblib      ← trained Random Forest
│   ├── final_banana_features.json     ← 26 feature names
│   ├── final_banana_metadata.json     ← metrics, per-block results
│   ├── training_ranges.json           ← per-feature training min/max
│   ├── step1_banana.py                ← data exploration
│   └── step2_banana_model.py          ← training script
│
├── cold_storage_model/          ← TRACK A SIMULATION + TRAINING
│   ├── step4_simulate.py        ← synthetic data generator
│   ├── step4_ml.py              ← model training script
│   ├── step4_design.md          ← design decisions document
│   └── [various CSVs]           ← intermediate results
│
├── integration/                 ← FASTAPI BACKEND (the API layer)
│   ├── api.py                   ← FastAPI app with 4 endpoints
│   ├── orchestrator.py          ← decides which model to call
│   └── router.py                ← routing rules
│
├── dashboard/
│   └── index.html               ← full SPA frontend (vanilla JS + Chart.js)
│
├── tests/
│   ├── test_freshness_predictor.py
│   └── test_predict_banana.py
│
├── scripts/                     ← utility scripts
├── documentation/               ← additional docs + viva DOCX
└── reports_outputs/             ← charts, CSVs from training runs
```

---

## 3. The Two Tracks

### Why two tracks?

Track A covers 11 fruits using simulated cold-storage physics. Track B uses
a real sensor dataset for banana ripeness specifically. They answer different
questions and have different levels of scientific confidence.

**Track A answers:** "How fresh is this batch right now? How many days left?
Is it about to spoil?"

**Track B answers:** "What ripeness stage is this banana at? (1=unripe, 5=overripe)"

They share the same API (`/batch/monitor`) and are returned as separate
entries in the `predictions` array — each tagged with `source`, `basis`,
and `scope_note` so callers always know which model gave which answer.

### Supported fruits

**Track A (11 fruits):**
Apple, Banana, Grapes, Jackfruit, Lemon, Litchi, Mango, Orange, Papaya,
Plum, Tomato

**Track B (1 fruit):**
Banana only — requires 26 real sensor readings

---

## 4. Track A — Cold Storage AI

### 4.1 Dataset Generation

**Script:** `cold_storage_model/step4_simulate.py`

No real cold-storage IoT dataset was available. The training data was
generated synthetically using documented fruit physiology parameters.

**Parameters loaded from `fruit_params.csv`:**
- `t_opt_min_c`, `t_opt_max_c` → T_ref = midpoint
- `storage_life_min_days`, `storage_life_max_days` → L_ref = midpoint
- `q10` → temperature sensitivity (published or assumed)
- `chilling_threshold_c` → chilling injury threshold

**Scale:** 200 batches per fruit × 11 fruits = 2,200 batches.
Each batch simulated hourly for 1.5 × L_ref hours → ~6–8 million rows total.
A 15% stratified sample (~1M rows) was used for model training due to disk
space constraints.

### 4.2 Formulas Used

All formulas are from the simulation code in `step4_simulate.py`:

**Adjusted Shelf Life:**
```
L(T) = L_ref × Q10 ^ ((T_ref − T) / 10)
```
Warmer temperature → shorter life. Q10 > 1.

**Hourly Degradation Rate:**
```
δ(t) = rate_factor / (L(T_t) × 24)
rate_factor ~ Uniform(0.90, 1.10)   [batch variation, ASSUMED]
```

**Cumulative Fraction Consumed:**
```
frac(t) = init_deficit + Σ δ(h)   for h=0 to t
init_deficit = (1 − iq_factor) × 0.05
iq_factor ~ Uniform(0.92, 1.05)   [initial quality, ASSUMED]
```

**Freshness Index (training target):**
```
Freshness(t) = clip(100 × (1 − frac(t)),  0, 100)
```

**Remaining Shelf Life (training target):**
```
RemainingLife(t) = max(0,  L_ref × (1 − frac(t)))
```

**Spoilage Risk (training target — not directly used, used to derive spoiled flag):**
```
SpoilageRisk(t) = min(1,  frac(t) ^ 0.6)
```
Exponent 0.6 gives non-linear rise. ASSUMED, not calibrated from real data.

**Spoiled Flag (classification target):**
```
Spoiled = 1  if frac(t) ≥ 1.0,  else 0
```

**Temperature Simulation — AR(1):**
```
T(t) = T_setpoint + φ × (T(t−1) − T_setpoint) + ε(t)
ε ~ Normal(0, σ=0.3),  φ=0.92  [ASSUMED]
```
Plus door-opening disturbance: random rise 1.5–3.5°C,
duration 15–30 min, exponential recovery τ=20 min. [ASSUMED]

**Cumulative Degree-Hours (feature):**
```
CumDegHours(t) = Σ max(0, T(h) − T_ref)   for h=0 to t
```

**Q10 values used:**

| Fruit | Q10 | Source |
|---|---|---|
| Banana | 2.23 | Published |
| Apple | 2.334 | Published |
| Mango | 5.049 | Published |
| All other 8 | 2.5 | ASSUMED (FAO midpoint) |

### 4.3 Features (13)

Exact feature order from `src/feature_engineering.py` and
`models/freshness_regression/feature_list.json`:

| Index | Feature Name | Description |
|---|---|---|
| 0 | `product_enc` | Fruit type as int (LabelEncoder alphabetical order) |
| 1 | `storage_hour` | Hours elapsed in cold storage |
| 2 | `storage_day` | `storage_hour / 24.0` |
| 3 | `temp_c` | Current temperature (°C) |
| 4 | `humidity_pct` | Current relative humidity (%) |
| 5 | `temp_roll6_mean` | Mean of last 6 temperature readings |
| 6 | `temp_roll6_std` | Std dev of last 6 temperature readings |
| 7 | `temp_max_sofar` | Maximum temperature seen since storage started |
| 8 | `temp_min_sofar` | Minimum temperature seen since storage started |
| 9 | `cum_deg_hours_above_ref` | Σ max(0, T − T_ref) over all hours |
| 10 | `chilling_flag` | 1 if current temp < chilling threshold, else 0 |
| 11 | `hours_in_chilling` | Total hours below chilling threshold |
| 12 | `door_event` | 1 if most recent door event = open, else 0 |

**Product encoding (PRODUCT_ENC):**
```
Apple=0, Banana=1, Grapes=2, Jackfruit=3, Lemon=4,
Litchi=5, Mango=6, Orange=7, Papaya=8, Plum=9, Tomato=10
```

**Fruit-specific T_ref values (FRUIT_T_REF):**
```
Apple=1.5, Banana=13.5, Grapes=-0.25, Jackfruit=13.0,
Lemon=10.5, Litchi=3.25, Mango=11.5, Orange=6.0,
Papaya=10.0, Plum=-0.5, Tomato=8.5
```

**Chilling thresholds (FRUIT_CHILL_THRESH):**
```
Banana=13.0, Lemon=7.0, Mango=10.0, Papaya=12.0, Tomato=10.0
Apple=None, Grapes=None, Jackfruit=None, Litchi=None, Orange=None, Plum=None
```
None = no documented chilling threshold; chilling_flag is always 0.

**Forbidden features (leakage audit in step4_ml.py):**
`freshness_true`, `remaining_life_true`, `spoilage_risk_true`,
`spoiled_true`, `fraction_consumed`, `setpoint_c`
These were explicitly excluded. The training script raises `ValueError`
if any appear in the feature list.

### 4.4 Training Code

**Script:** `cold_storage_model/step4_ml.py`

Step-by-step what the training script does:

1. **Load dataset** — reads `synthetic_cold_storage_dataset.csv`
   (~1M rows, 11 fruits, all `source=SIMULATED`)

2. **Feature engineering** — LabelEncoder on `product`, create `product_enc`

3. **Leakage audit** — checks FEATURES list against FORBIDDEN list;
   raises ValueError if overlap found

4. **Train/test split** — batch-level stratified 80/20 split per fruit.
   No single batch appears in both train and test. Uses `random_seed=42`.

5. **Model comparison** — 3 candidate models tested:
   - HistGradientBoostingRegressor / Classifier
   - RandomForestRegressor / Classifier
   - Ridge / LogisticRegression (with StandardScaler)

6. **GroupKFold cross-validation** — `GroupKFold(n_splits=5)` on training
   data, grouped by `batch_id`. Prevents temporal leakage within CV.

7. **Winner selection** — best model per task by R² (regression) or F1 (classification)

8. **Final refit** — winner retrained on full training set

9. **Save artefacts** — for each task:
   - `models/{task}/model.joblib`
   - `models/{task}/metadata.json`
   - `models/{task}/feature_list.json`
   - `models/{task}/training_ranges.json`

**Winner for all 3 tasks:** HistGradientBoosting (not RandomForest — RF
caused out-of-memory during `joblib.dump` on the full 1M-row dataset)

### 4.5 Hyperparameters

From `cold_storage_model/step4_ml.py` (REGRESSION_MODELS and CLASSIFICATION_MODELS dicts):

**HistGradientBoostingRegressor (shelf life + freshness):**
```python
max_iter      = 150     # number of boosting rounds (trees)
max_depth     = 4       # max depth per tree (shallow to avoid overfitting)
learning_rate = 0.1     # shrinkage factor
random_state  = 42
```

**HistGradientBoostingClassifier (spoilage):**
```python
max_iter      = 150
max_depth     = 4
learning_rate = 0.1
random_state  = 42
```

**What these mean:**
- `max_iter=150`: 150 trees built sequentially, each correcting the last
- `max_depth=4`: each tree makes at most 4 decision splits — shallow trees
  prevent overfitting because boosting corrects errors iteratively
- `learning_rate=0.1`: conservative step size — each tree contributes 10%
  of its prediction, requiring more trees to compensate but giving stability

**Comparison models also defined (not selected as winners):**
```python
RandomForestRegressor(n_estimators=150, max_depth=None, min_samples_leaf=2, random_state=42)
Ridge(alpha=1.0, with StandardScaler)
LogisticRegression(max_iter=2000, solver="lbfgs", with StandardScaler)
```

### 4.6 Evaluation Metrics

From `models/*/metadata.json` (actual values stored in files):

**Shelf Life Regression** (`models/shelf_life_regression/`):
| Metric | Value |
|---|---|
| R² | 0.9919 |
| MAE | 1.6527 days |
| RMSE | 2.5602 days |

**Freshness Regression** (`models/freshness_regression/`):
| Metric | Value |
|---|---|
| R² | 0.9865 |
| MAE | 2.5944 % |
| RMSE | 3.866 % |

**Spoilage Classification** (`models/spoilage_classification/`):
| Metric | Value |
|---|---|
| Accuracy | 0.9644 |
| Precision | 0.9512 |
| Recall | 0.9466 |
| F1 Score | 0.9489 |
| ROC-AUC | 0.9958 |

> ⚠️ All metrics are on synthetic test data (20% held-out batch split).
> These do NOT represent real-world performance on actual fruit.
> High R² is expected because targets are deterministic functions
> of the same features used for training.

---

## 5. Track B — Banana Ripeness AI

### 5.1 Dataset

**Source:** University of Bath Banana Ripeness Sensor Dataset
**URL:** https://researchdata.bath.ac.uk/1459/
**License:** CC BY 4.0

**Size:** 26,885 observations
**Raw features:** 27 (including `SpR610` which was dropped — zero variance
across all rows, constant value, provides no information)
**Valid features:** 26
**Target:** `ripeness_stage` (integer 1–5)

Stage labels:
- 1 = Very green (unripe)
- 2 = Green, beginning to ripen
- 3 = Yellow-green (turning)
- 4 = Yellow (ripe)
- 5 = Very ripe / overripe

**How the data was collected:** Bananas were placed in a sealed chamber
with sensors measuring temperature, pressure, humidity (internal and
external), gas sensor voltages (TGS20, TGS02, SGP), and 17 spectral
channels (AS7265x spectral sensor). Readings taken at multiple ripeness
stages across 10 experimental sessions (blocks).

### 5.2 Features (26)

Exact names from `banana_model/final_banana_features.json`:

**Environmental sensors (6):**
| Feature | Description |
|---|---|
| `Temp-int` | Internal chamber temperature (°C) |
| `Press-int` | Internal chamber pressure (hPa) |
| `Humid-int` | Internal chamber humidity (%) |
| `Temp-ext` | External ambient temperature (°C) |
| `Press-ext` | External pressure (hPa) |
| `Humid-ext` | External humidity (%) |

**Gas sensors (3):**
| Feature | Description |
|---|---|
| `TGS20` | TGS2600 gas sensor voltage (VOC — ethylene proxy) |
| `TGS02` | TGS2602 gas sensor voltage |
| `SGP` | SGP30 gas sensor (eCO2/TVOC) |

**Spectral channels (17) — AS7265x multispectral sensor:**
`SpA410`, `SpB435`, `SpC460`, `SpD485`, `SpE510`, `SpF535`,
`SpG560`, `SpH585`, `SpI645`, `SpS680`, `SpJ705`, `SpT730`,
`SpU760`, `SpV810`, `SpW860`, `SpK900`, `SpL940`

(wavelength in nm — from 410nm violet to 940nm near-infrared)

**Dropped feature:**
`SpR610` — zero variance (constant value across all 26,885 rows),
dropped before training. Provides no discriminative information.

**Training ranges (midpoints for "Fill Sample" in dashboard):**
```
Temp-int: 16.715    Press-int: 979.165   Humid-int: 65.18
Temp-ext: 18.05     Press-ext: 978.06    Humid-ext: 56.13
TGS20: 1414.0       TGS02: 2302.5        SGP: 90.0
SpA410: 9.6571      SpB435: 3.0023       SpC460: 1.1854
SpD485: 0.8126      SpE510: 3.3742       SpF535: 7.0549
SpG560: 2.024       SpH585: 1.4916       SpI645: 0.7144
SpS680: 0.9709      SpJ705: 0.5294       SpT730: 2.8933
SpU760: 0.9226      SpV810: 1.9758       SpW860: 5.7487
SpK900: 2.3919      SpL940: 1.2664
```

### 5.3 Training Code

**Script:** `banana_model/step2_banana_model.py`

Step-by-step:

1. **Load dataset** from `archives/ds_34 (2).zip` (Bath dataset zip)

2. **Data cleaning:**
   - Drop `SpR610` (zero variance)
   - Drop any rows with NaN in required features

3. **Feature sets defined:**
   - `VOC+Environment`: 9 features (gas + environmental only)
   - `All_valid`: all 26 valid features

4. **GroupKFold setup:**
   - 10 contiguous temporal blocks created from 26,885 observations
   - `GroupKFold(n_splits=5)` applied over these 10 blocks
   - Prevents data from the same experimental session leaking across folds

5. **Model comparison** — 3 candidates × 2 feature sets = 6 combinations:
   ```python
   RandomForestClassifier(n_estimators=200, max_depth=None, min_samples_leaf=1, random_state=42, n_jobs=-1)
   HistGradientBoostingClassifier(max_iter=150, max_depth=4, learning_rate=0.1, random_state=42)
   Pipeline([StandardScaler(), LogisticRegression(max_iter=2000, solver="lbfgs", random_state=42)])
   ```

6. **Winner selection** — `RandomForest` with `All_valid` features
   wins on GroupKFold OOF accuracy = 0.9803

7. **Holdout evaluation** — final model evaluated on a held-out set
   with permutation importance (`n_repeats=20, scoring="accuracy"`)

8. **Final refit** — RandomForest retrained on **full 26,885 observations**

9. **Save artefacts:**
   - `banana_model/final_banana_model.joblib`
   - `banana_model/final_banana_metadata.json`
   - `banana_model/final_banana_features.json`
   - `banana_model/training_ranges.json`

### 5.4 Hyperparameters

**Final model (RandomForestClassifier):**
```python
n_estimators    = 200     # 200 independent trees, majority vote
max_depth       = None    # trees grow until leaves are pure (no depth limit)
min_samples_leaf = 1      # leaf can have 1 sample (default sklearn)
random_state    = 42
n_jobs          = -1      # use all CPU cores (parallelised)
```

**Why RandomForest won over HistGB for Track B:**
- RandomForest builds trees independently (parallelised, fast)
- Unlimited depth works well for banana ripeness because spectral data
  has complex non-linear boundaries per stage
- HistGB also performed well (~96%) but RF was 2 percentage points higher
- No feature scaling needed for RF

**Why GroupKFold instead of regular KFold:**
The dataset has temporal structure — 10 experimental sessions (blocks).
Regular KFold could put observations from the same session in both train
and test, inflating accuracy because the model sees very similar sensor
readings. GroupKFold ensures entire sessions are held out together.

### 5.5 Evaluation Metrics

From `banana_model/final_banana_metadata.json`:

| Metric | Value |
|---|---|
| OOF Accuracy | **0.9803 (98.03%)** |
| OOF Macro F1 | **0.9803** |
| MAE (stage distance) | **0.0198** |
| CV Method | GroupKFold-5fold over 10 temporal blocks |
| Training data | Full 26,885 observations |

**Per-block results:**
| Block | Observations | Accuracy | Macro F1 |
|---|---|---|---|
| 0 | 2,689 | 0.8717 | 0.8679 |
| 1 | 2,688 | 0.9821 | 0.6628 |
| 2 | 2,689 | 0.9970 | 0.9937 |
| 3 | 2,688 | 0.9717 | 0.7968 |
| 4 | 2,689 | 0.9914 | 0.4989 |
| 5 | 2,688 | 0.9918 | 0.9906 |
| 6 | 2,689 | 0.9993 | 0.4998 |
| 7 | 2,688 | 0.9993 | 0.6664 |
| 8 | 2,689 | 0.9993 | 0.6660 |
| 9 | 2,688 | 0.9993 | 0.4998 |

Block 0 is weakest (87.17%) — it is the earliest session and the model
hasn't seen that temporal pattern. Blocks 2–9 are very strong (97–99%).

**Calibration:** All 5 stages calibrated (ECE < 0.05):
Stage 1: 0.0041, Stage 2: 0.0048, Stage 3: 0.0081,
Stage 4: 0.0386, Stage 5: 0.0446 → verdict: REASONABLY CALIBRATED

---

## 6. Inference Pipeline

### 6.1 Track A Prediction — 8 Steps

**Entry point:** `src/freshness_predictor.py` → `predict_freshness(input_data)`

**Minimum required input:**
```python
{
    "product":      "Apple",    # one of the 11 supported fruits
    "storage_hour": 72,         # hours in cold storage
    "temp_c":       2.0,        # current temperature °C
}
```

**Step 1 — Validation** (`src/validation.py`)
`full_input_validation(input_data, training_ranges)` runs 10 checks:
- product must be in `COLD_STORAGE_FRUITS` list
- `storage_hour` must be numeric; out-of-range → warning (not error)
- `temp_c` must be numeric and in training range; error if not
- `humidity_pct` optional; out-of-range → warning, clamped to boundary
- `temp_history` optional list; if missing → falls back to `[temp_c]`
- Returns `{valid, errors, warnings, cleaned}`
- If `valid=False` → returns error response immediately

**Step 2 — Feature Engineering** (`src/feature_engineering.py`)
`build_features(cleaned)` constructs exactly 13 features:
- Looks up `T_ref` and `chill_thresh` by product name
- Builds `window6 = (temp_history + [temp_c])[-6:]`
- Computes rolling mean, rolling std, max/min sofar, cumulative degree-hours
- Sets `chilling_flag = 1 if temp_c < chill_thresh else 0`
- Returns `{feature_vector: list[float], feature_dict: dict, ...}`

**Step 3 — Range Check**
Compares each of the 13 features against training min/max from
`training_ranges.json`. Out-of-range features set `prediction_valid=False`
and add warnings. Prediction still runs but is flagged as unreliable.

**Step 4 — Model Inference** (`src/model_loader.py`)
`get_cold_storage_models()` lazy-loads all 3 models on first call, cached:
```python
X = np.array(feature_vector).reshape(1, -1)
shelf_pred = max(0, shelf_model.predict(X)[0])
fresh_pred = clip(freshness_model.predict(X)[0], 0, 100)
spoil_pred = spoilage_model.predict(X)[0]        # 0 or 1
spoil_risk = spoilage_model.predict_proba(X)[0][1]  # P(spoiled)
```
Consistency check: if `spoil_pred == 1`, forces `fresh_pred = 0`, `shelf_pred = 0`

**Step 5 — Post-Processing**
- `classify_freshness(fresh_pred)` → "EXCELLENT" / "GOOD" / "FAIR" / "POOR" / "SPOILED"
- `classify_risk(spoil_risk)` → "LOW" / "MEDIUM" / "HIGH" / "CRITICAL"
- Loads `fruit_params.csv` for L_ref and documented shelf-life range

**Step 6 — Reliability Indicator**
`build_reliability_indicator()` → `{reliability, reliability_note, issues, model_type}`
Based on `prediction_valid`, number of warnings, model_type.

**Step 7 — Explanation**
`build_explanation()` → human-readable string explaining the prediction
in plain English.

**Step 8 — Return**
Returns a dict with 25+ fields including:
```
freshness_index, freshness_status,
remaining_shelf_life_days, estimated_spoilage_date,
spoilage_risk, spoilage_risk_pct, spoilage_status, spoiled,
chilling_flag, chilling_threshold_c, temperature_exposure,
prediction_valid, warnings, explanation, dashboard_data, status
```

### 6.2 Track B Prediction

**Entry point:** `src/predict_banana.py` → `predict_banana(sensors)`

**Required input:** dict with all 26 feature names and numeric values.

**Step 1 — Lazy load artefacts** (once, then cached in module globals):
Loads `final_banana_model.joblib`, `training_ranges.json`,
`final_banana_features.json`

**Step 2 — Validation** (`_validate_input`):
- Check all 26 features present; if any missing → `INVALID_INPUT`
- Check each value is numeric, not NaN, not Inf
- Check each value within `[training_ranges[feat]["min"], training_ranges[feat]["max"]]`;
  if outside → `INPUT_OUT_OF_RANGE` (note: prediction still fails — out-of-range is blocked)

**Step 3 — Inference:**
```python
X = feature_vector.reshape(1, -1)
stage_pred  = int(model.predict(X)[0])          # 1–5
stage_proba = model.predict_proba(X)[0]         # [p1, p2, p3, p4, p5]
```

**Returns:**
```python
{
    "stage":               int (1-5),
    "stage_probabilities": {"1": float, "2": float, "3": float, "4": float, "5": float},
    "model":               "RandomForest",
    "status":              "VALID" | "INPUT_OUT_OF_RANGE" | "INVALID_INPUT",
    "message":             str,
}
```

---

## 7. File-by-File Code Reference

### `src/freshness_predictor.py`

| Function | Purpose | Inputs | Outputs |
|---|---|---|---|
| `predict_freshness(input_data)` | Main Track A entry point | dict with product, storage_hour, temp_c | 25+ field result dict |
| `predict_banana_ripeness_from_sensors(sensors)` | Wrapper around predict_banana() | 26-feature dict | ripeness result with stage labels |
| `predict_banana_combined(cold_input, sensor_input)` | Runs both tracks for banana | two dicts | combined result dict |
| `get_supported_fruits()` | Returns supported fruit list | — | sorted list of 11 fruits |
| `get_model_info()` | Returns model metadata | — | dict with metrics and info |
| `_error_response(...)` | Builds error result | error details | error dict (same schema as success) |

### `src/feature_engineering.py`

| Function | Purpose |
|---|---|
| `build_features(cleaned)` | Builds exact 13-feature vector from validated inputs |
| `_build_temp_exposure(...)` | Builds temperature history summary dict |

Constants: `FRUIT_T_REF`, `FRUIT_CHILL_THRESH`, `FEATURE_ORDER`

### `src/validation.py`

| Function | Purpose |
|---|---|
| `is_numeric(value)` | Returns (True, float) or (False, reason) |
| `validate_product(product)` | Checks product is in supported list |
| `validate_sensor_reading(name, value, lo, hi, required)` | Validates one numeric reading |
| `validate_history(temp_history, min_length)` | Validates temperature history list |
| `full_input_validation(input_data, training_ranges)` | Master validator — runs all 10 checks |

Constants: `COLD_STORAGE_FRUITS`, `PRODUCT_ENC`

### `src/model_loader.py`

| Function | Purpose |
|---|---|
| `get_cold_storage_models()` | Returns `{shelf_life, freshness, spoilage}` model dicts (cached) |
| `get_training_ranges()` | Returns training min/max per feature |
| `get_banana_ripeness_model()` | Returns banana model dict (cached) |
| `get_fruit_params()` | Returns fruit parameters from `fruit_params.csv` (cached) |
| `clear_cache()` | Clears `_cache` (used in tests) |

All functions use a module-level `_cache` dict for lazy loading —
each model is loaded from disk exactly once per process lifetime.

### `src/predict_banana.py`

| Function | Purpose |
|---|---|
| `predict_banana(sensors)` | Main Track B entry point |
| `get_required_features()` | Returns list of 26 required feature names |
| `get_training_ranges()` | Returns per-feature training min/max |
| `_load_artefacts()` | Lazy-loads model + features + ranges |
| `_validate_input(sensors)` | Validates sensor dict |
| `_is_numeric(value)` | Numeric check helper |

### `integration/api.py`

FastAPI application. 4 endpoints:

| Method | Path | Handler | Description |
|---|---|---|---|
| GET | `/health` | `health()` | Returns `{status, timestamp, service, note}` |
| POST | `/batch/register` | `api_register_batch(req)` | Register batch → expiry estimate |
| POST | `/batch/monitor` | `api_monitor_batch(req)` | Monitor batch → AI predictions |
| GET | `/batch/{batch_id}` | `api_get_batch(batch_id)` | Retrieve stored batch profile |

CORS is enabled with `allow_origins=["*"]` so the HTML dashboard
(served from `file://`) can call the API without browser blocking.

**Request models:**
```python
class RegisterRequest:
    product:      str           # required
    batch_id:     str           # required
    photo_path:   Optional[str] # for banana image model
    harvest_date: Optional[str] # for synthetic expiry model
    category:     Optional[str] # product category

class MonitorRequest:
    product:        str            # required
    batch_id:       str            # required
    temp_c:         float          # required
    storage_hour:   int            # required
    humidity_pct:   Optional[float]
    sensor_reading: Optional[dict] # 26 features for Track B banana
```

### `integration/orchestrator.py`

The bridge between the API and the actual ML models.

**Key functions:**

`register_batch(product, batch_id, photo_path, harvest_date, category)`
- Calls `router.route_intake()` to decide which model to use
- Route A: banana + photo → calls `run_banana_pipeline(photo_path)` from friend_banana_images
- Route B: 5 commodities + harvest_date → calls `ExpiryInferencePipeline.predict()` from friend_expiry_synthetic
- Route C: everything else → reference lookup from `fruit_params.csv`
- Stores result in `_BATCH_STORE[batch_id]` (in-memory dict)

`monitor_batch(product, batch_id, temp_c, storage_hour, humidity_pct, sensor_reading)`
- Calls `router.route_monitoring()` to get model list
- Always calls Track A (`predict_freshness`) — tagged `source="track_a_freshness"`
- If banana + sensor_reading → also calls Track B (`predict_banana`) — tagged `source="track_b_banana_ripeness"`
- Applies `_recommend_action()` rule: URGENT if `spoilage_risk > 0.8` OR `spoiled=True` OR `remaining_shelf_life_days < 1`
- Returns full result dict with `predictions` list

**Lazy imports** (functions `_get_predict_freshness()`, `_get_predict_banana()`, etc.)
Used to avoid crashing at import time if a dependency is missing.
Each returns the actual function when called.

### `integration/router.py`

Pure routing logic — no model calls, no I/O. Returns routing decisions only.

`route_intake(product, has_photo, has_harvest_date) → dict`
Priority order:
1. `banana` + `has_photo` → `"friend_image_expiry"`
2. product in `[banana, apple, avocado, tomato, leafy_greens]` + `has_harvest_date` → `"friend_synthetic_expiry"`
3. Everything else → `"reference_lookup"` (L_ref from fruit_params.csv)

`route_monitoring(product, has_sensor_history, has_voc_spectral) → list`
- No sensor history → `[]`
- Has history → `["track_a"]`
- Banana + VOC/spectral → `["track_a", "track_b"]`

---

## 8. API Reference

**Base URL:** `http://127.0.0.1:8002`

### GET /health
```json
{
  "status": "ok",
  "timestamp": "2026-10-12T09:00:00.000000",
  "service": "ColdSense Integration API v1.0.0",
  "note": "..."
}
```

### POST /batch/register
```json
// Request
{
  "product": "Banana",
  "batch_id": "BATCH_001",
  "harvest_date": "2026-10-08"
}

// Response
{
  "batch_id": "BATCH_001",
  "product": "Banana",
  "predicted_expiry_date": "2026-10-22",
  "source": "reference_lookup",
  "basis": "LOOKUP_NOT_PREDICTED",
  "scope_note": "...",
  "raw_model_output": {"l_ref_days": 14.0, "note": "..."},
  "status": "ok",
  "detail": null
}
```

### POST /batch/monitor
```json
// Request (Track A only)
{
  "product": "Banana",
  "batch_id": "B001",
  "temp_c": 13.5,
  "storage_hour": 72,
  "humidity_pct": 88
}

// Response
{
  "batch_id": "B001",
  "product": "Banana",
  "models_called": ["track_a"],
  "predictions": [{
    "source": "track_a_freshness",
    "basis": "SYNTHETIC",
    "freshness_index": 93.71,
    "freshness_status": "EXCELLENT",
    "remaining_shelf_life_days": 18.01,
    "estimated_spoilage_date": "2026-10-30",
    "spoilage_risk": 0.0,
    "spoilage_risk_pct": 0.0,
    "spoilage_status": "LOW",
    "spoiled": false,
    "chilling_flag": false,
    "prediction_valid": true,
    "status": "OK"
  }],
  "errors": [],
  "recommended_action": "Normal - monitor",
  "models_disagree": false,
  "status": "ok"
}
```

```json
// Request (Track A + Track B)
{
  "product": "Banana",
  "batch_id": "B001",
  "temp_c": 13.5,
  "storage_hour": 72,
  "sensor_reading": {
    "Temp-int": 16.7, "Press-int": 979.2, "Humid-int": 65.2,
    "Temp-ext": 18.1, "Press-ext": 978.1, "Humid-ext": 56.1,
    "TGS20": 1414, "TGS02": 2303, "SGP": 90,
    "SpA410": 9.657, "SpB435": 3.002, "SpC460": 1.185,
    "SpD485": 0.813, "SpE510": 3.374, "SpF535": 7.055,
    "SpG560": 2.024, "SpH585": 1.492, "SpI645": 0.714,
    "SpS680": 0.971, "SpJ705": 0.529, "SpT730": 2.893,
    "SpU760": 0.923, "SpV810": 1.976, "SpW860": 5.749,
    "SpK900": 2.392, "SpL940": 1.266
  }
}

// Second prediction in response
{
  "source": "track_b_banana_ripeness",
  "basis": "REAL_DATA_VALIDATED",
  "stage": 3,
  "stage_probabilities": {"1":0.01,"2":0.03,"3":0.82,"4":0.12,"5":0.02},
  "model": "RandomForest",
  "status": "VALID",
  "message": "OK"
}
```

---

## 9. How Everything Connects

```
User opens dashboard/index.html in browser
        │
        │  clicks "Predict Freshness"
        ▼
dashboard/index.html  (JavaScript fetch)
        │
        │  POST http://127.0.0.1:8002/batch/monitor
        ▼
integration/api.py   (FastAPI)
        │
        │  calls monitor_batch(...)
        ▼
integration/orchestrator.py
        │
        ├── calls router.route_monitoring()
        │       └── returns ["track_a"] or ["track_a","track_b"]
        │
        ├── if "track_a" → _get_predict_freshness()
        │       └── imports src.freshness_predictor.predict_freshness()
        │               ├── src/validation.py      (validate inputs)
        │               ├── src/feature_engineering.py  (build 13 features)
        │               ├── src/model_loader.py    (load 3 .joblib models)
        │               │       └── models/freshness_regression/model.joblib
        │               │       └── models/shelf_life_regression/model.joblib
        │               │       └── models/spoilage_classification/model.joblib
        │               └── src/explanations.py    (human text)
        │
        └── if "track_b" (banana + sensor_reading) → _get_predict_banana()
                └── imports src.predict_banana.predict_banana()
                        └── banana_model/final_banana_model.joblib
        │
        ▼
orchestrator builds response dict
        │
        ▼
api.py returns JSON to browser
        │
        ▼
dashboard/index.html updates UI
        (freshness %, remaining days, spoilage risk, stage bars)
```

**What reads `fruit_params.csv`:**
- `src/model_loader.py` → `get_fruit_params()`
- `integration/router.py` → `_load_lref()` for reference lookup expiry

**What reads `training_ranges.json`:**
- `src/model_loader.py` → passed to `full_input_validation()`
- `src/predict_banana.py` → used in `_validate_input()`

**In-memory store:**
`orchestrator._BATCH_STORE` — a plain Python dict that holds batch
profiles during the server session. Lost on restart. Accessible via
`GET /batch/{batch_id}`.

---

## 10. How to Run

### Install dependencies
```bash
pip install -r requirements.txt
```

### Start the API
```
d:
cd Ai_project
uvicorn integration.api:app --port 8002
```

### Open the dashboard
Open `dashboard/index.html` in Chrome or Edge.
API URL is pre-set to `http://127.0.0.1:8002`.

### Run tests
```bash
cd d:\Ai_project
python -m pytest tests/
```

### Quick health check
```bash
curl http://127.0.0.1:8002/health
```

### Test Track A prediction
```bash
curl -X POST http://127.0.0.1:8002/batch/monitor \
  -H "Content-Type: application/json" \
  -d "{\"product\":\"Apple\",\"batch_id\":\"TEST\",\"temp_c\":2.0,\"storage_hour\":72,\"humidity_pct\":92}"
```

---

## 11. Exact Model Metrics

| Task | Algorithm | MAE | RMSE | R² | Accuracy | F1 | AUC |
|---|---|---|---|---|---|---|---|
| Freshness regression | HistGB | 2.5944% | 3.866% | 0.9865 | — | — | — |
| Shelf life regression | HistGB | 1.6527d | 2.5602d | 0.9919 | — | — | — |
| Spoilage classification | HistGB | — | — | — | 0.9644 | 0.9489 | 0.9958 |
| Banana ripeness | RandomForest | 0.0198 (stage) | — | — | 0.9803 | 0.9803 (macro) | — |

Track A metrics: synthetic test data, 20% held-out batch split, `random_state=42`.
Track B metrics: GroupKFold-5fold OOF on 26,885 real observations, 10 temporal blocks.

---

## 12. Limitations

### Track A
1. **Synthetic data only** — trained on simulation, not real fruit sensor data.
   Real performance is unknown.

2. **Q10 assumed for 8/11 fruits** — Q10=2.5 used for Apple, Grapes,
   Jackfruit, Lemon, Litchi, Orange, Papaya, Plum, Tomato. Only Banana
   (2.23), Apple (2.334), and Mango (5.049) have published values.
   Wait — Apple has both ASSUMED and PUBLISHED? In the code Apple uses
   the published value 2.334.

3. **High R² expected by design** — targets are deterministic functions
   of the same features used for training. This inflates metrics.

4. **15% sample only** — full dataset caused OOM during joblib.dump.
   Model was trained on 15% stratified sample. Full-data metrics
   (R²~0.99) recorded separately in `step4_synthetic_results.csv`.

5. **No class imbalance handling** — spoiled samples are rare. No
   oversampling or class weighting applied.

6. **No real IoT validation** — the Hohenheim cold-storage IoT dataset
   and IntelliStore dataset were not available. All environmental
   variability parameters are ASSUMED.

### Track B
1. **Banana only** — model cannot generalise to other fruits.

2. **Ripeness stage only** — does NOT output freshness %, remaining
   shelf life, or spoilage probability. Stage 4 (ripe) does not mean
   the banana is spoiled.

3. **Cavendish variety, Bath conditions** — dataset was collected in
   controlled UK lab conditions. Performance in other climates or with
   other banana varieties may differ.

4. **Block 0 weakness** — the earliest experimental block achieves
   only 87.17% accuracy. The model is weaker on the earliest sensor
   session pattern.

5. **Requires all 26 sensors** — if any of the 26 features are missing,
   prediction fails with `INVALID_INPUT`. No fallback.

### Both Tracks
- **Prototype, not production** — suitable for demos and academic
  projects. Not validated for use in food safety decisions.
- **In-memory batch store** — batch profiles are lost on server restart.
  No database persistence.
- **No authentication** — the API has no security layer. CORS allows
  all origins. Not suitable for public deployment without auth.
