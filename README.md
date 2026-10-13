# ColdSense: Multimodal AI-Powered Expiry Prediction System

> **Sub-Module:** Expiry Prediction & Dynamic Shelf-Life Engine  
> **Author:** Mrudula Pimparwar ([@mrudulap01](https://github.com/mrudulap01)) , ([@lobhaskul](https://github.com/lobhaskul))
> **Repository:** [RiddhiInLoop/Coldsense](https://github.com/RiddhiInLoop/Coldsense)  
> **Branch:** `expiry-prediction-model`

---

## 📌 Project Overview

In cold storage facilities and agricultural supply chains, static manufacturer "Best Before" dates fail because agricultural produce arrives with unknown post-harvest biological age, and real-world temperature/humidity fluctuations accelerate biological degradation. Premature discarding causes massive financial loss, while undetected spoilage contaminates entire cold storage chambers.

**ColdSense Expiry Prediction Engine** is a **multimodal, edge-optimized AI system** that dynamically calculates:
1. **Remaining Shelf Life (RSL)** in days until produce reaches an unmarketable state.
2. **Probabilistic Expiry Window** ($[\text{Expiry}_{\min}, \text{Expiry}_{\max}]$) reflecting cold chain uncertainty.
3. **Sellability Status & Confidence** (binary safe-to-sell classification with zero false negatives).
4. **Visual Ripeness Stage & Defect Scoring** via computer vision.

This module acts as the condition-monitoring foundation for ColdSense, providing real-time shelf life telemetry to the **Demand & Supply / FEFO (First-Expired, First-Out) Optimization Module**.

---

## 🏗️ System Architecture

The system uses a **two-tier decoupled multimodal architecture** designed for sub-50ms CPU execution:

```mermaid
flowchart TD
    subgraph Inputs ["1. Input Modalities"]
        IMG["Produce Photo (RGB Image)\nOptional at Dock Intake"]
        META["Batch Metadata:\n• Category (Banana, Apple, Avocado, Tomato, Greens)\n• Harvest / Intake Date (Age)\n• Supplier Info"]
        ENV["IoT Cold Chain Telemetry:\n• Chamber Temperature (°C)\n• Relative Humidity (% RH)"]
    end

    subgraph Tier1 ["2. Tier 1: Visual Perception Sub-Pipeline (MobileNetV3)"]
        PRE["Image Preprocessing (224x224, Normalization)"]
        BACKBONE["MobileNetV3-Small Backbone (Fine-Tuned)"]
        GAP["Global Avg Pool -> 32-d Latent Projection"]
        CLF_HEAD["Ripeness Classifier (8 USDA Ripeness Stages) + Defect Score"]
        FALLBACK["Zero-Vector Imputation (has_photo = 0)"]
    end

    subgraph Tier2 ["3. Tier 2: Dynamic Expiry & Sellability Engine (XGBoost)"]
        FUSION["Multimodal Feature Fusion Layer\nTabular + Environmental + Visual Embeddings"]
        REG["Quantile Regressor Core (XGBoost)\nMedian RSL + Confidence Bounds"]
        CLF["Calibrated Sellability Classifier (XGBoost)\nSafe / Unsellable Probability"]
    end

    subgraph Outputs ["4. Standardized Output"]
        OUT_RSL["Estimated Remaining Days: e.g. 18.3 Days"]
        OUT_WIN["Expiry Window: [YYYY-MM-DD to YYYY-MM-DD]"]
        OUT_SELL["Sellable: TRUE / FALSE"]
        OUT_CONF["Sellability Confidence: e.g. 99.8%"]
    end

    IMG -->|Photo Provided| PRE --> BACKBONE --> GAP --> CLF_HEAD --> FUSION
    IMG -->|Photo Missing| FALLBACK --> FUSION
    META --> FUSION
    ENV --> FUSION

    FUSION --> REG --> OUT_RSL & OUT_WIN
    FUSION --> CLF --> OUT_SELL & OUT_CONF
```

---

## 📊 Datasets & Model Performance

### 1. Computer Vision (Real Kaggle Dataset)
* **Dataset:** Kaggle `saeraj/banana-image-dataset` (Real high-resolution photographs of Cavendish bananas monitored across 8 biological maturity stages).
* **Architecture:** MobileNetV3-Small with custom transfer learning classification head.
* **Accuracy:** **95.83% Accuracy**, **95.71% Macro F1-Score** on unseen test samples.

### 2. Cold Storage Kinetics (Synthetic Multi-Commodity Dataset)
* **Dataset:** Physics-based cold chain degradation simulation across **5 agricultural commodities**:
  * 🍌 **Banana** (*Cavendish*)
  * 🍎 **Apple** (*Honeycrisp*)
  * 🥑 **Avocado** (*Hass*)
  * 🍅 **Tomato** (*Roma*)
  * 🥬 **Leafy Greens** (*Fresh Spinach*)
* **Formulation:** Modeled using Arrhenius / $Q_{10}$ temperature acceleration factors, humidity desiccation stress, and chilling injury curves.
* **Performance:**
  * **Sellability Classification:** **97.81% Accuracy** (F1: 97.58%).
  * **Safety Guarantee:** **0 False Negatives** (the model never classifies spoiled produce as sellable).
  * **Remaining Shelf Life Regression:** **$R^2 = 0.961$**, **Mean Absolute Error (MAE) = 2.04 Days**.

---

## 📥 Inputs & Outputs

### Input Schema
| Field | Type | Required | Description |
|---|---|---|---|
| `category` | String | **Yes** | Produce category (`banana`, `apple`, `avocado`, `tomato`, `leafy_greens`) |
| `harvest_date` | Date (YYYY-MM-DD) | Optional | Harvest date used to calculate baseline post-harvest age |
| `storage_temperature` | Float (°C) | Optional | Cold room ambient temperature (defaults to optimal if omitted) |
| `humidity` | Float (% RH) | Optional | Relative humidity in storage chamber |
| `supplier` | String | Optional | Supplier origin metadata |
| `photo` | File (JPEG/PNG) | Optional | Visual photograph for ripeness stage extraction |

> **Operational Note:** In real-world operation, warehouse dock workers only provide `category`, `harvest_date`, and optional `photo`. Continuous temperature and humidity telemetry are fetched automatically from chamber IoT sensors.

### Output Schema (JSON)
```json
{
  "product": "banana",
  "visual_condition": "Stage_5_Yellow_Green_Tips",
  "visual_confidence": 0.964,
  "estimated_remaining_days": 18.3,
  "expiry_window": {
    "start": "2026-10-20",
    "end": "2026-10-26"
  },
  "sellable": true,
  "sellability_confidence": 0.998,
  "model_version": "1.0.0"
}
```

---

## 🔗 Integration with Demand & Supply Model

This module provides upstream telemetry to downstream components:
1. **FEFO Dispatch Optimization (FR-21):** Replaces traditional FIFO with dynamic expiry priority, routing shortest-life batches to nearest retail fulfillment centers.
2. **Financial Loss Prediction (FR-19):** By cross-referencing predicted remaining days against market demand forecasts, the system flags excess inventory at risk of spoilage and triggers automated markdown discounts.

---

## 📂 Repository Structure

```text
├── api/
│   ├── main.py                    # Production FastAPI REST application
│   └── __init__.py
├── configs/                       # Configuration schemas & ripeness definitions
├── data/
│   ├── raw/                       # Raw Kaggle banana image dataset
│   ├── real/                      # Real dataset manifests and metadata
│   └── synthetic/                 # Calibrated synthetic multi-commodity dataset
├── models/
│   ├── best_vision_model.pth      # Fine-tuned MobileNetV3-Small PyTorch weights
│   ├── expiry_regressor.joblib    # Trained XGBoost Quantile Regressor
│   ├── sellability_classifier.joblib # Trained XGBoost Sellability Classifier
│   ├── feature_encoder.json       # One-hot and categorical feature encoders
│   └── feature_names.json         # Feature schema definitions
├── reports/
│   ├── DATASET_REPORT.md          # Comprehensive data audit report
│   ├── VISION_MODEL_REPORT.md     # Vision evaluation metrics & confusion matrix
│   └── expiry_training_report.md  # Tabular ML training diagnostics & validation
├── scripts/                       # Asset & image generators
├── src/
│   ├── data/                      # Synthetic data generator & preprocessors
│   ├── models/                    # XGBoost training pipelines
│   ├── pipeline/                  # End-to-end multimodal inference engine
│   └── vision/                    # MobileNetV3 architectures & transforms
├── tests/                         # Pytest test suite (10 unit/integration tests)
├── expiry_dashboard.html          # Interactive standalone UI simulation dashboard
├── test_live.py                   # Live command-line inference verification script
├── requirements.txt               # Locked dependencies
└── README.md                      # Technical documentation
```

---

## 🚀 Getting Started

### 1. Installation
Clone the repository, switch to the `expiry-prediction-model` branch, and install dependencies:

```bash
git clone -b expiry-prediction-model https://github.com/RiddhiInLoop/Coldsense.git
cd Coldsense
pip install -r requirements.txt
```

### 2. Run Tests
Verify that all 10 unit and multimodal integration tests pass:

```bash
python -m pytest tests
```

### 3. Run Live CLI Verification
Test live predictions across sample produce conditions:

```bash
python test_live.py
```

### 4. Start the FastAPI Service
Launch the REST API server:

```bash
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```
Interactive Swagger documentation is available at: `http://localhost:8000/docs`.

### 5. Open the Interactive UI Dashboard
Open `expiry_dashboard.html` in any web browser to interactively test manual inputs, upload produce photos, simulate IoT temperature/humidity sensors, and view predicted expiry windows in real time.

---

## 🛡️ License & Acknowledgments
Part of the **ColdSense Smart Cold Storage Inventory & Expiry Management System**.  
Developed for agricultural cold storage loss reduction using multimodal machine learning.
