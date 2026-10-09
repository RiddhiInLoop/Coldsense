# AI-Powered Smart Cold Storage Inventory & Expiry Management System
## Sub-Module: Expiry AI Model — Project Structure & Dataset Audit Report

**Date of Audit**: October 2, 2026  
**Module Responsibility**: Expiry AI Model  
**Workspace**: `d:\MRUDULA\Projects\AI mini project`  
**Related Repositories**: `d:\MRUDULA\Projects\AI Project Dataset`

---

## 1. Project Ecosystem & Structure Inspection

An exhaustive inspection of the local environment and project directory was conducted before writing or modifying any code.

### 1.1 Current Workspace State (`AI mini project`)
- **Status**: Newly initialized, clean workspace.
- **Existing ML/AI Modules**: None currently present in `AI mini project`.
- **Existing Datasets**: None locally downloaded in `AI mini project`.
- **Existing Preprocessing Code**: None.
- **Existing Model Training Code**: None.
- **Existing APIs**: None.
- **Existing Frontend/Backend Integration**: None.
- **Existing Requirements / Dependencies**: None initialized in this directory.

### 1.2 Sibling Ecosystem Inspection (`AI Project Dataset`)
Directly adjacent to the workspace, the repository `d:\MRUDULA\Projects\AI Project Dataset` was discovered. It contains the pre-collection engineering and dataset governance infrastructure specifically designed for the **ColdStorage-Expiry-Banana Dataset** for this exact parent project:
- **Schemas**:
  - `schemas/batch_schema.json`: Schema for cold storage intake batch registration (origin, supplier, harvest date, initial quantity, target chamber temp & RH).
  - `schemas/metadata_schema.json`: Strict schema for longitudinal image observations.
  - `configs/banana_ripeness_scale.yaml`: Standardized 8-stage ripeness & degradation scale (USDA/Von Loesecke extended with Stage 8: senescent/spoiled).
- **Data Quality & Splitting Tools**:
  - `scripts/validate_metadata.py`: Validates observation logs against schemas.
  - `scripts/check_images.py`: Checks image integrity, dimensions, corruption, aspect ratios.
  - `scripts/create_splits.py`: Specimen-isolated train/val/test splitting pipeline preventing longitudinal leakage.
  - `scripts/run_quality_control.py`: Multi-stage dataset quality audit.
- **Metadata Registry**:
  - `metadata/external_datasets.csv`: External dataset catalog tracking licenses and provenance.

---

## 2. In-Depth Audit of Kaggle Resources

> [!IMPORTANT]
> **Core Principle**: An image classification dataset cannot be assumed to contain biological expiry-date labels. Visual ripeness, calendar expiration dates, and biological shelf life under controlled atmospheric conditions are fundamentally distinct targets.

---

### Dataset 1: Banana Image Dataset
- **URL**: [https://www.kaggle.com/datasets/saeraj/banana-image-dataset](https://www.kaggle.com/datasets/saeraj/banana-image-dataset)
- **Author / Provider**: `saeraj` (Kaggle)
- **License**: Listed as *"Other (specified in description)"*; no formal open-source license text provided in metadata (usage restricted to non-redistributed research/prototyping until verified).

#### Key Specifications:
| Attribute | Specification |
|---|---|
| **Number of Records** | 96 observation rows |
| **Number of Images** | 96 JPEG images (`Banana{ID},{DAY}.jpeg`) |
| **Specimens Observed** | 12 individual bananas observed once daily over 8 days |
| **Classes / Stages** | Continuous 8-day ripening progression (Day 1: fresh/unripe to Day 8: fully ripe/senescent) |
| **CSV Columns** | `banana_id`, `day_number`, `days_remaining`, `split`, `file_path` |
| **Image Dimensions** | Variable unnormalized smartphone/digital camera JPEG captures |
| **Environmental Telemetry** | **None** (no temperature, relative humidity, ethylene, or airflow logs) |

#### Target Analysis & Critical Findings:
1. **Does an actual shelf-life/expiry label exist?**
   - **NO.** The dataset provides a column called `days_remaining` (ranging from 7 down to 0), but this is simply a deterministic countdown formula:  
     $$\text{days\_remaining} = 8 - \text{day\_number}$$
   - Day 8 merely marks the day the photographer concluded the 8-day photoshoot. It does **not** indicate microbiological spoilage, pulp collapse, fungal decay, or regulatory food safety limits.
2. **Suitability for Expiry Prediction**:
   - **Poor as a direct expiry model.** In a commercial cold storage facility held at $13.5^\circ\text{C}$ and $90\%$ RH, a green banana (USDA Stage 1) has an estimated Remaining Shelf Life (RSL) of **18 to 30 days**. Using a dataset where Day 1 has only 7 days remaining will severely distort any cold storage inventory model.
3. **Suitability for Freshness / Ripeness Classification**:
   - **HIGH.** While not an expiry dataset, the images show natural pigment breakdown (chlorophyll loss, carotenoid emergence, sugar freckling). It is well-suited for training or transfer-learning a **Computer Vision Ripeness Stage Classifier** (e.g., USDA Stages 1 through 7/8).
4. **Data Leakage & Methodological Risks**:
   - **Specimen Identity Leakage**: Because 8 photos are taken of each banana, random row splitting (`train_test_split(shuffle=True)`) will place photos of the same physical fruit in both train and test. Deep CNNs will learn individual banana markings, stem cuts, and background lighting rather than generalized ripeness.
   - **Small Sample Size Variance**: The author split by specimen (Bananas 1–9 train, 10–12 test). With only 3 test bananas (24 test images), test evaluation will have very high statistical variance.

---

### Dataset 2: Food Expiry Tracker Notebook & Dataset
- **URL (Notebook)**: [https://www.kaggle.com/code/prekshad2166/food-expiry-tracker-notebook](https://www.kaggle.com/code/prekshad2166/food-expiry-tracker-notebook)
- **URL (Dataset)**: [https://www.kaggle.com/datasets/prekshad2166/food-expiry-tracker](https://www.kaggle.com/datasets/prekshad2166/food-expiry-tracker)
- **Author / Provider**: Preksha Dewoolkar (`prekshad2166`)
- **License**: CC0: Public Domain

#### Key Specifications:
| Attribute | Specification |
|---|---|
| **Nature of Data** | **Purely Tabular CSV** — **ZERO images** exist in this dataset |
| **Number of Records** | 500 tabular rows |
| **Target Variable** | `used_before_expiry` (binary: 1 = consumed in time, 0 = wasted/discarded) |
| **Variables / Columns (15)** | `purchase_month`, `purchase_day_of_week`, `days_until_expiry`, `quantity`, `item_beverage`, `item_dairy`, `item_fruit`, `item_grain`, `item_meat`, storage flags (`storage_pantry`, `storage_refrigerator`, `storage_freezer`), `used_before_expiry` |
| **Image Dimensions** | N/A (no images) |

#### Target Analysis & Critical Findings:
1. **Does an actual shelf-life/expiry label exist?**
   - **NO.** The column `days_until_expiry` refers to the printed package date stamped by the manufacturer relative to purchase day. The target `used_before_expiry` records human household consumption behaviour (whether a family finished the product before tossing it).
2. **Suitability for Expiry Prediction in Cold Storage**:
   - **Unusable for biological cold storage degradation.** It does not capture temperature fluctuations, relative humidity, respiration rates, or physical product decay.
3. **Suitability for Freshness / Ripeness Prediction**:
   - **Unusable.** It contains no sensory, visual, or physiological freshness indicators.
4. **Where it could be useful in the wider system**:
   - Useful for a downstream **Inventory Waste Risk / Consumer Demand Propensity Model** (predicting which items are at risk of being discarded by end consumers before sale).
5. **Data Leakage & Methodological Risks**:
   - High risk of collinearity among one-hot encoded category and storage variables.
   - Small synthetic sample size (500 records) without timestamped longitudinal continuity.

---

## 3. Comparative Summary Matrix

| Metric / Dimension | Dataset 1: Banana Image Dataset (`saeraj`) | Dataset 2: Food Expiry Tracker (`prekshad2166`) | Cold Storage Target Architecture |
|---|---|---|---|
| **Data Modality** | Vision (RGB Images) + CSV | Tabular (Household records) | Multimodal (Images + IoT Sensor Telemetry) |
| **Total Records** | 96 images (12 specimens $\times$ 8 days) | 500 rows | Longitudinal Batch Observations |
| **Visual Classes** | Visual ripening stages | N/A (No images) | USDA 8-stage scale + 4 defect classes |
| **Actual Biological Shelf-Life?** | ❌ No (artificial $8 - \text{day}$ counter) | ❌ No (stamped packaging date) | ✅ Dynamic Remaining Shelf Life (RSL in Days) |
| **Environmental Telemetry?** | ❌ None (ambient photos) | ❌ None | ✅ Rolling Temp (°C), RH (%), Ethylene |
| **Best Utility in Project** | Vision Ripeness Feature Extractor | Demand / Waste Propensity Modeling | Unified Dynamic Expiry Prediction Engine |

---

## 4. Architectural Blueprint: Where the Expiry Model Integrates

To build an accurate, industry-grade **AI-Powered Smart Cold Storage Inventory & Expiry Management System**, the Expiry AI Model must not be a single monolithic script. It should operate as a **two-tier multimodal pipeline**:

```mermaid
flowchart TD
    subgraph S1 ["1. Cold Storage Intake & Monitoring"]
        CAM["Produce Camera / RGB Image Capture"]
        IOT["IoT Telemetry: Temp (°C), RH (%), Ethylene, Storage Days"]
    end

    subgraph S2 ["2. Expiry AI Model Pipeline"]
        subgraph M1 ["Model Stage 1: Computer Vision"]
            FE["Backbone: MobileNetV3 / EfficientNet"]
            RC["Ripeness Stage Classifier (USDA Stages 1-8)"]
            DC["Defect Detector (Bruise, Crown Rot, Chilling Injury)"]
        end

        subgraph M2 ["Model Stage 2: Kinetic Shelf-Life Engine"]
            KE["Arrhenius / Q10 Temperature-Dependence Kinetic Model"]
            GB["Gradient Boosted Survival Regressor (LightGBM/XGBoost)"]
            RSL["Predicted Dynamic RSL (Remaining Shelf Life in Days)"]
        end
    end

    subgraph S3 ["3. Smart Cold Storage Management (WMS)"]
        FEFO["Dynamic FEFO Dispatch (First-Expired, First-Out)"]
        ALR["Early Spoilage Alerting System"]
        DSC["Dynamic Markdowns & Quality Assurance Dashboard"]
    end

    CAM --> FE
    FE --> RC
    FE --> DC
    RC --> GB
    DC --> GB
    IOT --> KE
    KE --> GB
    GB --> RSL
    RSL --> FEFO
    RSL --> ALR
    RSL --> DSC
```

### 4.1 System Components & Integration Points

1. **Vision Inference Sub-Module (`src/models/vision/`)**:
   - Uses transfer learning (e.g., MobileNetV3 / EfficientNet-B0) fine-tuned on banana ripening stages.
   - Takes incoming produce images from storage bins $\rightarrow$ outputs probabilities for USDA Stages 1 through 8 and defect flags.
2. **Shelf-Life & Expiry Prediction Sub-Module (`src/models/expiry/`)**:
   - Takes:
     - Current visual ripeness stage (from Vision Model)
     - Cold room telemetry: rolling 24h temperature ($T$), relative humidity ($RH$), and exposure time ($t$)
     - Batch intake metadata: harvest-to-intake delay, supplier profile
   - Computes:
     - Temperature acceleration factor: $k(T) = k_{\text{ref}} \cdot Q_{10}^{(T - T_{\text{ref}})/10}$
     - Final Dynamic Remaining Shelf Life: $\text{RSL}_{\text{days}}$ with confidence intervals.
3. **Backend Cold Storage API (`src/api/`)**:
   - Endpoints:
     - `POST /api/v1/expiry/predict-image`: Single/batch produce image analysis.
     - `POST /api/v1/expiry/calculate-rsl`: Multimodal RSL calculation incorporating chamber telemetry.
     - `GET /api/v1/inventory/fefo-queue`: Real-time stock reordering by dynamic expiry priority.

---

## 5. Concrete Action Plan & Recommendations

1. **Avoid Target Mismatch**:
   - Do **NOT** train a regression model directly on `saeraj`'s `days_remaining` expecting it to work in cold storage.
   - Use `saeraj/banana-image-dataset` strictly to benchmark the **Ripeness Classification Backbone** (e.g., classifying Early Stage vs Mid Stage vs Overripe).
2. **Adopt the Standardized USDA 8-Stage Scale**:
   - Map external visual data to the 8-stage schema specified in `configs/banana_ripeness_scale.yaml`.
3. **Establish Specimen-Isolated Splits**:
   - Guarantee that all observations of any single physical produce specimen reside entirely within either Train, Validation, or Test. Never perform random item-level shuffles on longitudinal tracking images.
4. **Implement Kinetic Environmental Shelf-Life Logic**:
   - Combine visual stage outputs with standard postharvest biology equations (Arrhenius temperature coefficients) to adjust RSL dynamically when cold storage temperature fluctuates.
5. **Project Structure Setup**:
   - Construct the modular architecture in `d:\MRUDULA\Projects\AI mini project` with dedicated directories for preprocessing, vision models, kinetic shelf-life estimators, APIs, and test suites.

---
*Report generated and validated for the Expiry AI Model team.*
