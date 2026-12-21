# ColdSense: Demand, Supply Gap & Loss Forecasting Engine

> **Sub-Module:** Demand, Supply Gap & Loss/Spoilage Forecasting  
> **Repository:** [RiddhiInLoop/Coldsense](https://github.com/RiddhiInLoop/Coldsense)  
> **Branch:** `demand-loss-model`  
> **Related Branches:** [`main`](https://github.com/RiddhiInLoop/Coldsense/tree/main) | [`expiry-prediction-model`](https://github.com/RiddhiInLoop/Coldsense/tree/expiry-prediction-model)

---

## 📌 Overview

This branch contains the trained Machine Learning and Deep Learning models, training pipelines, evaluation reports, and inference wrappers for **ColdSense**'s **Demand Forecasting**, **Supply Gap Prediction**, and **Produce Loss & Spoilage Risk** modules.

---

## 📊 Model Performance Summary

### 1. Demand & Supply Gap Forecasting (`src/inference.py` — `ProducePredictor`)
Evaluated on a strict chronological test split (see `reports/demand_model_comparison.csv` & `reports/supply_model_comparison.csv`):
* **Demand Forecasting (`quantity_sold_kg`):**
  * **Ridge Regression:** `MAE = 27.11 kg`, `RMSE = 32.95 kg`, `WAPE = 5.32%` (best)
  * **Gradient Boosting:** `MAE = 28.18 kg`, `WAPE = 5.54%`
  * **Random Forest:** `MAE = 29.19 kg`, `WAPE = 5.73%`
  * **KNN Regressor:** `MAE = 35.61 kg` | **LSTM:** `MAE = 39.09 kg`
* **Supply Gap Forecasting (`supply_gap_kg`):**
  * **Ridge Regression:** `MAE = 10.51 kg`, `RMSE = 12.53 kg`, `WAPE = 47.84%`
  * **Random Forest:** `MAE = 10.53 kg` | **Gradient Boosting:** `MAE = 10.83 kg`

### 2. Loss Risk, Spoilage & Wastage Volume (`loss_inference.py` — `ProduceLossPredictor`)
Evaluated on a 600-batch stratified holdout split across 58 features (see `LOSS_MODEL_FINAL_REPORT.md` & `reports/LOSS_MODEL_METRICS.json`):
* **Loss Risk Classification (`Low` <10%, `Medium` 10–18%, `High` ≥18%):**
  * **XGBoost Classifier:** `80.50%` Accuracy, `0.7638` Macro F1, `0.9201` ROC-AUC
  * **Mega Ensemble (Hybrid ML + DL):** `80.17%` Accuracy, `0.7591` Macro F1, `0.9185` ROC-AUC
* **Spoilage Detection (`Good` vs `Bad`):**
  * **LightGBM Classifier:** `89.33%` Accuracy, `0.8652` Macro F1, `0.9469` ROC-AUC
* **Loss Volume Regression (`actual_wastage_kg`):**
  * **Mega Ensemble Regressor:** `R² = 0.5918`, `MAE = 25.60 kg`, `RMSE = 68.28 kg`

---

## 📁 Repository Structure

```text
├── app.py                                        # Application entry point
├── loss_inference.py                             # ProduceLossPredictor inference wrapper
├── train_loss_models.py                          # Loss & spoilage model training script
├── LOSS_MODEL_FINAL_REPORT.md                    # Detailed loss & spoilage benchmark report
├── HANDOFF.md                                    # Backend integration guide for Demand & Supply
├── data/
│   ├── fresh_produce_wastage_dataset.csv         # 3,000 rows × 34 cols
│   ├── integrated_demand_supply_loss_cleaned.csv # 5,480 rows × 59 cols
│   ├── raw/demand_supply_training_dataset.csv    # 5,480 rows × 19 cols
│   └── processed/demand_banana/                  # Chronological train/val/test splits
├── demand_next_day_training_dataset.csv          # 5,335 rows × 15 cols
├── Inventory Management E-Grocery - InventoryData.csv # 1,000 rows × 37 cols
├── models/                                       # Saved .joblib, .pt, .pkl, .pth weights & scalers
├── reports/                                      # Metrics JSON/CSV & confusion matrix plots
└── src/                                          # Demand, supply, spoilage & ensemble training scripts
```
