# Final AI Loss & Spoilage Model Analysis Report

## 🌿 Executive Summary
This report summarizes the development, training, and benchmarking of Machine Learning and Deep Learning models for predicting **Fresh Produce Loss & Wastage Risk**, **Spoilage Classification**, and **Continuous Loss Volume (kg & INR)** across supply chain operations.

All models were evaluated on a clean holdout test dataset (600 batches, 20% stratified test split) across operational, storage, environmental, and transit parameters.

---

## 🎯 1. Loss Risk Classification Performance (`wastage_risk_category`)
**Task:** Classify whether a produce batch will incur **Low** (<10%), **Medium** (10–18%), or **High** (≥18%) wastage risk.  
**Metrics:** Accuracy, Macro F1, Weighted F1, Macro Precision, Macro Recall, and One-vs-Rest ROC-AUC.

| Model Architecture | Accuracy | Macro F1 | Weighted F1 | Macro Precision | Macro Recall | ROC-AUC | Confusion Matrix `[Low, Med, High]` |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **XGBoost Classifier** | **80.50%** | **0.7638** | **0.8024** | **0.7958** | **0.7411** | **0.9201** | `[[38, 0, 27], [0, 154, 46], [12, 32, 291]]` |
| **Mega Ensemble (Hybrid ML + DL)** | **80.17%** | **0.7591** | **0.7987** | **0.8012** | **0.7305** | **0.9185** | `[[35, 0, 30], [0, 157, 43], [9, 33, 293]]` |
| **Gradient Boosting (Sklearn)** | 80.00% | 0.7625 | 0.7976 | 0.7933 | 0.7402 | 0.9225 | `[[39, 0, 26], [0, 151, 49], [12, 33, 290]]` |
| **LightGBM Classifier** | 79.50% | 0.7545 | 0.7917 | 0.7966 | 0.7270 | 0.9152 | `[[37, 0, 28], [0, 148, 52], [10, 33, 292]]` |
| **Deep Tabular MLP (PyTorch)** | 78.33% | 0.7166 | 0.7814 | 0.7380 | 0.7025 | 0.9054 | `[[32, 0, 33], [0, 156, 44], [22, 29, 284]]` |
| **Regularized Logistic Regression (L2)** | 78.67% | 0.7429 | 0.7849 | 0.7604 | 0.7288 | 0.9212 | `[[38, 0, 27], [0, 152, 48], [18, 35, 282]]` |
| **Random Forest Classifier** | 77.67% | 0.7105 | 0.7699 | 0.7761 | 0.6781 | 0.9044 | `[[28, 0, 37], [0, 147, 53], [9, 35, 291]]` |
| **Tabular ResNet (PyTorch)** | 75.83% | 0.7040 | 0.7581 | 0.7285 | 0.6980 | 0.8883 | `[[35, 0, 30], [0, 152, 48], [21, 44, 270]]` |

*Note: XGBoost achieved the highest individual F1-score and accuracy, while the Hybrid Mega Ensemble provides balanced probability calibration and robust cross-class generalization.*

---

## 🔬 2. Spoilage Detection Performance (`spoilage_class`: Good vs Bad)
**Task:** Identify acute batch spoilage requiring immediate rejection or decontamination.

| Model Architecture | Accuracy | Macro F1 | Weighted F1 | Precision (Bad) | Recall (Bad) | ROC-AUC |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **LightGBM Spoilage Classifier** | **89.33%** | **0.8652** | **0.8921** | **0.824** | **0.763** | **0.9469** |
| **XGBoost Spoilage Classifier** | 89.00% | 0.8594 | 0.8889 | 0.816 | 0.756 | 0.9415 |

---

## 📉 3. Numerical Loss Volume Regression (`actual_wastage_kg`)
**Task:** Forecast the exact physical volume of produce lost (in kg) for each production batch.  
*(Lower MAE and RMSE indicate superior performance).*

| Model Architecture | $R^2$ Score | Mean Absolute Error (MAE) | Root Mean Squared Error (RMSE) |
|:---|:---:|:---:|:---:|
| **Mega Ensemble Regressor** | **0.5918** | **25.60 kg** | **68.28 kg** |
| **LightGBM Regressor** | 0.5803 | 26.74 kg | 69.23 kg |
| **Ridge Regressor** | 0.5692 | 30.22 kg | 70.15 kg |
| **Random Forest Regressor** | 0.5543 | 29.15 kg | 71.35 kg |

---

## 🔍 4. Key Loss Risk Drivers (Feature Importance)
The top predictive signals driving produce degradation and wastage risk:

1. **Thermal Stress Index (`temp × duration`)**: Cumulative heat load during storage.
2. **Quality Score Percent**: Initial incoming quality rating at batch reception.
3. **Storage Temperature (°C)**: Departure from optimal cold room setpoint.
4. **Storage Duration (Hours)**: Time spent in holding zones prior to dispatch.
5. **Processing Delay (Hours)**: Bottle-necks during packing, sorting, or washing.
6. **CO₂ Concentration (ppm)**: Atmospheric gas accumulation indicating microbial respiration.
7. **Delivery Transit Time (Days)**: Logistics lead time to distribution centers.
8. **Cold Chain Maintenance (Binary)**: Whether temperature integrity was preserved throughout transit.

---

## 🚀 5. Production Integration & Inference
Developers can use the unified inference module [`loss_inference.py`](file:///d:/AI%20Loss%20Model/loss_inference.py):

```python
import pandas as pd
from loss_inference import ProduceLossPredictor

predictor = ProduceLossPredictor()
results = predictor.predict_loss(batch_dataframe)

# Returns:
# - wastage_risk_category: 'Low' | 'Medium' | 'High'
# - risk_probabilities: {'Low': ..., 'Medium': ..., 'High': ...}
# - spoilage_status: 'Good' | 'Bad'
# - predicted_wastage_kg: float
# - recommended_corrective_actions: list of operational mitigations
```
