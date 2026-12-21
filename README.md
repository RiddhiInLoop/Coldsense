# ColdSense — AI-Powered Smart Cold Storage Management

An AI system for cold storage monitoring with two independent tracks:

- **Track A** — Freshness, shelf life, and spoilage prediction for 11 fruits using evidence-constrained synthetic simulation (HistGradientBoosting)
- **Track B** — Banana ripeness stage classification using real University of Bath sensor data (Random Forest, GroupKFold ~98.03%)
- **Sub-Module (`demand-loss-model` branch)** — Demand, Supply Gap & Loss Forecasting Engine ([view branch](https://github.com/RiddhiInLoop/Coldsense/tree/demand-loss-model))
- **Sub-Module (`expiry-prediction-model` branch)** — Multimodal AI-Powered Expiry Prediction & Dynamic Shelf-Life Engine ([view branch](https://github.com/RiddhiInLoop/Coldsense/tree/expiry-prediction-model))

---

## Project Structure

```
ColdSense/
├── src/                          # Core inference code
│   ├── freshness_predictor.py    # Track A main inference function
│   ├── predict_banana.py         # Track B main inference function
│   ├── feature_engineering.py   # Feature builder for Track A
│   ├── validation.py             # Input validation
│   ├── model_loader.py           # Model + params loader
│   └── explanations.py           # Human-readable output builder
│
├── models/                       # Saved Track A models
│   ├── freshness_regression/     # HistGB freshness model
│   ├── shelf_life_regression/    # HistGB shelf life model
│   └── spoilage_classification/  # HistGB spoilage classifier
│
├── banana_model/                 # Track B
│   ├── final_banana_model.joblib # Trained Random Forest
│   ├── final_banana_features.json
│   ├── training_ranges.json
│   └── final_banana_metadata.json
│
├── integration/                  # API layer
│   ├── api.py                    # FastAPI app (run with uvicorn)
│   ├── orchestrator.py           # Routes requests to Track A/B
│   └── router.py                 # Routing logic
│
├── dashboard/
│   └── index.html                # Full SPA dashboard (open in browser)
│
├── cold_storage_model/           # Track A training scripts
│   ├── step4_simulate.py         # Synthetic data generator
│   ├── step4_ml.py               # Model training
│   └── step4_design.md           # Design decisions
│
├── banana_model/
│   ├── step1_banana.py           # Data exploration
│   └── step2_banana_model.py     # Model training
│
├── tests/                        # Test suite
│   ├── test_freshness_predictor.py
│   └── test_predict_banana.py
│
├── documentation/                # Full technical docs
│   └── ColdSense_Complete_Technical_Documentation.md
│
├── fruit_params.csv              # Fruit parameters (temp, RH, shelf life, Q10)
├── run_all_tests.py              # Run all tests
├── check_status.py               # Verify project is working
└── ColdSense_TrackA_TrackB_Technical_DeepDive.docx  # Viva document
```

---

## How to Run

### 1. Install dependencies
```bash
pip install fastapi uvicorn scikit-learn joblib numpy pandas
```

### 2. Start the API
```bash
cd d:\Ai_project
uvicorn integration.api:app --port 8002
```

### 3. Open the dashboard
Open `dashboard/index.html` in Chrome or Edge.
API URL is pre-set to `http://127.0.0.1:8002`.

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Check API status |
| POST | `/batch/register` | Register batch, get expiry estimate |
| POST | `/batch/monitor` | Run AI prediction on stored batch |
| GET | `/batch/{batch_id}` | Get stored batch profile |

### Example — Track A prediction
```bash
curl -X POST http://127.0.0.1:8002/batch/monitor \
  -H "Content-Type: application/json" \
  -d '{"product":"Banana","batch_id":"B001","temp_c":13.5,"storage_hour":72,"humidity_pct":88}'
```

---

## Models

| Track | Algorithm | Task | Performance |
|-------|-----------|------|-------------|
| A | HistGradientBoosting | Freshness regression | R²=0.9919, MAE=1.67d |
| A | HistGradientBoosting | Shelf life regression | R²=0.9910 |
| A | HistGradientBoosting | Spoilage classification | F1=0.98 |
| B | Random Forest | Banana ripeness (stage 1-5) | Accuracy~98.03% (GroupKFold) |

> **Note:** Track A metrics are on synthetic data. Not validated on real fruit quality measurements.

---

## Important Disclaimers

- Track A is trained on **synthetic simulation data** using Q10-based degradation equations. It is a **prototype**, not a production system.
- Track B is trained on **real University of Bath banana sensor data** and is scientifically validated.
- Q10=2.5 is assumed for 8/11 fruits (FAO midpoint). Only Banana (2.23), Apple (2.334), Mango (5.049) have published values.

---

## Tech Stack

- **Backend:** Python 3.11, FastAPI, uvicorn
- **ML:** scikit-learn (HistGradientBoosting, RandomForest)
- **Frontend:** Vanilla HTML/CSS/JS, Chart.js
- **Data:** NumPy, Pandas
- **Serialisation:** joblib
