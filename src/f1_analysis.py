import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score

# 1. Evaluate Demand Models (Classification: High Demand vs Low Demand)
print("=== DEMAND: High vs Low Volume Prediction ===")
X_test = pd.read_csv('data/processed/demand_banana/X_test.csv')
y_test = pd.read_csv('data/processed/demand_banana/y_test.csv').squeeze('columns')

# Define "High Demand" as being above the historical median
median_demand = y_test.median()
y_true_class = (y_test > median_demand).astype(int)

demand_models = ['ridge_regression', 'random_forest', 'gradient_boosting']
for m in demand_models:
    model = joblib.load(f'models/{m}_demand.pkl')
    preds = model.predict(X_test)
    y_pred_class = (preds > median_demand).astype(int)
    
    f1 = f1_score(y_true_class, y_pred_class)
    acc = accuracy_score(y_true_class, y_pred_class)
    print(f"{m.replace('_', ' ').title()}:")
    print(f"  Accuracy: {acc*100:.2f}%, F1 Score: {f1:.4f}")

# 2. Re-read Demand Metrics to show comparison
print("\n=== COMPLETE DEMAND REGRESSION COMPARISON ===")
df_demand = pd.read_csv('reports/demand_model_comparison.csv')
print(df_demand.to_string(index=False))
