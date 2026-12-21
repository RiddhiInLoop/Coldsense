import pandas as pd
import numpy as np
import joblib
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, accuracy_score
import os

# Define the LSTM class so we can load it
class DemandLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim):
        super(DemandLSTM, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

def calculate_demand_f1():
    print("\n=======================================================")
    print(" 1. DEMAND FORECASTING (High vs Low Volume)            ")
    print("=======================================================")
    
    X_test = pd.read_csv('data/processed/demand_banana/X_test.csv')
    y_test = pd.read_csv('data/processed/demand_banana/y_test.csv').squeeze('columns')
    
    # Classification logic: Is demand higher than the historical median?
    median_demand = y_test.median()
    y_true_class = (y_test > median_demand).astype(int)
    
    models = ['ridge_regression', 'random_forest', 'gradient_boosting', 'knn']
    
    print(f"{'Model Name':<25} | {'Accuracy (%)':<15} | {'F1 Score'}")
    print("-" * 55)
    
    for m in models:
        try:
            model = joblib.load(f'models/{m}_demand.pkl')
            preds = model.predict(X_test)
            y_pred_class = (preds > median_demand).astype(int)
            acc = accuracy_score(y_true_class, y_pred_class) * 100
            f1 = f1_score(y_true_class, y_pred_class)
            print(f"{m.replace('_', ' ').title():<25} | {acc:<15.2f} | {f1:.4f}")
        except Exception as e:
            pass

    # Deep Learning (LSTM)
    try:
        from sklearn.preprocessing import StandardScaler
        y_train = pd.read_csv('data/processed/demand_banana/y_train.csv').values
        y_scaler = StandardScaler()
        y_scaler.fit(y_train.reshape(-1, 1))
        
        X_test_np = X_test.values.reshape((X_test.shape[0], 1, X_test.shape[1]))
        X_test_t = torch.FloatTensor(X_test_np)
        
        lstm_model = DemandLSTM(X_test.shape[1], 64, 2, 1)
        lstm_model.load_state_dict(torch.load('models/deep_learning/lstm_demand.pth'))
        lstm_model.eval()
        
        with torch.no_grad():
            preds_scaled = lstm_model(X_test_t).numpy()
            preds = y_scaler.inverse_transform(preds_scaled).flatten()
            
        y_pred_class = (preds > median_demand).astype(int)
        acc = accuracy_score(y_true_class, y_pred_class) * 100
        f1 = f1_score(y_true_class, y_pred_class)
        print(f"{'LSTM (Deep Learning)':<25} | {acc:<15.2f} | {f1:.4f}")
    except Exception as e:
        print("LSTM error:", e)

def calculate_supply_f1():
    print("\n=======================================================")
    print(" 2. SUPPLY GAP (Shortage vs Surplus Prediction)        ")
    print("=======================================================")
    
    # Load Supply test data (recreating the test set from train_supply.py)
    df = pd.read_csv("data/raw/integrated_demand_supply_loss_cleaned.csv")
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)
    df = df[df['product_category'].str.contains('Banana', case=False, na=False)].copy()
    
    target_col = 'supply_gap_kg'
    df['day'] = df['date'].dt.day
    df['month'] = df['date'].dt.month
    df['dayofweek'] = df['date'].dt.dayofweek
    for lag in [1, 7, 14]:
        df[f'{target_col}_lag_{lag}'] = df[target_col].shift(lag)
    df = df.dropna(subset=[f'{target_col}_lag_14']).reset_index(drop=True)
    
    leaky_cols = [
        'supply_gap_kg', 'quantity_sold_kg', 'net_demand_kg', 'date',
        'demand_target_kg', 'quantity_ordered_kg', 'sales_revenue_inr',
        'supply_ordered_target_kg', 'inventory_value_inr', 'expired_inventory_value_inr',
        'wastage_cost_inr', 'combined_loss_kg', 'combined_loss_observed',
        'inventory_after_sales_est_kg', 'actual_wastage_kg', 'expired_quantity_kg',
        'near_expiry_quantity_kg'
    ]
    numeric_cols = [c for c in df.columns if df[c].dtype in [np.float64, np.int64, np.float32, np.int32]]
    features = [c for c in numeric_cols if c not in leaky_cols]
    
    n = len(df)
    val_end = int(n * 0.85)
    test_df = df.iloc[val_end:]
    
    X_test, y_test = test_df[features], test_df[target_col]
    
    imputer = joblib.load('models/supply/imputer.pkl')
    scaler = joblib.load('models/supply/scaler.pkl')
    
    X_test_scaled = scaler.transform(imputer.transform(X_test))
    
    # Classification logic: Is there a shortage (>0) or surplus (<=0)?
    y_true_class = (y_test > 0).astype(int)
    
    models = ['ridge_regression', 'random_forest', 'gradient_boosting']
    
    print(f"{'Model Name':<25} | {'Accuracy (%)':<15} | {'F1 Score'}")
    print("-" * 55)
    
    for m in models:
        try:
            model = joblib.load(f'models/supply/{m}_model.pkl')
            preds = model.predict(X_test_scaled)
            y_pred_class = (preds > 0).astype(int)
            acc = accuracy_score(y_true_class, y_pred_class) * 100
            f1 = f1_score(y_true_class, y_pred_class)
            print(f"{m.replace('_', ' ').title():<25} | {acc:<15.2f} | {f1:.4f}")
        except Exception as e:
            pass
            
if __name__ == "__main__":
    calculate_demand_f1()
    calculate_supply_f1()
    print("\nDone.")
