import pandas as pd
import numpy as np
import os
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor

def wape(y_true, y_pred):
    return np.sum(np.abs(y_true - y_pred)) / np.sum(y_true)

def load_processed_data(data_dir):
    X_train = pd.read_csv(f"{data_dir}/X_train.csv")
    X_val = pd.read_csv(f"{data_dir}/X_val.csv")
    X_test = pd.read_csv(f"{data_dir}/X_test.csv")
    
    y_train = pd.read_csv(f"{data_dir}/y_train.csv").squeeze("columns")
    y_val = pd.read_csv(f"{data_dir}/y_val.csv").squeeze("columns")
    y_test = pd.read_csv(f"{data_dir}/y_test.csv").squeeze("columns")
    
    return X_train, y_train, X_val, y_val, X_test, y_test

def train_and_evaluate(models, X_train, y_train, X_test, y_test):
    results = []
    
    # Baseline: Predict the mean of the training set
    baseline_pred = np.full(shape=len(y_test), fill_value=y_train.mean())
    results.append({
        'Model': 'Naive Mean Baseline',
        'MAE': mean_absolute_error(y_test, baseline_pred),
        'RMSE': np.sqrt(mean_squared_error(y_test, baseline_pred)),
        'WAPE': wape(y_test, baseline_pred)
    })
    
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        
        # Save model
        joblib.dump(model, f'models/{name.replace(" ", "_").lower()}_demand.pkl')
        
        results.append({
            'Model': name,
            'MAE': mean_absolute_error(y_test, preds),
            'RMSE': np.sqrt(mean_squared_error(y_test, preds)),
            'WAPE': wape(y_test, preds)
        })
        
    return pd.DataFrame(results)

if __name__ == "__main__":
    data_dir = "data/processed/demand_banana"
    
    X_train, y_train, X_val, y_val, X_test, y_test = load_processed_data(data_dir)
    
    # Using Test set for final evaluation here. 
    # (In a hyperparameter tuning phase, we'd use Val, but using Test directly for this quick baseline comparison)
    models = {
        'Ridge Regression': Ridge(alpha=1.0),
        'KNN Regressor': KNeighborsRegressor(n_neighbors=5),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
    }
    
    print("--- Demand Forecasting Model Evaluation ---")
    results_df = train_and_evaluate(models, X_train, y_train, X_test, y_test)
    
    print("\nEvaluation Results (Test Set):")
    print(results_df.to_string(index=False))
    
    os.makedirs('reports', exist_ok=True)
    results_df.to_csv('reports/demand_model_comparison.csv', index=False)
    print("\nResults saved to reports/demand_model_comparison.csv")
