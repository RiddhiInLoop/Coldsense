import pandas as pd
import numpy as np
import os
import joblib
import json
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

def wape(y_true, y_pred):
    return np.sum(np.abs(y_true - y_pred)) / np.sum(y_true)

def prepare_and_train_supply():
    print("Preparing Pure Supply Data (No Loss/Wastage)...")
    df = pd.read_csv("data/raw/integrated_demand_supply_loss_cleaned.csv")
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)
    
    # Filter for Banana
    df = df[df['product_category'].str.contains('Banana', case=False, na=False)].copy()
    
    # Target: supply_gap_kg
    target_col = 'supply_gap_kg'
    
    # Temporal Features
    df['day'] = df['date'].dt.day
    df['month'] = df['date'].dt.month
    df['dayofweek'] = df['date'].dt.dayofweek
    
    # Lag the target
    for lag in [1, 7, 14]:
        df[f'{target_col}_lag_{lag}'] = df[target_col].shift(lag)
        
    df = df.dropna(subset=[f'{target_col}_lag_14']).reset_index(drop=True)
    
    # Define features (Excluding all targets, identifiers, and post-event leaky columns)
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
    
    # Chronological Split
    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)
    
    train_df = df.iloc[:train_end]
    test_df = df.iloc[val_end:]
    
    X_train, y_train = train_df[features], train_df[target_col]
    X_test, y_test = test_df[features], test_df[target_col]
    
    # Impute & Scale
    imputer = SimpleImputer(strategy='median')
    X_train_imp = imputer.fit_transform(X_train)
    X_test_imp = imputer.transform(X_test)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_imp)
    X_test_scaled = scaler.transform(X_test_imp)
    
    # Save transformers
    os.makedirs('models/supply', exist_ok=True)
    joblib.dump(imputer, 'models/supply/imputer.pkl')
    joblib.dump(scaler, 'models/supply/scaler.pkl')
    
    # Export Metadata tracking (Following Coldsense Repository Format)
    metadata = {
        "target": target_col,
        "training_samples": len(X_train),
        "test_samples": len(X_test),
        "features_used": features
    }
    with open('models/supply/training_data_meta.json', 'w') as f:
        json.dump(metadata, f, indent=4)
    
    # Train Models
    models = {
        'Ridge Regression': Ridge(alpha=1.0),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
    }
    
    results = []
    print("--- Pure Supply Gap Forecasting ---")
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)
        
        # Save model (Following Coldsense .pkl convention)
        joblib.dump(model, f'models/supply/{name.replace(" ", "_").lower()}_model.pkl')
        
        results.append({
            'Model': name,
            'MAE': mean_absolute_error(y_test, preds),
            'RMSE': np.sqrt(mean_squared_error(y_test, preds)),
            'WAPE': wape(y_test, preds)
        })
        
    results_df = pd.DataFrame(results)
    
    # Generate Coldsense-style Markdown Report
    os.makedirs('reports', exist_ok=True)
    with open('reports/SUPPLY_MODEL_METRICS.md', 'w') as f:
        f.write("# Supply Model Evaluation Metrics\n\n")
        f.write(f"**Target:** `{target_col}`\n\n")
        f.write("### Test Set Performance\n\n")
        f.write(results_df.to_markdown(index=False))
        f.write("\n\n### Features Included\n")
        f.write(", ".join([f"`{feat}`" for feat in features]))
        
    results_df.to_csv('reports/supply_model_comparison.csv', index=False)
    print("Saved models, metadata, and markdown reports.")

if __name__ == "__main__":
    prepare_and_train_supply()
