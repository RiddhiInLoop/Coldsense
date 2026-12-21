import pandas as pd
import numpy as np
import os
import joblib
import json
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

def train_spoilage_model():
    print("Training Spoilage Risk Model...")
    df = pd.read_csv("data/raw/fresh_produce_wastage_dataset.csv")
    
    # Filter for Banana (if available, else use all fruits for generalized spoilage)
    if df['product_type'].str.contains('Banana', case=False).any():
        df = df[df['product_type'].str.contains('Banana', case=False)].copy()
    
    target_col = 'wastage_percent'
    
    # Features derived from the IoT architecture diagram
    features = [
        'storage_temperature_celsius', 
        'humidity_percent', 
        'storage_duration_hours',
        'co2_concentration_ppm',
        'light_exposure_lux',
        'processing_delay_hours'
    ]
    
    # Drop rows without the target
    df = df.dropna(subset=[target_col, *features]).reset_index(drop=True)
    
    if len(df) < 10:
        print("Not enough data to train a robust spoilage model. Skipping.")
        return
        
    X = df[features]
    y = df[target_col]
    
    # Split
    train_end = int(len(df) * 0.8)
    X_train, y_train = X.iloc[:train_end], y.iloc[:train_end]
    X_test, y_test = X.iloc[train_end:], y.iloc[train_end:]
    
    # Impute & Scale
    imputer = SimpleImputer(strategy='median')
    X_train_imp = imputer.fit_transform(X_train)
    X_test_imp = imputer.transform(X_test)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_imp)
    X_test_scaled = scaler.transform(X_test_imp)
    
    # Train robust Random Forest for Spoilage
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)
    preds = model.predict(X_test_scaled)
    
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    
    # Save Model & Transformers
    os.makedirs('models/spoilage', exist_ok=True)
    joblib.dump(model, 'models/spoilage/rf_spoilage_model.pkl')
    joblib.dump(imputer, 'models/spoilage/imputer.pkl')
    joblib.dump(scaler, 'models/spoilage/scaler.pkl')
    
    # Metadata
    metadata = {
        "target": target_col,
        "features_used": features,
        "test_mae": mae,
        "test_r2": r2
    }
    with open('models/spoilage/spoilage_meta.json', 'w') as f:
        json.dump(metadata, f, indent=4)
        
    print(f"Spoilage Model Trained! MAE: {mae:.2f}%, R2: {r2:.2f}")

if __name__ == "__main__":
    train_spoilage_model()
