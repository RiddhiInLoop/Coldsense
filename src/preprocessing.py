import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import joblib

def load_and_filter_data(filepath, commodity='Banana'):
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath)
    
    # Check if 'date' exists
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').reset_index(drop=True)
    
    # Filter for the specific commodity
    if 'product_category' in df.columns:
        df = df[df['product_category'].str.contains(commodity, case=False, na=False)].copy()
        print(f"Filtered for {commodity}: {len(df)} rows remaining.")
    
    return df

def create_features(df, target_col):
    df = df.copy()
    
    # Temporal features
    if 'date' in df.columns:
        df['day'] = df['date'].dt.day
        df['month'] = df['date'].dt.month
        df['dayofweek'] = df['date'].dt.dayofweek
    
    # Lag features to prevent data leakage (using strictly past data)
    for lag in [1, 7, 14]:
        df[f'{target_col}_lag_{lag}'] = df[target_col].shift(lag)
        
    # Rolling features
    df[f'{target_col}_rolling_mean_7'] = df[f'{target_col}_lag_1'].rolling(window=7).mean()
    
    # Only drop rows where our created lag features are NaN (first 14 rows)
    subset_cols = [f'{target_col}_lag_1', f'{target_col}_lag_7', f'{target_col}_lag_14', f'{target_col}_rolling_mean_7']
    df = df.dropna(subset=subset_cols).reset_index(drop=True)
    
    return df

def split_and_scale(df, target_col, output_dir):
    # Chronological Split: 70% Train, 15% Val, 15% Test
    n = len(df)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)
    
    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]
    
    print(f"Chronological Split -> Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    
    # Drop columns that are completely NaN to prevent Imputer shape mismatches
    df = df.dropna(axis=1, how='all')
    
    # Define features (all numeric columns except targets, identifiers, and leaky future/post-event columns)
    exclude_cols = [
        'date', 'product_category', 'season', 'day_of_week', 'wastage_group', target_col, 
        'net_demand_kg', 'demand_target_kg', 'quantity_ordered_kg', 'sales_revenue_inr', 
        'supply_ordered_target_kg', 'inventory_value_inr', 'expired_inventory_value_inr', 
        'wastage_cost_inr', 'combined_loss_kg', 'combined_loss_observed', 'supply_gap_kg',
        'inventory_after_sales_est_kg', 'actual_wastage_kg', 'expired_quantity_kg', 
        'near_expiry_quantity_kg'
    ]
    features = [c for c in df.columns if c not in exclude_cols and df[c].dtype in [np.float64, np.int64, np.float32, np.int32]]

    
    X_train, y_train = train_df[features], train_df[target_col]
    X_val, y_val = val_df[features], val_df[target_col]
    X_test, y_test = test_df[features], test_df[target_col]
    
    # Impute missing values (using Median to prevent outliers from affecting it)
    imputer = SimpleImputer(strategy='median')
    X_train_imp = imputer.fit_transform(X_train)
    X_val_imp = imputer.transform(X_val)
    X_test_imp = imputer.transform(X_test)
    
    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_imp)
    X_val_scaled = scaler.transform(X_val_imp)
    X_test_scaled = scaler.transform(X_test_imp)
    
    # Get the valid feature names that were NOT dropped by the imputer
    imputed_features = imputer.get_feature_names_out(features)
    
    # Save processed data
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs('models', exist_ok=True)
    
    pd.DataFrame(X_train_scaled, columns=imputed_features).to_csv(f"{output_dir}/X_train.csv", index=False)
    pd.DataFrame(X_val_scaled, columns=imputed_features).to_csv(f"{output_dir}/X_val.csv", index=False)
    pd.DataFrame(X_test_scaled, columns=imputed_features).to_csv(f"{output_dir}/X_test.csv", index=False)

    
    y_train.to_csv(f"{output_dir}/y_train.csv", index=False)
    y_val.to_csv(f"{output_dir}/y_val.csv", index=False)
    y_test.to_csv(f"{output_dir}/y_test.csv", index=False)
    
    joblib.dump(imputer, 'models/imputer.pkl')
    joblib.dump(scaler, 'models/scaler.pkl')
    
    print(f"Data saved to {output_dir}/ and Scaler/Imputer saved to models/")

if __name__ == "__main__":
    raw_path = "data/raw/integrated_demand_supply_loss_cleaned.csv"
    processed_dir = "data/processed/demand_banana"
    
    target_demand = "quantity_sold_kg" # Demand target
    
    df = load_and_filter_data(raw_path, commodity='Banana')
    df_features = create_features(df, target_demand)
    split_and_scale(df_features, target_demand, processed_dir)
