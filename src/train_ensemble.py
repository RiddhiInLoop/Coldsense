import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import VotingRegressor, RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, f1_score, accuracy_score

def wape(y_true, y_pred):
    return np.sum(np.abs(y_true - y_pred)) / np.sum(y_true)

def train_ensemble():
    print("--- Training Mega Ensemble Model (Ridge + RF + GBM + KNN) ---")

    # Load Data
    X_train = pd.read_csv('data/processed/demand_banana/X_train.csv')
    y_train = pd.read_csv('data/processed/demand_banana/y_train.csv').values.flatten()
    X_test = pd.read_csv('data/processed/demand_banana/X_test.csv')
    y_test = pd.read_csv('data/processed/demand_banana/y_test.csv').values.flatten()

    # Define base models
    ridge = Ridge(alpha=1.0)
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    gbm = GradientBoostingRegressor(n_estimators=100, random_state=42)
    knn = KNeighborsRegressor(n_neighbors=5)

    # Create Ensemble (Voting Regressor averages the predictions of all 4)
    ensemble = VotingRegressor(estimators=[
        ('ridge', ridge),
        ('rf', rf),
        ('gbm', gbm),
        ('knn', knn)
    ])

    # Train Ensemble
    ensemble.fit(X_train, y_train)

    # Predict
    preds = ensemble.predict(X_test)

    # 1. Regression Metrics
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    wape_score = wape(y_test, preds)

    # 2. Classification Metrics (F1 / Accuracy)
    median_demand = np.median(y_test)
    y_true_class = (y_test > median_demand).astype(int)
    y_pred_class = (preds > median_demand).astype(int)

    acc = accuracy_score(y_true_class, y_pred_class) * 100
    f1 = f1_score(y_true_class, y_pred_class)

    # Save Model
    joblib.dump(ensemble, 'models/ensemble_voting_demand.pkl')

    # Print Results
    print("\n[ ENSEMBLE MODEL EVALUATION ]")
    print(f"MAE (Error): {mae:.2f} kg")
    print(f"WAPE (Volume Error): {wape_score*100:.2f}%")
    print("-" * 30)
    print(f"Trend Accuracy: {acc:.2f}%")
    print(f"Trend F1 Score: {f1:.4f}")

if __name__ == "__main__":
    train_ensemble()
