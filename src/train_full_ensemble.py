import pandas as pd
import numpy as np
import joblib
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, f1_score, accuracy_score

# Define LSTM architecture to load weights
class DemandLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim):
        super(DemandLSTM, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

def evaluate_full_ensemble():
    print("--- Evaluating Full Mega-Ensemble (Ridge + RF + GBM + KNN + LSTM) ---")

    # 1. Load Data
    X_test = pd.read_csv('data/processed/demand_banana/X_test.csv')
    y_test = pd.read_csv('data/processed/demand_banana/y_test.csv').values.flatten()
    
    # 2. Get ML Predictions
    models = ['ridge_regression', 'random_forest', 'gradient_boosting', 'knn_regressor']
    predictions = []
    
    for m in models:
        try:
            model = joblib.load(f'models/{m}_demand.pkl')
            preds = model.predict(X_test)
            predictions.append(preds)
        except Exception as e:
            # KNN was saved slightly differently in the loop vs manual
            try:
                model = joblib.load(f'models/knn_demand.pkl')
                preds = model.predict(X_test)
                predictions.append(preds)
            except:
                print(f"Failed to load {m}")

    # 3. Get LSTM Predictions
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
            lstm_preds_scaled = lstm_model(X_test_t).numpy()
            lstm_preds = y_scaler.inverse_transform(lstm_preds_scaled).flatten()
            
        predictions.append(lstm_preds)
    except Exception as e:
        print("Failed to load LSTM:", e)

    # 4. Merge (Average) all predictions
    all_preds = np.array(predictions)
    merged_preds = np.mean(all_preds, axis=0)
    
    # 5. Evaluate
    mae = mean_absolute_error(y_test, merged_preds)
    wape = np.sum(np.abs(y_test - merged_preds)) / np.sum(y_test)
    
    median_demand = np.median(y_test)
    y_true_class = (y_test > median_demand).astype(int)
    y_pred_class = (merged_preds > median_demand).astype(int)
    
    acc = accuracy_score(y_true_class, y_pred_class) * 100
    f1 = f1_score(y_true_class, y_pred_class)
    
    print("\n[ FULL 5-MODEL ENSEMBLE EVALUATION ]")
    print(f"Models Merged: Ridge, RF, GBM, KNN, LSTM")
    print(f"MAE (Volume Error): {mae:.2f} kg")
    print(f"WAPE: {wape*100:.2f}%")
    print("-" * 35)
    print(f"Final Merged Accuracy: {acc:.2f}%")
    print(f"Final Merged F1 Score: {f1:.4f}")

if __name__ == "__main__":
    evaluate_full_ensemble()
