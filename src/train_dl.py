import pandas as pd
import numpy as np
import os
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib

def wape(y_true, y_pred):
    return np.sum(np.abs(y_true - y_pred)) / np.sum(y_true)

class DemandLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim):
        super(DemandLSTM, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        # LSTM layer expects input of shape (batch, seq_len, features)
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        # Fully connected layer
        self.fc = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x):
        out, (hn, cn) = self.lstm(x)
        # We only need the output from the last time step
        out = self.fc(out[:, -1, :])
        return out

def load_data():
    data_dir = "data/processed/demand_banana"
    X_train = pd.read_csv(f"{data_dir}/X_train.csv").values
    y_train = pd.read_csv(f"{data_dir}/y_train.csv").values.flatten()
    X_test = pd.read_csv(f"{data_dir}/X_test.csv").values
    y_test = pd.read_csv(f"{data_dir}/y_test.csv").values.flatten()
    
    # Reshape for LSTM: (batch_size, sequence_length, num_features)
    # Since our features already contain lags, we treat the whole row as 1 timestep of rich features
    X_train = X_train.reshape((X_train.shape[0], 1, X_train.shape[1]))
    X_test = X_test.reshape((X_test.shape[0], 1, X_test.shape[1]))
    
    return X_train, y_train, X_test, y_test

def train_and_evaluate():
    print("--- Training Deep Learning (LSTM) Model for Demand ---")
    X_train, y_train, X_test, y_test = load_data()
    
    from sklearn.preprocessing import StandardScaler
    y_scaler = StandardScaler()
    y_train_scaled = y_scaler.fit_transform(y_train.reshape(-1, 1))
    
    # Convert to PyTorch tensors
    X_train_t = torch.FloatTensor(X_train)
    y_train_t = torch.FloatTensor(y_train_scaled)
    X_test_t = torch.FloatTensor(X_test)
    
    # Hyperparameters
    input_dim = X_train.shape[2]
    hidden_dim = 64
    num_layers = 2
    output_dim = 1
    learning_rate = 0.01
    epochs = 300  # Increased epochs
    
    model = DemandLSTM(input_dim, hidden_dim, num_layers, output_dim)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Training Loop
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        outputs = model(X_train_t)
        loss = criterion(outputs, y_train_t)
        loss.backward()
        optimizer.step()
        
        if (epoch+1) % 50 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}')
            
    # Evaluation
    model.eval()
    with torch.no_grad():
        test_preds_scaled = model(X_test_t).numpy()
        test_preds = y_scaler.inverse_transform(test_preds_scaled).flatten()
        
    mae = mean_absolute_error(y_test, test_preds)
    rmse = np.sqrt(mean_squared_error(y_test, test_preds))
    wape_score = wape(y_test, test_preds)
    
    print("\nLSTM Evaluation Results (Test Set):")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"WAPE: {wape_score:.4f}")
    
    # Save Model
    os.makedirs('models/deep_learning', exist_ok=True)
    torch.save(model.state_dict(), 'models/deep_learning/lstm_demand.pth')
    print("\nModel saved to models/deep_learning/lstm_demand.pth")
    
    # Update Reports
    results_path = 'reports/demand_model_comparison.csv'
    if os.path.exists(results_path):
        results_df = pd.read_csv(results_path)
        
        # Remove old LSTM entry if it exists
        results_df = results_df[results_df['Model'] != 'LSTM (Deep Learning)']
        
        # Add new result
        new_row = pd.DataFrame([{
            'Model': 'LSTM (Deep Learning)',
            'MAE': mae,
            'RMSE': rmse,
            'WAPE': wape_score
        }])
        results_df = pd.concat([results_df, new_row], ignore_index=True)
        results_df.to_csv(results_path, index=False)
        print("Updated reports/demand_model_comparison.csv")

if __name__ == "__main__":
    train_and_evaluate()
