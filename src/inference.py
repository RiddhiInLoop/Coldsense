import joblib
import pandas as pd
import numpy as np

class ProducePredictor:
    """
    Unified Inference Engine for Demand & Supply Forecasting.
    Designed for seamless integration by Backend developers.
    """
    def __init__(self, models_dir='models'):
        self.models_dir = models_dir
        self.demand_model = None
        self.supply_model = None
        self._load_models()
        
    def _load_models(self):
        # 1. Load Demand Dependencies
        self.demand_model = joblib.load(f'{self.models_dir}/ridge_regression_demand.pkl')
        self.demand_scaler = joblib.load(f'{self.models_dir}/scaler.pkl')
        self.demand_imputer = joblib.load(f'{self.models_dir}/imputer.pkl')

    def predict_demand(self, features_df):
        """
        Predicts Expected Demand (quantity_sold_kg).
        Expects a DataFrame containing historical lag features.
        """
        imp = self.demand_imputer.transform(features_df)
        scaled = self.demand_scaler.transform(imp)
        return self.demand_model.predict(scaled)
        
    def predict_supply_gap(self, predicted_demand_kg, available_inventory_kg):
        """
        Calculates Supply Shortage/Surplus deterministically.
        As proven by data analysis, ML is redundant for this step once Demand is forecast.
        Returns positive value for Shortage, negative/zero for Surplus.
        """
        return predicted_demand_kg - available_inventory_kg

if __name__ == "__main__":
    print("--- Demand & Supply API Wrapper Initialized ---")
    predictor = ProducePredictor()
    print("Demand ML Models loaded successfully. Ready for backend integration.")
