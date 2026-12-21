import os
import json
import joblib
import pandas as pd
import numpy as np

class ProduceLossPredictor:
    """
    Unified Inference Engine for Fresh Produce Loss & Spoilage Prediction.
    Provides batch and single-record predictions for:
      1. Wastage Risk Classification (Low, Medium, High)
      2. Spoilage Detection (Good, Bad)
      3. Expected Wastage Volume (kg & INR)
      4. Actionable Corrective Recommendations
    """

    def __init__(self, models_dir=None, reports_dir=None):
        base_dir = os.path.dirname(__file__)
        self.models_dir = models_dir or os.path.join(base_dir, 'models')
        self.reports_dir = reports_dir or os.path.join(base_dir, 'reports')

        self.preprocessor = None
        self.label_encoder = None
        self.clf_risk = None
        self.clf_spoil = None
        self.reg_volume = None
        self.metrics_report = None

        self._load_models()

        self.raw_features = [
            'batch_date', 'shift', 'product_type', 'product_category',
            'quantity_produced_kg', 'storage_temperature_celsius', 'humidity_percent',
            'co2_concentration_ppm', 'light_exposure_lux', 'storage_duration_hours',
            'cold_chain_maintained', 'storage_zone', 'processing_duration_hours',
            'processing_delay_hours', 'processing_stages_completed', 'equipment_used',
            'demand_forecast_kg', 'inventory_level_kg', 'delivery_time_days',
            'transport_cost_per_ton_inr', 'supplier_reliability_score',
            'supply_chain_disruption', 'extreme_weather_event',
            'order_fulfillment_status', 'quality_score_percent', 'composite_risk_score'
        ]

    def _load_models(self):
        self.preprocessor = joblib.load(os.path.join(self.models_dir, 'loss_preprocessor.joblib'))
        self.label_encoder = joblib.load(os.path.join(self.models_dir, 'loss_label_encoder.joblib'))
        self.clf_risk = joblib.load(os.path.join(self.models_dir, 'loss_classifier_xgboost.joblib'))
        self.clf_spoil = joblib.load(os.path.join(self.models_dir, 'spoilage_classifier.joblib'))
        self.reg_volume = joblib.load(os.path.join(self.models_dir, 'loss_regressor_lightgbm.joblib'))

        report_path = os.path.join(self.reports_dir, 'LOSS_MODEL_METRICS.json')
        if os.path.exists(report_path):
            with open(report_path, 'r') as f:
                self.metrics_report = json.load(f)

    def _transform_df(self, df):
        df = df.copy()
        df['batch_date'] = pd.to_datetime(df['batch_date'])
        df['batch_month'] = df['batch_date'].dt.month
        df['batch_day_of_week'] = df['batch_date'].dt.dayofweek
        df['batch_quarter'] = df['batch_date'].dt.quarter

        # Feature engineering
        df['thermal_stress_index'] = df['storage_temperature_celsius'] * df['storage_duration_hours']
        demand_forecast = df['demand_forecast_kg'].fillna(df['demand_forecast_kg'].median() if not df['demand_forecast_kg'].empty else 2000.0)
        df['inventory_demand_ratio'] = df['inventory_level_kg'] / (demand_forecast + 1.0)
        df['processing_delay_ratio'] = df['processing_delay_hours'] / (df['processing_duration_hours'] + 0.1)
        df['cold_chain_broken'] = (df['cold_chain_maintained'].astype(str).str.lower() == 'no').astype(int)

        num_cols = [
            'quantity_produced_kg', 'storage_temperature_celsius', 'humidity_percent',
            'co2_concentration_ppm', 'light_exposure_lux', 'storage_duration_hours',
            'processing_duration_hours', 'processing_delay_hours', 'processing_stages_completed',
            'demand_forecast_kg', 'inventory_level_kg', 'delivery_time_days',
            'transport_cost_per_ton_inr', 'supplier_reliability_score', 'supply_chain_disruption',
            'extreme_weather_event', 'quality_score_percent', 'composite_risk_score',
            'batch_month', 'batch_day_of_week', 'batch_quarter', 'thermal_stress_index',
            'inventory_demand_ratio', 'processing_delay_ratio', 'cold_chain_broken'
        ]

        cat_cols = [
            'shift', 'product_type', 'product_category', 'cold_chain_maintained',
            'storage_zone', 'equipment_used', 'order_fulfillment_status'
        ]

        return self.preprocessor.transform(df[num_cols + cat_cols])

    def predict_loss(self, features_df):
        """
        Executes end-to-end multi-target loss prediction:
        - Wastage Risk Category (Low / Medium / High)
        - Spoilage Probability and Classification (Good vs Bad)
        - Predicted Wastage Volume in kg
        - Estimated Financial Cost in INR
        """
        X_trans = self._transform_df(features_df)

        risk_preds_idx = self.clf_risk.predict(X_trans)
        risk_probs = self.clf_risk.predict_proba(X_trans)
        risk_labels = self.label_encoder.inverse_transform(risk_preds_idx)

        spoil_probs = self.clf_spoil.predict_proba(X_trans)[:, 1]
        spoil_preds = ["Bad" if p >= 0.50 else "Good" for p in spoil_probs]

        volume_preds = self.reg_volume.predict(X_trans)
        volume_preds = np.clip(volume_preds, 0.0, None)

        results = []
        for i in range(len(features_df)):
            row = features_df.iloc[i]
            qty_produced = float(row.get('quantity_produced_kg', 1000.0))
            predicted_loss_kg = float(volume_preds[i])
            predicted_wastage_pct = round((predicted_loss_kg / max(qty_produced, 1.0)) * 100, 2)

            # Est. cost assuming average INR 30 per kg produce
            est_cost_inr = round(predicted_loss_kg * 30.0, 2)

            # Action recommendation logic
            recommendations = []
            if str(row.get('cold_chain_maintained', '')).lower() == 'no':
                recommendations.append("Restore Cold Chain Immediately")
            if float(row.get('storage_temperature_celsius', 0)) > 15.0:
                recommendations.append("Reduce Storage Temperature")
            if float(row.get('processing_delay_hours', 0)) > 2.0:
                recommendations.append("Expedite Processing Stages")
            if risk_labels[i] == 'High':
                recommendations.append("Prioritize Fast-Track Dispatch to Reduce Exposure")
            if not recommendations:
                recommendations.append("Standard Monitoring & Scheduled Dispatch")

            results.append({
                "product_type": row.get('product_type', 'Unknown'),
                "product_category": row.get('product_category', 'Unknown'),
                "wastage_risk_category": risk_labels[i],
                "risk_probabilities": {
                    str(self.label_encoder.classes_[c]): round(float(risk_probs[i][c]), 4)
                    for c in range(len(self.label_encoder.classes_))
                },
                "spoilage_status": spoil_preds[i],
                "spoilage_risk_probability": round(float(spoil_probs[i]), 4),
                "predicted_wastage_kg": round(predicted_loss_kg, 2),
                "predicted_wastage_percent": predicted_wastage_pct,
                "estimated_financial_loss_inr": est_cost_inr,
                "recommended_corrective_actions": recommendations,
                "model_version": "1.0.0"
            })

        return results

if __name__ == "__main__":
    print("--- Produce Loss & Spoilage AI Inference Engine Initialized ---")
    predictor = ProduceLossPredictor()

    sample_batch = pd.DataFrame([{
        'batch_date': '2024-06-15',
        'shift': 'Morning',
        'product_type': 'Lemon',
        'product_category': 'Citrus',
        'quantity_produced_kg': 1500.0,
        'storage_temperature_celsius': 16.5,
        'humidity_percent': 78.0,
        'co2_concentration_ppm': 650.0,
        'light_exposure_lux': 200.0,
        'storage_duration_hours': 48.0,
        'cold_chain_maintained': 'No',
        'storage_zone': 'Zone-A',
        'processing_duration_hours': 3.5,
        'processing_delay_hours': 1.8,
        'processing_stages_completed': 2,
        'equipment_used': 'Packer-Z',
        'demand_forecast_kg': 2800.0,
        'inventory_level_kg': 1400.0,
        'delivery_time_days': 4.0,
        'transport_cost_per_ton_inr': 4800.0,
        'supplier_reliability_score': 82.0,
        'supply_chain_disruption': 0,
        'extreme_weather_event': 0,
        'order_fulfillment_status': 'Fulfilled',
        'quality_score_percent': 72.0,
        'composite_risk_score': 2
    }])

    predictions = predictor.predict_loss(sample_batch)
    print("\nInference Output for Sample Batch:")
    print(json.dumps(predictions, indent=2))
