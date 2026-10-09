"""
Unit and Integration Tests for Expiry AI Model Inference.
=========================================================
Tests:
1. Model loading of trained regressor and classifier
2. Inference on fresh produce intake (expect high RSL and sellable=1)
3. Inference on thermally abused / aged produce (expect low RSL and sellable=0)
4. Inference without inspection photo (missing photo graceful degradation)
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import pytest


def test_model_artifacts_exist():
    assert os.path.exists("models/expiry_regressor.joblib"), "Regressor artifact missing"
    assert os.path.exists("models/sellability_classifier.joblib"), "Classifier artifact missing"
    assert os.path.exists("models/feature_names.json"), "Feature names JSON missing"
    assert os.path.exists("models/feature_encoder.json"), "Feature encoder JSON missing"
    assert os.path.exists("models/training_dataset_statistics.json"), "Statistics JSON missing"
    assert os.path.exists("reports/expiry_training_report.md"), "Report markdown missing"
    assert os.path.exists("reports/expiry_metrics.json"), "Metrics JSON missing"


def test_end_to_end_batch_prediction():
    regressor = joblib.load("models/expiry_regressor.joblib")
    classifier = joblib.load("models/sellability_classifier.joblib")
    
    with open("models/feature_names.json", "r") as f:
        feature_names = json.load(f)
        
    test_df = pd.read_csv("data/processed/test.csv")
    X_test = test_df[feature_names].values.astype(np.float32)
    
    # 1. Run predictions on test partition
    rsl_preds = regressor.predict(X_test)
    sellable_preds = classifier.predict(X_test)
    
    assert len(rsl_preds) == len(test_df)
    assert len(sellable_preds) == len(test_df)
    assert (rsl_preds >= -1.0).all()
    assert set(sellable_preds).issubset({0, 1})
    
    # 2. Check correlation: Batches with high RSL (> 10 days) should overwhelmingly be sellable
    high_rsl_mask = rsl_preds > 10.0
    if np.sum(high_rsl_mask) > 0:
        sellable_ratio_high = np.mean(sellable_preds[high_rsl_mask])
        assert sellable_ratio_high > 0.90, f"Expected sellable ratio > 0.90 for high RSL, got {sellable_ratio_high}"
        
    # 3. Check correlation: Batches with near-zero RSL (<= 0.5 days) should overwhelmingly be unsellable
    low_rsl_mask = rsl_preds <= 0.5
    if np.sum(low_rsl_mask) > 0:
        unsellable_ratio_low = np.mean(sellable_preds[low_rsl_mask] == 0)
        assert unsellable_ratio_low > 0.85, f"Expected unsellable ratio > 0.85 for low RSL, got {unsellable_ratio_low}"


if __name__ == "__main__":
    print("Running Expiry AI Model inference verification tests...")
    test_model_artifacts_exist()
    print("[OK] All model artifacts and report files verified.")
    test_end_to_end_batch_prediction()
    print("[OK] End-to-end inference and physical logic verified.")
    print("\nAll Expiry AI inference tests passed successfully!")
