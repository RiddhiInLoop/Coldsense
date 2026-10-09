"""
Unit and Integration Tests for Visual Feature Extraction Pipeline.
==================================================================
Tests:
1. Specimen isolation (zero leakage)
2. Model loading and inference on CPU
3. Output condition payload format (32-d embedding, 8-class distribution, defect score)
4. Missing photo fallback handling
5. Prediction sanity check (Day 1 vs Day 8)
"""

import os
import json
import pytest
import numpy as np
import torch

from src.vision.dataset import load_and_split_data, RIPENESS_CLASSES
from src.vision.extractor import VisualConditionExtractor
from src.vision.transforms import get_preprocessing_metadata


def test_specimen_isolation():
    csv_path = "data/raw/banana_image_dataset/banana_dataset/banana_dataset.csv"
    train_df, val_df, test_df = load_and_split_data(csv_path)
    
    t_ids = set(train_df['banana_id'])
    v_ids = set(val_df['banana_id'])
    te_ids = set(test_df['banana_id'])
    
    # Assert zero overlap
    assert len(t_ids & v_ids) == 0, "Train and Val share specimens!"
    assert len(t_ids & te_ids) == 0, "Train and Test share specimens!"
    assert len(v_ids & te_ids) == 0, "Val and Test share specimens!"
    assert len(train_df) + len(val_df) + len(test_df) == 96


def test_visual_extractor_inference():
    model_path = "models/vision_backbone_mobilenetv3.pth"
    if not os.path.exists(model_path):
        model_path = "models/best_vision_model.pth"
        
    extractor = VisualConditionExtractor(model_weights_path=model_path, device="cpu")
    
    # Test Day 1 (Green)
    day1_img = "data/raw/banana_image_dataset/banana_dataset/images/Banana1,1.jpeg"
    res1 = extractor.extract_from_image(day1_img)
    
    assert res1["has_photo"] == 1
    assert len(res1["stage_probabilities"]) == 8
    assert abs(sum(res1["stage_probabilities"]) - 1.0) < 1e-4
    assert len(res1["visual_embedding"]) == 32
    assert res1["predicted_ripeness_stage"] in [1, 2]  # Early stage
    assert res1["is_commercially_acceptable"] is True
    
    # Test Day 8 (Overripe/Senescent)
    day8_img = "data/raw/banana_image_dataset/banana_dataset/images/Banana1,8.jpeg"
    res8 = extractor.extract_from_image(day8_img)
    
    assert res8["has_photo"] == 1
    assert res8["predicted_ripeness_stage"] in [7, 8]  # Late senescent
    assert res8["visual_defect_score"] > 0.30
    
    # Test Missing Photo Fallback
    empty = VisualConditionExtractor.create_empty_feature_payload()
    assert empty["has_photo"] == 0
    assert len(empty["visual_embedding"]) == 32
    assert all(v == 0.0 for v in empty["visual_embedding"])
    assert empty["predicted_ripeness_stage"] is None


def test_preprocessing_config_exists():
    config_path = "models/vision_preprocessing_config.json"
    assert os.path.exists(config_path), "Config file does not exist"
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    assert cfg["model_architecture"] == "mobilenet_v3_small"
    assert cfg["target_image_size"] == [224, 224]


if __name__ == "__main__":
    print("Running visual pipeline tests...")
    test_specimen_isolation()
    print("[OK] Specimen isolation test passed!")
    test_preprocessing_config_exists()
    print("[OK] Preprocessing config test passed!")
    test_visual_extractor_inference()
    print("[OK] Extractor inference test passed!")
    print("\nAll tests passed successfully!")
