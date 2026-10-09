"""
Visual Condition & Feature Extractor for Produce Condition Assessment.
======================================================================
Serves as the Tier-1 visual interface for the downstream Expiry Model:
Extracts:
1. USDA Ripeness Stage & Category (Stage 1 to 8)
2. Softmax Probability Distribution across all 8 stages
3. Visual Blemish / Senescence Defect Score
4. Compact 32-dimensional L2-normalized Visual Embedding

Seamlessly supports missing photos with `create_empty_feature_payload()`.
"""

import os
import json
from pathlib import Path
from typing import Dict, Any, Union, Optional, List
import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F

from src.vision.model import BananaMobileNetV3
from src.vision.transforms import get_transforms
from src.vision.dataset import RIPENESS_CLASSES, STAGE_TO_USDA_CODE


class VisualConditionExtractor:
    """
    Inference interface for visual condition extraction.
    Runs on CPU with low latency (<18ms).
    """
    
    def __init__(
        self,
        model_weights_path: str,
        config_path: Optional[str] = None,
        device: str = "cpu"
    ):
        self.device = torch.device(device)
        self.transform = get_transforms("val", img_size=224)
        
        # Load Model
        self.model = BananaMobileNetV3(num_classes=8, embedding_dim=32, pretrained=False)
        weights_file = Path(model_weights_path)
        if not weights_file.exists():
            raise FileNotFoundError(f"Model weights not found at: {weights_file}")
            
        checkpoint = torch.load(weights_file, map_location=self.device)
        if "model_state_dict" in checkpoint:
            self.model.load_state_dict(checkpoint["model_state_dict"])
        else:
            self.model.load_state_dict(checkpoint)
            
        self.model.to(self.device)
        self.model.eval()
        
    @torch.no_grad()
    def extract_from_image(self, image_input: Union[str, Path, Image.Image]) -> Dict[str, Any]:
        """
        Extracts visual condition features from a PIL Image or file path.
        """
        if isinstance(image_input, (str, Path)):
            img_path = Path(image_input)
            if not img_path.exists():
                raise FileNotFoundError(f"Image not found at {img_path}")
            with Image.open(img_path) as img:
                img = img.convert("RGB")
                tensor = self.transform(img).unsqueeze(0).to(self.device)
        elif isinstance(image_input, Image.Image):
            img = image_input.convert("RGB")
            tensor = self.transform(img).unsqueeze(0).to(self.device)
        else:
            raise TypeError(f"Unsupported image input type: {type(image_input)}")
            
        # Forward pass
        logits, embedding = self.model(tensor, return_embedding=True)
        probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        emb_vector = embedding.squeeze(0).cpu().numpy().tolist()
        
        pred_idx = int(np.argmax(probs))
        confidence = float(probs[pred_idx])
        pred_stage = pred_idx + 1
        
        # Defect risk score: probability of late senescence / spoilage (Stages 7 and 8)
        defect_score = float(probs[6] * 0.4 + probs[7] * 1.0)
        
        # Commercial acceptability: Stage 8 is rejected / expired produce
        is_acceptable = bool(pred_stage <= 7 and probs[7] < 0.50)
        
        return {
            "has_photo": 1,
            "predicted_ripeness_stage": pred_stage,
            "usda_code": STAGE_TO_USDA_CODE[pred_stage],
            "stage_name": RIPENESS_CLASSES[pred_idx],
            "stage_probabilities": [float(p) for p in probs],
            "prediction_confidence": round(confidence, 4),
            "visual_defect_score": round(defect_score, 4),
            "is_commercially_acceptable": is_acceptable,
            "visual_embedding": [round(val, 6) for val in emb_vector],
            "disclaimer": (
                "Visual condition represents current ripeness stage and superficial defects. "
                "Biological expiry depends on storage environment (temperature, humidity)."
            )
        }
        
    @staticmethod
    def create_empty_feature_payload() -> Dict[str, Any]:
        """
        Returns a standardized default feature payload when no photo is provided.
        Ensures downstream models can execute without missing key dimensions.
        """
        return {
            "has_photo": 0,
            "predicted_ripeness_stage": None,
            "usda_code": "UNKNOWN",
            "stage_name": "No Photo Provided",
            "stage_probabilities": [0.125] * 8,  # Uniform prior
            "prediction_confidence": 0.0,
            "visual_defect_score": 0.0,
            "is_commercially_acceptable": None,
            "visual_embedding": [0.0] * 32,      # Zero vector
            "disclaimer": "No visual information available. Model relies on intake dates and sensor logs."
        }
