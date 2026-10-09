"""
End-to-End Multimodal Inference Pipeline for Cold Storage Expiry & Sellability.
==============================================================================
Fuses:
1. Tier 1: Visual Perception (MobileNetV3-Small produce condition extractor)
2. Tier 2: Kinetic Expiry Regressor (Remaining shelf life in days)
3. Tier 3: Sellability Classifier (Marketability decision & confidence)

Handles:
- Verified expiry date protection (NEVER overrides verified expiry with AI predictions)
- Graceful degradation when photos are omitted
- Missing input validation with clear actionable explanations
- Bounded expiry window estimation
"""

import os
import json
import base64
import io
import datetime
from pathlib import Path
from typing import Dict, Any, Union, Optional, Tuple
import joblib
import numpy as np
from PIL import Image

import torch

from src.vision.extractor import VisualConditionExtractor
from src.vision.dataset import RIPENESS_CLASSES, STAGE_TO_USDA_CODE

# Commodity defaults
COMMODITY_PROFILES = {
    "banana": {"name": "Cavendish Banana", "optimal_temp": 13.5, "optimal_rh": 90.0, "typical_life": 24.0, "std": 3.5},
    "apple": {"name": "Honeycrisp Apple", "optimal_temp": 2.0, "optimal_rh": 92.0, "typical_life": 90.0, "std": 10.0},
    "avocado": {"name": "Hass Avocado", "optimal_temp": 6.0, "optimal_rh": 88.0, "typical_life": 21.0, "std": 3.0},
    "tomato": {"name": "Roma Tomato", "optimal_temp": 10.0, "optimal_rh": 85.0, "typical_life": 18.0, "std": 2.5},
    "leafy_greens": {"name": "Fresh Spinach", "optimal_temp": 1.5, "optimal_rh": 95.0, "typical_life": 12.0, "std": 2.0},
}


class ExpiryInferencePipeline:
    """
    Unified multimodal inference pipeline for produce expiry and sellability.
    """
    
    def __init__(
        self,
        models_dir: str = "models",
        device: str = "cpu"
    ):
        self.models_dir = Path(models_dir)
        self.device = device
        
        # 1. Load Feature Names
        feat_path = self.models_dir / "feature_names.json"
        if not feat_path.exists():
            raise FileNotFoundError(f"Feature names file missing: {feat_path}")
        with open(feat_path, "r", encoding="utf-8") as f:
            self.feature_names = json.load(f)
            
        # 2. Load Feature Encoder / Preprocessor State
        state_path = self.models_dir / "feature_encoder.json"
        if not state_path.exists():
            state_path = Path("data/processed/preprocessor_state.json")
        with open(state_path, "r", encoding="utf-8") as f:
            self.encoder_state = json.load(f)
            
        # 3. Load Model Metadata
        meta_path = self.models_dir / "expiry_model_metadata.json"
        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)
                self.model_version = self.metadata.get("version", "1.0.0")
        else:
            self.model_version = "1.0.0"
            
        # 4. Load Models
        reg_path = self.models_dir / "expiry_regressor.joblib"
        clf_path = self.models_dir / "sellability_classifier.joblib"
        
        if not reg_path.exists() or not clf_path.exists():
            raise FileNotFoundError(f"Trained models missing in {self.models_dir}")
            
        self.regressor = joblib.load(reg_path)
        self.classifier = joblib.load(clf_path)
        
        # 5. Load Vision Extractor
        vision_weights = self.models_dir / "vision_backbone_mobilenetv3.pth"
        if not vision_weights.exists():
            vision_weights = self.models_dir / "best_vision_model.pth"
            
        if vision_weights.exists():
            self.vision_extractor = VisualConditionExtractor(
                model_weights_path=str(vision_weights),
                device=self.device
            )
        else:
            self.vision_extractor = None
            print("[Warning] Vision backbone weights not found. Visual extractor disabled.")

    def parse_date(self, date_val: Any) -> Optional[datetime.date]:
        """Safely parses string or date input into a datetime.date object."""
        if not date_val:
            return None
        if isinstance(date_val, datetime.date):
            return date_val
        if isinstance(date_val, datetime.datetime):
            return date_val.date()
        if isinstance(date_val, str):
            clean = date_val.strip()
            # Try ISO formats
            for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%d-%m-%Y", "%d/%m/%Y"):
                try:
                    return datetime.datetime.strptime(clean, fmt).date()
                except ValueError:
                    continue
        return None

    def validate_input(self, data: Dict[str, Any]) -> Tuple[bool, Optional[str], Dict[str, Any]]:
        """
        Validates input payload. Returns (is_valid, error_explanation, sanitized_dict).
        """
        if not isinstance(data, dict):
            return False, "Input payload must be a valid JSON object/dictionary.", {}
            
        # 1. Product category or name validation
        cat_raw = data.get("category") or data.get("product_category") or data.get("product")
        prod_name = data.get("product_name") or data.get("product") or ""
        
        # Normalize category
        norm_cat = None
        if cat_raw:
            c = str(cat_raw).lower().strip().replace(" ", "_")
            for valid_cat in COMMODITY_PROFILES:
                if valid_cat in c or c in valid_cat:
                    norm_cat = valid_cat
                    break
        elif prod_name:
            p = str(prod_name).lower().strip()
            for valid_cat, info in COMMODITY_PROFILES.items():
                if valid_cat in p or info["name"].lower() in p:
                    norm_cat = valid_cat
                    break
                    
        if not norm_cat:
            supported = ", ".join([f"'{k}'" for k in COMMODITY_PROFILES.keys()])
            return False, f"Missing or unrecognized product category. Supported produce categories are: {supported}.", {}

        display_name = prod_name if prod_name else COMMODITY_PROFILES[norm_cat]["name"]

        # 2. Check for verified expiry
        verified_expiry = (
            data.get("verified_expiry") or 
            data.get("verified_expiry_date") or 
            data.get("expiry_date") or 
            data.get("expiration_date")
        )
        parsed_verified_expiry = self.parse_date(verified_expiry)

        # 3. Harvest and manufacturing dates
        harvest_date = self.parse_date(data.get("harvest_date"))
        mfg_date = self.parse_date(data.get("manufacturing_date") or data.get("pack_date"))

        # If verified expiry is NOT provided, we REQUIRE a chronological anchor
        if parsed_verified_expiry is None:
            if harvest_date is None and mfg_date is None:
                return False, (
                    "Cannot estimate shelf life: both 'harvest_date' and 'manufacturing_date' are missing. "
                    "At least one chronological date is required when verified expiry is not supplied."
                ), {}

        # 4. Storage temperature & humidity
        storage_temp = data.get("storage_temperature") or data.get("temperature") or data.get("temperature_c")
        try:
            temp_val = float(storage_temp) if storage_temp is not None else None
        except (ValueError, TypeError):
            temp_val = None

        humidity = data.get("humidity") or data.get("relative_humidity") or data.get("humidity_pct")
        try:
            rh_val = float(humidity) if humidity is not None else None
        except (ValueError, TypeError):
            rh_val = None

        supplier = str(data.get("supplier") or data.get("supplier_name") or "UNKNOWN_SUPPLIER").strip()

        sanitized = {
            "product_name": display_name,
            "category": norm_cat,
            "harvest_date": harvest_date,
            "manufacturing_date": mfg_date,
            "verified_expiry": parsed_verified_expiry,
            "supplier": supplier,
            "storage_temperature": temp_val,
            "humidity": rh_val,
            "photo": data.get("photo") or data.get("image")
        }
        return True, None, sanitized

    def resolve_photo(self, photo_input: Any) -> Optional[Image.Image]:
        """Resolves various photo input types (path, base64, bytes, PIL Image) into a PIL Image."""
        if photo_input is None:
            return None
        if isinstance(photo_input, Image.Image):
            return photo_input
        if isinstance(photo_input, (str, Path)):
            p = Path(photo_input)
            if p.exists() and p.is_file():
                try:
                    return Image.open(p)
                except Exception:
                    return None
            # Check if base64 string
            if isinstance(photo_input, str) and ("base64," in photo_input or len(photo_input) > 200):
                try:
                    data = photo_input.split("base64,")[-1]
                    img_bytes = base64.b64decode(data)
                    return Image.open(io.BytesIO(img_bytes))
                except Exception:
                    return None
        if isinstance(photo_input, (bytes, bytearray)):
            try:
                return Image.open(io.BytesIO(photo_input))
            except Exception:
                return None
        return None

    def construct_feature_vector(
        self,
        sanitized: Dict[str, Any],
        batch_age_days: float,
        visual_features: Dict[str, Any]
    ) -> np.ndarray:
        """
        Constructs the exact 71-dimensional numerical vector aligned with models/feature_names.json.
        """
        cat = sanitized["category"]
        profile = COMMODITY_PROFILES[cat]
        
        # 1. Temperature & Humidity with learned imputation
        raw_temp = sanitized["storage_temperature"]
        is_missing_temp = 1 if raw_temp is None else 0
        if raw_temp is None:
            temp_c = float(self.encoder_state.get("category_temp_medians", {}).get(cat, profile["optimal_temp"]))
        else:
            temp_c = float(raw_temp)
            
        raw_rh = sanitized["humidity"]
        is_missing_rh = 1 if raw_rh is None else 0
        if raw_rh is None:
            rh_pct = float(self.encoder_state.get("category_rh_medians", {}).get(cat, profile["optimal_rh"]))
        else:
            rh_pct = float(raw_rh)
            
        is_missing_mfg = 1 if sanitized["manufacturing_date"] is None else 0
        
        # 2. Kinetic Engineering
        temp_dev = round(temp_c - profile["optimal_temp"], 2)
        kinetic_factor = round(min(8.0, max(0.3, 2.0 ** (temp_dev / 10.0))), 4)
        age_ratio = round(batch_age_days / max(1.0, profile["typical_life"]), 4)
        low_rh_stress = 1 if rh_pct < 80.0 else 0
        
        # 3. Scaled features
        scaler_center = self.encoder_state.get("scaler_center", {})
        scaler_scale = self.encoder_state.get("scaler_scale", {})
        
        def scale(val: float, key: str) -> float:
            c = scaler_center.get(key, 0.0)
            s = scaler_scale.get(key, 1.0)
            return round((val - c) / s, 4) if s > 1e-6 else 0.0

        raw_dict = {
            "batch_age_days_scaled": scale(batch_age_days, "batch_age_days"),
            "temperature_c_scaled": scale(temp_c, "temperature_c"),
            "humidity_pct_scaled": scale(rh_pct, "humidity_pct"),
            "typical_shelf_life_days_scaled": scale(profile["typical_life"], "typical_shelf_life_days"),
            "historical_category_mean_scaled": scale(profile["typical_life"], "historical_category_mean"),
            "historical_category_std_scaled": scale(profile["std"], "historical_category_std"),
            "supplier_reliability_score_scaled": scale(0.85, "supplier_reliability_score"),
            "temp_deviation_c": temp_dev,
            "kinetic_acceleration_factor": kinetic_factor,
            "age_to_shelf_life_ratio": age_ratio,
            "low_humidity_stress": low_rh_stress,
            "is_missing_temperature": is_missing_temp,
            "is_missing_humidity": is_missing_rh,
            "is_missing_mfg_date": is_missing_mfg,
            "is_missing_storage_zone": 0,
            # Visual features
            "has_photo": visual_features["has_photo"],
            "vis_defect_score": visual_features["visual_defect_score"],
        }
        
        # Add visual probabilities
        for i in range(8):
            raw_dict[f"vis_stage_prob_{i+1}"] = visual_features["stage_probabilities"][i]
            
        # Add visual embeddings
        for i in range(32):
            raw_dict[f"vis_emb_{i}"] = visual_features["visual_embedding"][i]
            
        # One-hot encoded category
        for valid_cat in ["apple", "avocado", "banana", "leafy_greens", "tomato"]:
            raw_dict[f"product_category_{valid_cat}"] = 1 if cat == valid_cat else 0
            
        # One-hot storage zones
        for z in ["zone_a_mainchamber", "zone_b_precooling", "zone_c_ripeningroom", "zone_d_bufferstorage", "unknown_zone"]:
            raw_dict[f"storage_zone_{z}"] = 1 if z == "zone_a_mainchamber" else 0
            
        # One-hot suppliers
        for s in ["sup-101", "sup-102", "sup-103", "sup-104", "sup-105", "unknown_supplier"]:
            raw_dict[f"supplier_id_{s}"] = 0
        raw_dict["supplier_id_unknown_supplier"] = 1
        
        # Assemble feature vector matching exact schema order
        vec = [raw_dict.get(col, 0.0) for col in self.feature_names]
        return np.array(vec, dtype=np.float32).reshape(1, -1)

    def predict(self, input_data: Dict[str, Any], current_date: Optional[datetime.date] = None) -> Dict[str, Any]:
        """
        Executes end-to-end multimodal expiry inference.
        """
        if current_date is None:
            current_date = datetime.date(2026, 10, 2)  # Active project date
            
        # Step 1: Validate input
        is_valid, error_msg, sanitized = self.validate_input(input_data)
        if not is_valid:
            return {
                "error": "INVALID_INPUT",
                "message": error_msg,
                "status": "FAILED"
            }
            
        prod_display = sanitized["product_name"]
        
        # Step 2: Check Verified Expiry Protection
        # CRITICAL RULE: If verified expiry is provided, do NOT override with AI prediction!
        if sanitized["verified_expiry"] is not None:
            v_exp = sanitized["verified_expiry"]
            remaining_days = (v_exp - current_date).days
            
            # Still run visual model if photo provided for condition diagnostics
            img = self.resolve_photo(sanitized["photo"])
            if img is not None and self.vision_extractor is not None:
                vis_out = self.vision_extractor.extract_from_image(img)
                vis_condition = f"{vis_out['stage_name']} ({vis_out['usda_code']})"
                vis_conf = vis_out["prediction_confidence"]
            else:
                vis_condition = "No Photo Provided"
                vis_conf = 0.0
                
            is_sellable = bool(remaining_days >= 1)
            sell_conf = 1.0  # Verified manufacturer/certified authority date has 100% authority
            
            return {
                "product": prod_display,
                "visual_condition": vis_condition,
                "visual_confidence": round(vis_conf, 4),
                "estimated_remaining_days": max(0, remaining_days),
                "expiry_window": {
                    "start": v_exp.isoformat(),
                    "end": v_exp.isoformat()
                },
                "sellable": is_sellable,
                "sellability_confidence": sell_conf,
                "model_version": self.model_version,
                "source": "VERIFIED_EXPIRY_RECORD",
                "note": "Verified expiry date provided. AI expiry prediction was not executed to preserve verified authority."
            }
            
        # Step 3: Calculate batch age
        if sanitized["harvest_date"] is not None:
            batch_age = max(0, (current_date - sanitized["harvest_date"]).days)
        elif sanitized["manufacturing_date"] is not None:
            # Assume 2 days between harvest and pack if harvest is missing
            batch_age = max(0, (current_date - sanitized["manufacturing_date"]).days + 2)
        else:
            batch_age = 5  # Fallback
            
        # Step 4: Run Visual Model on Photo
        img = self.resolve_photo(sanitized["photo"])
        if img is not None and self.vision_extractor is not None:
            vis_features = self.vision_extractor.extract_from_image(img)
            visual_condition = f"{vis_features['stage_name']} ({vis_features['usda_code']})"
            visual_confidence = vis_features["prediction_confidence"]
        else:
            vis_features = VisualConditionExtractor.create_empty_feature_payload()
            visual_condition = "No Photo Provided (Using Telemetry & Batch Age)"
            visual_confidence = 0.0
            
        # Step 5: Combine Visual Features with Structured Batch Features
        X_vec = self.construct_feature_vector(sanitized, float(batch_age), vis_features)
        
        # Step 6: Run Expiry Regression Model
        raw_rsl = float(self.regressor.predict(X_vec)[0])
        estimated_remaining_days = max(0.0, round(raw_rsl, 1))
        
        # Step 7: Run Sellability Classifier
        pred_class = int(self.classifier.predict(X_vec)[0])
        is_sellable = bool(pred_class == 1)
        
        # Prediction probability confidence
        if hasattr(self.classifier, "predict_proba"):
            probs = self.classifier.predict_proba(X_vec)[0]
            sell_conf = float(probs[pred_class])
        else:
            sell_conf = 0.95
            
        # Step 8: Calculate Estimated Expiry Window
        # Window bounds: 15% interval around estimated RSL
        days_low = max(0, int(round(estimated_remaining_days * 0.85)))
        days_high = max(1, int(round(estimated_remaining_days * 1.15 + 1.0)))
        
        start_date = current_date + datetime.timedelta(days=days_low)
        end_date = current_date + datetime.timedelta(days=days_high)
        
        # Step 9: Return Expected Response Payload
        return {
            "product": prod_display,
            "visual_condition": visual_condition,
            "visual_confidence": round(visual_confidence, 4),
            "estimated_remaining_days": estimated_remaining_days,
            "expiry_window": {
                "start": start_date.isoformat(),
                "end": end_date.isoformat()
            },
            "sellable": is_sellable,
            "sellability_confidence": round(sell_conf, 4),
            "model_version": self.model_version
        }


# Quick CLI Demo
if __name__ == "__main__":
    pipeline = ExpiryInferencePipeline()
    
    print("\n--- TEST CASE 1: Fresh Banana Intake with Photo ---")
    test_1 = {
        "product_name": "Cavendish Banana",
        "category": "banana",
        "harvest_date": "2026-09-28",
        "manufacturing_date": "2026-09-29",
        "supplier": "GreenValley Farms",
        "storage_temperature": 13.5,
        "humidity": 90.0,
        "photo": "data/raw/banana_image_dataset/banana_dataset/images/Banana1,1.jpeg"
    }
    res_1 = pipeline.predict(test_1)
    print(json.dumps(res_1, indent=2))
    
    print("\n--- TEST CASE 2: Verified Expiry Date Provided ---")
    test_2 = {
        "product_name": "Honeycrisp Apple",
        "category": "apple",
        "verified_expiry": "2026-11-20",
        "storage_temperature": 2.0,
        "humidity": 92.0
    }
    res_2 = pipeline.predict(test_2)
    print(json.dumps(res_2, indent=2))
    
    print("\n--- TEST CASE 3: Missing Required Information ---")
    test_3 = {
        "storage_temperature": 15.0
    }
    res_3 = pipeline.predict(test_3)
    print(json.dumps(res_3, indent=2))
