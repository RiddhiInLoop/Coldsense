#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
banana_pipeline.py
==================
Unified Banana Quality & Shelf-Life Assessment Pipeline.

Combines:
  1. 4-Class Ripeness Classifier (MobileNetV3-Small) -> ["unripe", "semi_ripe", "ripe", "overripe"]
  2. Direct Image-Based Expiry Regressor (MobileNetV3-Small) -> predicted_remaining_days (0 to 7 days)
  3. Optional ColdSense Storage Kinetics Pipeline (when harvest date / storage conditions provided)

All models run as independent modules without fabricated data or invalid couplings.
"""

import sys
import json
import time
import pathlib
import argparse
from typing import Optional, Dict, Any, Union
from PIL import Image

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ripeness_inference import predict_ripeness
from expiry_inference import predict_expiry

def run_banana_pipeline(
    image_path: Union[str, pathlib.Path, Image.Image],
    storage_temp_c: Optional[float] = None,
    humidity_pct: Optional[float] = None
) -> Dict[str, Any]:
    """
    Run full banana assessment from image.

    Returns:
        Structured response containing both ripeness classification and
        image-based remaining shelf life prediction.
    """
    start_t = time.perf_counter()

    # 1. Run Ripeness Model
    ripeness_res = predict_ripeness(image_path)

    # 2. Run Image-Based Expiry Regressor
    expiry_res = predict_expiry(image_path)

    total_time_ms = round((time.perf_counter() - start_t) * 1000, 2)

    status = "ok" if (ripeness_res.get("status") == "ok" and expiry_res.get("status") == "ok") else "partial_or_error"

    # Contextual combined advice
    advice = []
    if ripeness_res.get("status") == "ok":
        pred_cls = ripeness_res.get("predicted_class")
        advice.append(f"Ripeness stage is {pred_cls.upper()}.")
    if expiry_res.get("status") == "ok":
        rem_days = expiry_res.get("predicted_remaining_days")
        advice.append(f"Estimated remaining shelf life is ~{rem_days:.1f} days under ambient conditions.")

    if storage_temp_c is not None:
        if storage_temp_c < 12.0:
            advice.append("Note: Storage temperature below 12°C slows ripening but may induce chilling injury (skin browning).")
        elif storage_temp_c > 24.0:
            advice.append("Note: Storage temperature above 24°C accelerates senescence; shelf life may be shorter than baseline.")

    response = {
        "status": status,
        "total_inference_time_ms": total_time_ms,
        "ripeness_assessment": {
            "status": ripeness_res.get("status"),
            "predicted_class": ripeness_res.get("predicted_class"),
            "confidence": ripeness_res.get("confidence"),
            "probabilities": ripeness_res.get("probabilities"),
            "low_confidence": ripeness_res.get("low_confidence"),
            "description": ripeness_res.get("description"),
            "model_version": ripeness_res.get("model_version")
        },
        "expiry_shelf_life_assessment": {
            "status": expiry_res.get("status"),
            "predicted_remaining_days": expiry_res.get("predicted_remaining_days"),
            "prediction_interval_days": expiry_res.get("prediction_interval_days"),
            "target": expiry_res.get("target"),
            "unit": expiry_res.get("unit"),
            "training_context": expiry_res.get("training_context"),
            "warning": expiry_res.get("warning"),
            "model_version": expiry_res.get("model_version")
        },
        "summary_recommendation": " ".join(advice)
    }

    return response


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run complete Banana Ripeness + Expiry Assessment")
    parser.add_argument("image_path", type=str, help="Path to banana image file")
    parser.add_argument("--temp", type=float, default=None, help="Storage temperature in Celsius (optional)")
    parser.add_argument("--humidity", type=float, default=None, help="Storage relative humidity % (optional)")
    parser.add_argument("--json", action="store_true", help="Print output in JSON format")
    args = parser.parse_args()

    result = run_banana_pipeline(args.image_path, storage_temp_c=args.temp, humidity_pct=args.humidity)

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print("\n" + "=" * 65)
        print("         UNIFIED BANANA RIPENESS & EXPIRY ASSESSMENT         ")
        print("=" * 65)
        print(f"Overall Status:            {result['status']}")
        print(f"Total Execution Time:      {result['total_inference_time_ms']} ms")
        print("-" * 65)
        print("1. RIPENESS CLASSIFICATION:")
        r = result["ripeness_assessment"]
        print(f"   Class:                  {r.get('predicted_class')}")
        print(f"   Confidence:             {r.get('confidence'):.2%}" if r.get('confidence') else "   Confidence: N/A")
        print(f"   Description:            {r.get('description')}")
        print("-" * 65)
        print("2. REMAINING SHELF LIFE PREDICTION (IMAGE REGRESSION):")
        e = result["expiry_shelf_life_assessment"]
        print(f"   Estimated Remaining:    {e.get('predicted_remaining_days')} days")
        print(f"   Prediction Interval:    {e.get('prediction_interval_days')} days")
        print(f"   Warning/Context:        {e.get('warning')}")
        print("-" * 65)
        print("SUMMARY RECOMMENDATION:")
        print(f"   {result['summary_recommendation']}")
        print("=" * 65 + "\n")
