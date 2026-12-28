#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
expiry_inference.py
===================
Standalone inference module for Image-Based Banana Expiry / Remaining Shelf Life Prediction.

Uses MobileNetV3-Small regression model trained on real Cavendish banana
longitudinal time-series images (days 0 to 7 remaining until overripe).

Input:
  - image_path (str | Path) or PIL.Image.Image
Output:
  {
    "status": "ok" | "error",
    "predicted_remaining_days": float,        # e.g. 4.25
    "prediction_interval_days": [float, float], # estimated 80% interval [min, max]
    "target": "days_remaining",
    "unit": "days",
    "model_version": str,
    "training_context": str,
    "warning": str | None,
    "inference_time_ms": float,
    "error": str | None
  }
"""

import sys
import json
import time
import pathlib
import argparse
from typing import Union, Dict, Any, Optional

import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image, UnidentifiedImageError

# -----------------------------------------------------------------------------
# Paths and Defaults
# -----------------------------------------------------------------------------
MODULE_DIR = pathlib.Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = MODULE_DIR / "experiments" / "expiry_regression_experiment" / "models" / "banana_expiry_mobilenetv3.pt"

IMG_SIZE = 224
NEUTRAL_FILL = (185, 185, 185)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
MAX_FILE_MB = 20

_model_cache: Dict[str, Any] = {}

# -----------------------------------------------------------------------------
# Preprocessing
# -----------------------------------------------------------------------------
class AspectRatioPreservingPadResize:
    """Resize maintaining aspect ratio, padding symmetrically with neutral gray."""
    def __init__(self, target_size: int = IMG_SIZE, fill: tuple = NEUTRAL_FILL):
        self.target_size = target_size
        self.fill = fill

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        if w == self.target_size and h == self.target_size:
            return img
        scale = self.target_size / max(w, h)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resized = img.resize((new_w, new_h), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (self.target_size, self.target_size), self.fill)
        canvas.paste(resized, ((self.target_size - new_w) // 2, (self.target_size - new_h) // 2))
        return canvas

def _build_transform():
    return transforms.Compose([
        AspectRatioPreservingPadResize(IMG_SIZE, NEUTRAL_FILL),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

# -----------------------------------------------------------------------------
# Model Construction & Loading
# -----------------------------------------------------------------------------
class BananaExpiryRegressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = models.mobilenet_v3_small(weights=None)
        in_features = self.model.classifier[3].in_features
        self.model.classifier[3] = nn.Linear(in_features, 1)

    def forward(self, x):
        return self.model(x).squeeze(-1)

def load_expiry_model(model_path: Union[str, pathlib.Path] = DEFAULT_MODEL_PATH):
    model_path = pathlib.Path(model_path).resolve()
    cache_key = str(model_path)
    if cache_key in _model_cache:
        return _model_cache[cache_key]

    if not model_path.exists():
        raise FileNotFoundError(
            f"Expiry model checkpoint not found at: {model_path}.\n"
            "Please ensure the model has been trained under experiments/expiry_regression_experiment."
        )

    ckpt = torch.load(model_path, map_location="cpu")
    model = BananaExpiryRegressor()
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    device = torch.device("cpu")
    model.to(device)

    # Uncertainty estimate from validation MAE (or test MAE)
    val_mae = ckpt.get("val_mae", 0.75)

    loaded_info = {
        "model": model,
        "device": device,
        "ckpt_meta": ckpt,
        "mae_margin": float(val_mae),
        "transform": _build_transform()
    }
    _model_cache[cache_key] = loaded_info
    return loaded_info

# -----------------------------------------------------------------------------
# Prediction Function
# -----------------------------------------------------------------------------
def predict_expiry(
    image_input: Union[str, pathlib.Path, Image.Image],
    model_path: Optional[Union[str, pathlib.Path]] = None
) -> Dict[str, Any]:
    """
    Predict estimated remaining shelf life in days from a banana image.

    Args:
        image_input: Path to image file, or PIL.Image.Image object.
        model_path: Optional path to .pt model checkpoint.

    Returns:
        Structured dict with prediction, uncertainty interval, and warnings.
    """
    start_t = time.perf_counter()

    # 1. Model resolution
    p_model = model_path or DEFAULT_MODEL_PATH
    try:
        loaded = load_expiry_model(p_model)
    except Exception as e:
        return {
            "status": "error",
            "predicted_remaining_days": None,
            "prediction_interval_days": None,
            "target": "days_remaining",
            "unit": "days",
            "model_version": None,
            "training_context": None,
            "warning": None,
            "inference_time_ms": round((time.perf_counter() - start_t) * 1000, 2),
            "error": f"ModelLoadError: {str(e)}"
        }

    model = loaded["model"]
    device = loaded["device"]
    transform = loaded["transform"]
    mae_margin = loaded["mae_margin"]
    ckpt_meta = loaded["ckpt_meta"]

    # 2. Image loading and validation
    img_pil = None
    if isinstance(image_input, (str, pathlib.Path)):
        p_img = pathlib.Path(image_input)
        if not p_img.exists():
            return {
                "status": "error",
                "predicted_remaining_days": None,
                "prediction_interval_days": None,
                "target": "days_remaining",
                "unit": "days",
                "model_version": ckpt_meta.get("architecture", "mobilenet_v3_small_expiry_v1"),
                "training_context": None,
                "warning": None,
                "inference_time_ms": round((time.perf_counter() - start_t) * 1000, 2),
                "error": f"FileNotFoundError: Image not found at {p_img}"
            }
        try:
            sz_mb = p_img.stat().st_size / (1024 * 1024)
            if sz_mb > MAX_FILE_MB:
                return {
                    "status": "error",
                    "predicted_remaining_days": None,
                    "prediction_interval_days": None,
                    "target": "days_remaining",
                    "unit": "days",
                    "model_version": ckpt_meta.get("architecture", "mobilenet_v3_small_expiry_v1"),
                    "training_context": None,
                    "warning": None,
                    "inference_time_ms": round((time.perf_counter() - start_t) * 1000, 2),
                    "error": f"FileTooLargeError: Image file size {sz_mb:.1f}MB exceeds {MAX_FILE_MB}MB limit"
                }
            img_pil = Image.open(p_img).convert("RGB")
        except UnidentifiedImageError:
            return {
                "status": "error",
                "predicted_remaining_days": None,
                "prediction_interval_days": None,
                "target": "days_remaining",
                "unit": "days",
                "model_version": ckpt_meta.get("architecture", "mobilenet_v3_small_expiry_v1"),
                "training_context": None,
                "warning": None,
                "inference_time_ms": round((time.perf_counter() - start_t) * 1000, 2),
                "error": f"InvalidImageFormatError: Could not parse image file at {p_img}"
            }
        except Exception as e:
            return {
                "status": "error",
                "predicted_remaining_days": None,
                "prediction_interval_days": None,
                "target": "days_remaining",
                "unit": "days",
                "model_version": ckpt_meta.get("architecture", "mobilenet_v3_small_expiry_v1"),
                "training_context": None,
                "warning": None,
                "inference_time_ms": round((time.perf_counter() - start_t) * 1000, 2),
                "error": f"ImageReadError: {str(e)}"
            }
    elif isinstance(image_input, Image.Image):
        img_pil = image_input.convert("RGB")
    else:
        return {
            "status": "error",
            "predicted_remaining_days": None,
            "prediction_interval_days": None,
            "target": "days_remaining",
            "unit": "days",
            "model_version": ckpt_meta.get("architecture", "mobilenet_v3_small_expiry_v1"),
            "training_context": None,
            "warning": None,
            "inference_time_ms": round((time.perf_counter() - start_t) * 1000, 2),
            "error": f"TypeError: Expected file path or PIL Image, got {type(image_input)}"
        }

    # 3. Preprocess and infer
    try:
        tensor = transform(img_pil).unsqueeze(0).to(device)
        with torch.no_grad():
            raw_output = model(tensor).item()

        # Clamp physically plausible bounds (0.0 to 8.0 days)
        pred_days = float(max(0.0, min(8.0, raw_output)))
        rounded_days = round(pred_days, 2)

        # Interval bounds
        margin = max(0.5, round(mae_margin * 1.25, 2))
        low_bound = round(max(0.0, pred_days - margin), 2)
        high_bound = round(min(8.0, pred_days + margin), 2)

        # Warning logic
        warning_msg = None
        if pred_days < 0.5:
            warning_msg = "Banana appears overripe/senescent. Immediate consumption or processing recommended."
        elif pred_days > 6.5:
            warning_msg = "Banana appears very green/unripe. Shelf life is maximal under standard ambient storage."
        else:
            warning_msg = "Prediction represents ambient laboratory baseline. Cold storage or high temperature will alter rate of ripening."

        elapsed_ms = round((time.perf_counter() - start_t) * 1000, 2)

        return {
            "status": "ok",
            "predicted_remaining_days": rounded_days,
            "prediction_interval_days": [low_bound, high_bound],
            "target": "days_remaining",
            "unit": "days",
            "model_version": "banana_expiry_mobilenetv3_v1",
            "training_context": "Trained on real Cavendish banana time series under controlled ambient conditions (0-7 days remaining)",
            "warning": warning_msg,
            "inference_time_ms": elapsed_ms,
            "error": None
        }

    except Exception as e:
        return {
            "status": "error",
            "predicted_remaining_days": None,
            "prediction_interval_days": None,
            "target": "days_remaining",
            "unit": "days",
            "model_version": "banana_expiry_mobilenetv3_v1",
            "training_context": None,
            "warning": None,
            "inference_time_ms": round((time.perf_counter() - start_t) * 1000, 2),
            "error": f"InferenceError: {str(e)}"
        }

# -----------------------------------------------------------------------------
# CLI Entrypoint
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict banana remaining shelf life in days from image.")
    parser.add_argument("image_path", type=str, help="Path to banana image file")
    parser.add_argument("--model", type=str, default=None, help="Path to model checkpoint .pt")
    parser.add_argument("--json", action="store_true", help="Print only raw JSON output")
    args = parser.parse_args()

    result = predict_expiry(args.image_path, model_path=args.model)

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print("\n" + "=" * 55)
        print("    BANANA EXPIRY / SHELF-LIFE PREDICTION RESULT    ")
        print("=" * 55)
        if result["status"] == "ok":
            print(f"Status:                    {result['status']}")
            print(f"Predicted Remaining Life:  {result['predicted_remaining_days']} days")
            print(f"Estimated Interval (80%):  {result['prediction_interval_days'][0]} - {result['prediction_interval_days'][1]} days")
            print(f"Model Version:             {result['model_version']}")
            print(f"Inference Time:            {result['inference_time_ms']} ms")
            if result.get("warning"):
                print(f"Note/Warning:              {result['warning']}")
        else:
            print(f"Status: {result['status']}")
            print(f"Error:  {result['error']}")
        print("=" * 55)
