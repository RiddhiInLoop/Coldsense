#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
ripeness_inference.py
=====================
Standalone inference module for the Banana Ripeness Classifier
(ripeness_preserving_experiment — MobileNetV3-Small, 4-class).

Classes: overripe=0, ripe=1, semi_ripe=2, unripe=3

Input/Output schema
-------------------
Input:
  image_input : str | Path | PIL.Image.Image
    - File path to an image (JPEG, PNG, BMP, WebP, TIFF)
    - Or a PIL.Image.Image object already loaded in memory
  model_path  : str | Path  (optional, defaults to experiment best model)

Output (dict):
  {
    "status":           "ok" | "error",
    "predicted_class":  str,           # "overripe" | "ripe" | "semi_ripe" | "unripe"
    "confidence":       float,         # 0.0 – 1.0
    "probabilities":    {              # all four class probabilities
        "overripe":   float,
        "ripe":       float,
        "semi_ripe":  float,
        "unripe":     float
    },
    "low_confidence":   bool,          # True when confidence < 0.55
    "warning":          str | None,    # Optional human-readable caveat
    "description":      str,           # Plain-language interpretation
    "inference_time_ms": float,
    "model_version":    str,
    "error":            str | None     # Non-null only when status == "error"
  }

Preprocessing (must exactly match training transforms)
-------------------------------------------------------
1. AspectRatioPreservingPadResize to 224×224 with neutral fill (185, 185, 185)
2. ToTensor()
3. Normalize with ImageNet mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]

Usage
-----
CLI:
    python ripeness_inference.py path/to/banana.jpg
    python ripeness_inference.py path/to/banana.jpg --model /path/to/model.pt

Python API:
    from ripeness_inference import predict_ripeness
    result = predict_ripeness("banana.jpg")
"""

import sys
import json
import time
import argparse
from pathlib import Path
from typing import Union, Optional, Dict, Any

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models
from torchvision.models import MobileNet_V3_Small_Weights
from PIL import Image, UnidentifiedImageError

# ── Paths ──────────────────────────────────────────────────────────────────────
MODULE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = MODULE_DIR / "experiments" / "ripeness_preserving_experiment" / "models" / "banana_ripeness_mobilenetv3.pt"
DEFAULT_CLASS_MAP  = MODULE_DIR / "experiments" / "ripeness_preserving_experiment" / "models" / "class_map.json"
DEFAULT_PREPROC_CONFIG = MODULE_DIR / "experiments" / "ripeness_preserving_experiment" / "models" / "preprocessing_config.json"

# ── Constants ──────────────────────────────────────────────────────────────────
IMAGENET_MEAN         = [0.485, 0.456, 0.406]
IMAGENET_STD          = [0.229, 0.224, 0.225]
NEUTRAL_FILL          = (185, 185, 185)
IMG_SIZE              = 224
LOW_CONFIDENCE_THRESH = 0.55
MAX_FILE_MB           = 20

# ── Class descriptions ─────────────────────────────────────────────────────────
CLASS_DESCRIPTIONS = {
    "unripe":    "Fully or mostly green. Banana is not ready for eating.",
    "semi_ripe": "Green-to-yellow transition. Banana is ripening but not yet fully ripe.",
    "ripe":      "Predominantly yellow. Banana is at peak ripeness — best for eating.",
    "overripe":  "Heavily spotted or brown peel. Banana is overripe; use immediately or for baking.",
}

# ── Model cache (avoids reloading for batch use) ───────────────────────────────
_model_cache: Dict[str, Any] = {}


# ═══════════════════════════════════════════════════════════════════════════════
# Preprocessing
# ═══════════════════════════════════════════════════════════════════════════════

class AspectRatioPreservingPadResize:
    """
    Resize an image so its longest side equals target_size,
    then symmetrically pad the canvas to (target_size, target_size)
    with a neutral background fill. Produces zero geometric distortion.
    """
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
        canvas.paste(resized, ((self.target_size - new_w) // 2,
                               (self.target_size - new_h) // 2))
        return canvas

    def __repr__(self) -> str:
        return f"AspectRatioPreservingPadResize(target={self.target_size}, fill={self.fill})"


def _build_transform():
    """Build inference transform matching ripeness_preserving_experiment training."""
    from torchvision import transforms
    return transforms.Compose([
        AspectRatioPreservingPadResize(target_size=IMG_SIZE, fill=NEUTRAL_FILL),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


# ═══════════════════════════════════════════════════════════════════════════════
# Model construction and loading
# ═══════════════════════════════════════════════════════════════════════════════

def _build_model(num_classes: int) -> nn.Module:
    """Rebuild MobileNetV3-Small with 4-class head — must match training architecture."""
    model = models.mobilenet_v3_small(weights=None)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)
    return model


def load_model(model_path: Union[str, Path] = DEFAULT_MODEL_PATH):
    """
    Load the ripeness model from a .pt checkpoint.
    Returns (model, class_names, idx_to_class, device).
    Caches the result so repeat calls are free.
    """
    model_path = Path(model_path)
    cache_key = str(model_path.resolve())

    if cache_key in _model_cache:
        return _model_cache[cache_key]

    if not model_path.exists():
        raise FileNotFoundError(
            f"Ripeness model not found at: {model_path}\n"
            "Run training in experiments/ripeness_preserving_experiment first."
        )

    payload = torch.load(model_path, map_location="cpu", weights_only=False)

    # Extract class mapping (embedded in checkpoint or from class_map.json)
    class_to_idx = payload.get("class_to_idx", None)
    if class_to_idx is None:
        cmap_path = model_path.parent / "class_map.json"
        if cmap_path.exists():
            with open(cmap_path, "r", encoding="utf-8") as f:
                class_to_idx = json.load(f)
        else:
            # Hard-coded canonical fallback matching training order
            class_to_idx = {"overripe": 0, "ripe": 1, "semi_ripe": 2, "unripe": 3}

    num_classes = len(class_to_idx)
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    class_names = [idx_to_class[i] for i in range(num_classes)]

    state_dict = payload.get("model_state_dict", payload)
    model = _build_model(num_classes)
    model.load_state_dict(state_dict)
    model.eval()

    result = (model, class_names, idx_to_class, torch.device("cpu"))
    _model_cache[cache_key] = result
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# Core prediction function
# ═══════════════════════════════════════════════════════════════════════════════

def predict_ripeness(
    image_input: Union[str, Path, "Image.Image"],
    model_path: Union[str, Path] = DEFAULT_MODEL_PATH,
) -> Dict[str, Any]:
    """
    Predict banana ripeness from a single image.

    Parameters
    ----------
    image_input : str | Path | PIL.Image.Image
        File path to an image or a pre-loaded PIL.Image.Image.
    model_path : str | Path
        Path to the .pt checkpoint file.

    Returns
    -------
    dict with keys: status, predicted_class, confidence, probabilities,
                    low_confidence, warning, description,
                    inference_time_ms, model_version, error
    """
    transform = _build_transform()
    t0 = time.perf_counter()

    # ── Input validation & loading ─────────────────────────────────────────────
    if isinstance(image_input, (str, Path)):
        image_input = Path(image_input)
        if not image_input.exists():
            return _error_response(f"Image file not found: {image_input}", t0)
        if image_input.stat().st_size > MAX_FILE_MB * 1024 * 1024:
            return _error_response(
                f"Image file exceeds {MAX_FILE_MB} MB size limit.", t0
            )
        try:
            img = Image.open(image_input).convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            return _error_response(f"Cannot read image: {exc}", t0)
    elif isinstance(image_input, Image.Image):
        img = image_input.convert("RGB")
    else:
        return _error_response(
            f"Unsupported image_input type: {type(image_input).__name__}. "
            "Expected file path or PIL.Image.Image.", t0
        )

    # ── Model loading ──────────────────────────────────────────────────────────
    try:
        model, class_names, idx_to_class, device = load_model(model_path)
    except FileNotFoundError as exc:
        return _error_response(str(exc), t0)
    except Exception as exc:
        return _error_response(f"Failed to load model: {exc}", t0)

    # ── Inference ──────────────────────────────────────────────────────────────
    try:
        tensor = transform(img).unsqueeze(0).to(device)  # (1, 3, 224, 224)
        with torch.no_grad():
            logits = model(tensor)
        probs = F.softmax(logits, dim=1).squeeze(0).cpu()
        pred_idx = int(torch.argmax(probs).item())
        confidence = float(probs[pred_idx].item())
    except Exception as exc:
        return _error_response(f"Inference error: {exc}", t0)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    predicted_class = idx_to_class[pred_idx]
    low_confidence = confidence < LOW_CONFIDENCE_THRESH

    prob_dict = {class_names[i]: round(float(probs[i].item()), 4)
                 for i in range(len(class_names))}

    warning = None
    if low_confidence:
        # Find top-2 classes for clearer warning
        sorted_probs = sorted(prob_dict.items(), key=lambda x: x[1], reverse=True)
        runner_up = sorted_probs[1][0] if len(sorted_probs) > 1 else "unknown"
        warning = (
            f"Low confidence ({confidence*100:.1f}%). Banana may be visually transitional "
            f"between '{predicted_class}' and '{runner_up}'. Manual inspection recommended."
        )

    return {
        "status":            "ok",
        "predicted_class":   predicted_class,
        "confidence":        round(confidence, 4),
        "probabilities":     prob_dict,
        "low_confidence":    low_confidence,
        "warning":           warning,
        "description":       CLASS_DESCRIPTIONS.get(predicted_class, ""),
        "inference_time_ms": round(elapsed_ms, 2),
        "model_version":     "ripeness_preserving_experiment_v1.2",
        "error":             None,
    }


def _error_response(message: str, t0: float) -> Dict[str, Any]:
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "status":            "error",
        "predicted_class":   None,
        "confidence":        None,
        "probabilities":     None,
        "low_confidence":    None,
        "warning":           None,
        "description":       None,
        "inference_time_ms": round(elapsed_ms, 2),
        "model_version":     "ripeness_preserving_experiment_v1.2",
        "error":             message,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# CLI entry point
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Banana Ripeness Inference (ripeness_preserving_experiment)")
    parser.add_argument("image", type=str, help="Path to banana image")
    parser.add_argument("--model", type=str, default=str(DEFAULT_MODEL_PATH),
                        help="Path to .pt model file")
    args = parser.parse_args()

    result = predict_ripeness(args.image, model_path=args.model)
    print(json.dumps(result, indent=2, ensure_ascii=False))
