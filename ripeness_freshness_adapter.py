#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
ripeness_freshness_adapter.py
==============================
Isolated integration adapter between:

  (A) Ripeness Model  — ripeness_preserving_experiment (MobileNetV3-Small, 4-class)
      Input:  Image (file path or PIL.Image)
      Output: predicted_class, confidence, probabilities

  (B) Freshness / Expiry Model — AI mini project / ColdSense ExpiryInferencePipeline
      Input:  category, harvest_date / manufacturing_date, [photo], [temp/humidity]
      Output: visual_condition, estimated_remaining_days, expiry_window, sellable

COMPATIBILITY REPORT (auto-generated)
---------------------------------------
The ripeness model outputs 4 classes: overripe, ripe, semi_ripe, unripe.
The freshness model's Tier-1 visual extractor expects a proprietary
MobileNetV3 backbone with an 8-stage USDA taxonomy and a 32-dim embedding
head — a completely different architecture. The freshness model does NOT
accept pre-computed ripeness class labels or probabilities as features.

Integration mode adopted:
  PARALLEL INDEPENDENT EXECUTION
  - The ripeness model receives the image and returns its 4-class result.
  - The freshness pipeline receives the raw PIL Image via its standard
    `photo` key, and runs its own Tier-1 vision internally (or gracefully
    falls back to tabular-only mode if its vision weights are missing).
  - Outputs from both pipelines are merged into a single combined response.
  - Neither model's weights, preprocessing, or endpoints are modified.
  - The adapter NEVER interprets ripeness as exact shelf life or food safety.

Usage (Python API)
------------------
    from ripeness_freshness_adapter import run_integrated_prediction

    result = run_integrated_prediction(
        image_path="banana.jpg",
        category="banana",
        harvest_date="2026-09-20",        # or manufacturing_date=
        storage_temperature=13.5,
        humidity=90.0,
    )
    print(result)

Usage (CLI)
-----------
    python ripeness_freshness_adapter.py banana.jpg \
        --category banana \
        --harvest-date 2026-09-20 \
        --storage-temperature 13.5 \
        --humidity 90.0
"""

import sys
import json
import time
import argparse
import datetime
from pathlib import Path
from typing import Optional, Dict, Any, Union

# ── Project roots ──────────────────────────────────────────────────────────────
BANANA_ROOT = Path(__file__).resolve().parent
MINI_ROOT   = BANANA_ROOT.parent / "AI mini project"

# Add both project roots so both import namespaces resolve
for root in [str(BANANA_ROOT), str(MINI_ROOT)]:
    if root not in sys.path:
        sys.path.insert(0, root)

from ripeness_inference import predict_ripeness, DEFAULT_MODEL_PATH, load_model


# ── Constants ──────────────────────────────────────────────────────────────────
RIPENESS_TO_VISUAL_DESCRIPTION = {
    "unripe":    "Unripe — fully or mostly green peel",
    "semi_ripe": "Semi-Ripe — green-to-yellow transition",
    "ripe":      "Ripe — predominantly yellow peel, peak ripeness",
    "overripe":  "Overripe — heavily spotted or brown peel",
}

# Food-safety advisory: do NOT claim exact shelf life from ripeness class alone
RIPENESS_SAFETY_DISCLAIMER = (
    "Visual ripeness is an indicator of biological maturity stage only. "
    "It does NOT determine exact shelf life or food safety. "
    "Storage conditions (temperature, humidity), handling, variety, "
    "and supply chain history all influence actual remaining shelf life."
)


# ═══════════════════════════════════════════════════════════════════════════════
# Freshness pipeline loader (lazy, graceful fallback)
# ═══════════════════════════════════════════════════════════════════════════════

_freshness_pipeline = None
_freshness_load_error: Optional[str] = None


def _load_freshness_pipeline():
    """
    Attempt to lazily load the ExpiryInferencePipeline from AI mini project.
    Returns (pipeline_or_None, error_str_or_None).
    """
    global _freshness_pipeline, _freshness_load_error
    if _freshness_pipeline is not None or _freshness_load_error is not None:
        return _freshness_pipeline, _freshness_load_error

    if not MINI_ROOT.exists():
        _freshness_load_error = f"AI mini project directory not found at {MINI_ROOT}"
        return None, _freshness_load_error

    models_dir = MINI_ROOT / "models"
    try:
        from src.pipeline.inference import ExpiryInferencePipeline
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _freshness_pipeline = ExpiryInferencePipeline(
                models_dir=str(models_dir), device="cpu"
            )
        return _freshness_pipeline, None
    except ImportError as exc:
        _freshness_load_error = f"Cannot import ExpiryInferencePipeline: {exc}"
    except FileNotFoundError as exc:
        _freshness_load_error = f"Freshness model files missing: {exc}"
    except Exception as exc:
        _freshness_load_error = f"Failed to initialize freshness pipeline: {exc}"

    return None, _freshness_load_error


# ═══════════════════════════════════════════════════════════════════════════════
# Adapter layer: ripeness → no conversion needed (pass raw image)
# ═══════════════════════════════════════════════════════════════════════════════

def _resolve_image(image_input):
    """Resolve a path or PIL Image to a PIL.Image.Image object."""
    from PIL import Image
    if isinstance(image_input, (str, Path)):
        image_input = Path(image_input)
        if not image_input.exists():
            raise FileNotFoundError(f"Image not found: {image_input}")
        return Image.open(image_input).convert("RGB")
    elif hasattr(image_input, "convert"):
        return image_input.convert("RGB")
    else:
        raise TypeError(f"Unsupported image type: {type(image_input)}")


# ═══════════════════════════════════════════════════════════════════════════════
# Main integrated prediction
# ═══════════════════════════════════════════════════════════════════════════════

def run_integrated_prediction(
    image_path: Union[str, Path],
    category: str = "banana",
    harvest_date: Optional[str] = None,
    manufacturing_date: Optional[str] = None,
    verified_expiry: Optional[str] = None,
    storage_temperature: Optional[float] = None,
    humidity: Optional[float] = None,
    supplier: Optional[str] = None,
    ripeness_model_path: Union[str, Path] = DEFAULT_MODEL_PATH,
    current_date: Optional[datetime.date] = None,
) -> Dict[str, Any]:
    """
    Run ripeness and freshness models in parallel on the same image.

    Parameters
    ----------
    image_path            : path or PIL.Image.Image
    category              : produce category for freshness pipeline (e.g. "banana")
    harvest_date          : ISO date string YYYY-MM-DD (optional)
    manufacturing_date    : ISO date string YYYY-MM-DD (optional)
    verified_expiry       : ISO date string YYYY-MM-DD (optional)
    storage_temperature   : float °C (optional)
    humidity              : float %RH (optional)
    supplier              : supplier name string (optional)
    ripeness_model_path   : path to ripeness .pt model file
    current_date          : date to use as "today" (optional, defaults to today)

    Returns
    -------
    dict with keys:
      ripeness            — ripeness model output (see ripeness_inference.py)
      freshness           — freshness/expiry model output (or error dict)
      integration_mode    — description of how the two models are combined
      disclaimer          — food safety/shelf-life caveat
      total_time_ms       — wall-clock time of the full combined call
    """
    t0 = time.perf_counter()
    if current_date is None:
        current_date = datetime.date.today()

    # ── Step 1: Resolve image ──────────────────────────────────────────────────
    try:
        pil_image = _resolve_image(image_path)
    except (FileNotFoundError, TypeError) as exc:
        elapsed = (time.perf_counter() - t0) * 1000.0
        return {
            "status": "error",
            "error": str(exc),
            "ripeness": None,
            "freshness": None,
            "integration_mode": "FAILED — image could not be resolved",
            "disclaimer": RIPENESS_SAFETY_DISCLAIMER,
            "total_time_ms": round(elapsed, 2),
        }

    # ── Step 2: Run ripeness model ─────────────────────────────────────────────
    ripeness_result = predict_ripeness(pil_image, model_path=ripeness_model_path)

    # ── Step 3: Load freshness pipeline ───────────────────────────────────────
    freshness_pipeline, freshness_error = _load_freshness_pipeline()

    # ── Step 4: Build freshness input payload ──────────────────────────────────
    freshness_result = None
    freshness_integration_note = None

    if freshness_pipeline is not None:
        freshness_input = {
            "category":            category,
            "product_name":        "banana",
            "harvest_date":        harvest_date,
            "manufacturing_date":  manufacturing_date,
            "verified_expiry":     verified_expiry,
            "storage_temperature": storage_temperature,
            "humidity":            humidity,
            "supplier":            supplier,
            "photo":               pil_image,   # Raw image — freshness model uses its own vision
        }
        try:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                freshness_result = freshness_pipeline.predict(
                    freshness_input, current_date=current_date
                )
            freshness_integration_note = (
                "Freshness pipeline received raw PIL image via its 'photo' key. "
                "It processed the image through its own Tier-1 visual extractor independently. "
                "Ripeness probabilities from the 4-class model are NOT fed into the freshness pipeline."
            )
        except Exception as exc:
            freshness_result = {
                "status": "error",
                "error": f"Freshness pipeline execution failed: {exc}"
            }
            freshness_integration_note = "Freshness pipeline raised an exception."
    else:
        freshness_result = {
            "status": "unavailable",
            "error": freshness_error,
            "note": (
                "The ColdSense ExpiryInferencePipeline could not be loaded. "
                "The ripeness result above is fully independent and still valid."
            )
        }
        freshness_integration_note = (
            f"Freshness pipeline not available: {freshness_error}"
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "status": "ok",
        "ripeness": ripeness_result,
        "freshness": freshness_result,
        "integration_mode": "PARALLEL_INDEPENDENT",
        "integration_note": freshness_integration_note,
        "disclaimer": RIPENESS_SAFETY_DISCLAIMER,
        "total_time_ms": round(elapsed_ms, 2),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# CLI entry point
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Ripeness + Freshness / Expiry Integrated Adapter",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("image", type=str, help="Path to banana image")
    parser.add_argument("--category", default="banana")
    parser.add_argument("--harvest-date", default=None)
    parser.add_argument("--manufacturing-date", default=None)
    parser.add_argument("--verified-expiry", default=None)
    parser.add_argument("--storage-temperature", type=float, default=None)
    parser.add_argument("--humidity", type=float, default=None)
    parser.add_argument("--supplier", default=None)
    parser.add_argument("--ripeness-model", default=str(DEFAULT_MODEL_PATH))
    args = parser.parse_args()

    result = run_integrated_prediction(
        image_path=args.image,
        category=args.category,
        harvest_date=args.harvest_date,
        manufacturing_date=args.manufacturing_date,
        verified_expiry=args.verified_expiry,
        storage_temperature=args.storage_temperature,
        humidity=args.humidity,
        supplier=args.supplier,
        ripeness_model_path=args.ripeness_model,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
