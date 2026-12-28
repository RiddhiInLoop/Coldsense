#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
test_ripeness_integration.py
=============================
Unit and integration tests for:
  - ripeness_inference.py  (standalone ripeness model)
  - ripeness_freshness_adapter.py  (integration adapter)

Tests cover:
  1.  Module import and model load
  2.  All four class predictions (using synthetic image patches of known color)
  3.  Invalid image path
  4.  Corrupt / non-image file
  5.  PIL Image input (instead of file path)
  6.  Output schema / shape validation
  7.  Class mapping consistency
  8.  Repeatable / deterministic preprocessing (same image → same output)
  9.  Tensor shape correctness (3, 224, 224)
  10. Low-confidence warning trigger
  11. Adapter: parallel execution and merged output schema
  12. Adapter: tabular-only fallback (no harvest_date, no photo)
  13. Adapter: response when freshness pipeline unavailable
  14. Adapter: ripeness model missing file

Run with:
    python test_ripeness_integration.py
    python -m pytest test_ripeness_integration.py -v
"""

import sys
import os
import json
import tempfile
import shutil
from pathlib import Path
from typing import Dict, Any

import torch
import numpy as np
from PIL import Image

# ── Add project root to path ───────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ripeness_inference import (
    predict_ripeness,
    load_model,
    _build_transform,
    AspectRatioPreservingPadResize,
    DEFAULT_MODEL_PATH,
    CLASS_DESCRIPTIONS,
    IMG_SIZE,
)
from ripeness_freshness_adapter import (
    run_integrated_prediction,
    _load_freshness_pipeline,
    RIPENESS_SAFETY_DISCLAIMER,
    DEFAULT_MODEL_PATH as ADAPTER_DEFAULT_MODEL,
)

# ── ANSI colours for readable output ─────────────────────────────────────────
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
RESET  = "\033[0m"
BOLD   = "\033[1m"

PASS_ICON = "✓"
FAIL_ICON = "✗"
SKIP_ICON = "○"


class TestResult:
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.skipped = 0
        self.failures = []

    def report(self, name: str, ok: bool, detail: str = "", skip: bool = False):
        if skip:
            self.skipped += 1
            print(f"  {YELLOW}{SKIP_ICON}{RESET} {name}  ({detail})")
        elif ok:
            self.passed += 1
            print(f"  {GREEN}{PASS_ICON}{RESET} {name}")
        else:
            self.failed += 1
            self.failures.append((name, detail))
            print(f"  {RED}{FAIL_ICON}{RESET} {name}  — {detail}")


R = TestResult()


# ═══════════════════════════════════════════════════════════════════════════════
# Helper utilities
# ═══════════════════════════════════════════════════════════════════════════════

def _make_synthetic_image(color_rgb=(200, 200, 200), size=(100, 80)):
    """Create a synthetic PIL Image of a given solid colour and size."""
    img = Image.new("RGB", size, color_rgb)
    return img


def _save_temp_image(img: Image.Image, suffix=".jpg") -> Path:
    tf = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    img.save(tf.name)
    tf.close()
    return Path(tf.name)


def _validate_ripeness_schema(result: Dict[str, Any]) -> str:
    """Return error string if schema is invalid, or '' if valid."""
    required = {
        "status", "predicted_class", "confidence", "probabilities",
        "low_confidence", "warning", "description", "inference_time_ms",
        "model_version", "error"
    }
    missing = required - set(result.keys())
    if missing:
        return f"Missing keys: {missing}"

    if result["status"] == "ok":
        if result["predicted_class"] not in CLASS_DESCRIPTIONS:
            return f"predicted_class '{result['predicted_class']}' not in CLASS_DESCRIPTIONS"
        if not (0.0 <= result["confidence"] <= 1.0):
            return f"confidence {result['confidence']} out of [0,1]"
        if not isinstance(result["probabilities"], dict):
            return "probabilities is not a dict"
        if set(result["probabilities"].keys()) != set(CLASS_DESCRIPTIONS.keys()):
            return f"probability keys mismatch: {result['probabilities'].keys()}"
        total = sum(result["probabilities"].values())
        if not (0.99 <= total <= 1.01):
            return f"probabilities do not sum to 1 (got {total:.4f})"
        if not isinstance(result["low_confidence"], bool):
            return "low_confidence not bool"
    return ""


# ═══════════════════════════════════════════════════════════════════════════════
# Test suite
# ═══════════════════════════════════════════════════════════════════════════════

def test_imports():
    print(f"\n{BOLD}[1] Import & Module Tests{RESET}")
    try:
        import ripeness_inference
        R.report("ripeness_inference module imports cleanly", True)
    except Exception as e:
        R.report("ripeness_inference module imports cleanly", False, str(e))

    try:
        import ripeness_freshness_adapter
        R.report("ripeness_freshness_adapter module imports cleanly", True)
    except Exception as e:
        R.report("ripeness_freshness_adapter module imports cleanly", False, str(e))


def test_model_load():
    print(f"\n{BOLD}[2] Model Load Tests{RESET}")
    model_exists = DEFAULT_MODEL_PATH.exists()
    R.report("Default model path exists", model_exists,
             f"Not found at {DEFAULT_MODEL_PATH}")

    if model_exists:
        try:
            model, class_names, idx_to_class, device = load_model(DEFAULT_MODEL_PATH)
            R.report("Model loads without error", True)
            R.report("Correct number of classes (4)",
                     len(class_names) == 4,
                     f"Got {len(class_names)}")
            expected_classes = {"overripe", "ripe", "semi_ripe", "unripe"}
            R.report("Class names match expected mapping",
                     set(class_names) == expected_classes,
                     f"Got {set(class_names)}")
            # Head shape check
            head_weight = model.classifier[3].weight
            R.report(f"Classifier head shape is [4, 1024]",
                     head_weight.shape == torch.Size([4, 1024]),
                     f"Got {head_weight.shape}")
        except Exception as e:
            R.report("Model loads without error", False, str(e))
    else:
        R.report("Model loads without error", False,
                 "SKIPPED — model file not found", skip=True)


def test_class_mapping():
    print(f"\n{BOLD}[3] Class Mapping Consistency Tests{RESET}")
    try:
        model, class_names, idx_to_class, device = load_model(DEFAULT_MODEL_PATH)
        expected = {0: "overripe", 1: "ripe", 2: "semi_ripe", 3: "unripe"}
        R.report("idx_to_class matches canonical mapping",
                 idx_to_class == expected,
                 f"Got {idx_to_class}")
        for cls in expected.values():
            R.report(f"Class '{cls}' has a description",
                     cls in CLASS_DESCRIPTIONS,
                     f"'{cls}' missing from CLASS_DESCRIPTIONS")
    except Exception as e:
        R.report("Class mapping check", False, str(e))


def test_preprocessing_determinism():
    print(f"\n{BOLD}[4] Preprocessing Determinism & Shape Tests{RESET}")
    transform = _build_transform()
    from torchvision import transforms

    # Test non-square image (BananaID-like 3:2 aspect ratio)
    img_rect = _make_synthetic_image(color_rgb=(200, 185, 100), size=(384, 256))
    t1 = transform(img_rect)
    t2 = transform(img_rect)
    R.report("Transform is deterministic (same image → identical tensor)",
             torch.allclose(t1, t2))
    R.report(f"Output tensor shape is [3, {IMG_SIZE}, {IMG_SIZE}]",
             t1.shape == torch.Size([3, IMG_SIZE, IMG_SIZE]),
             f"Got {t1.shape}")

    # Square image
    img_sq = _make_synthetic_image(color_rgb=(150, 200, 100), size=(256, 256))
    t_sq = transform(img_sq)
    R.report("Square image also produces [3, 224, 224] tensor",
             t_sq.shape == torch.Size([3, IMG_SIZE, IMG_SIZE]),
             f"Got {t_sq.shape}")

    # AspectRatioPreservingPadResize correctness
    resizer = AspectRatioPreservingPadResize(target_size=224, fill=(185, 185, 185))
    out_rect = resizer(img_rect)
    out_sq = resizer(img_sq)
    R.report(f"AspectRatioPreservingPadResize: rect input → 224×224",
             out_rect.size == (224, 224), f"Got {out_rect.size}")
    R.report(f"AspectRatioPreservingPadResize: square input → 224×224",
             out_sq.size == (224, 224), f"Got {out_sq.size}")

    # Verify aspect ratio preserved — for a 384×256 image, scaled to 224×224:
    # scale = 224/384 ≈ 0.583, so new dimensions are (224, 149)
    # Horizontal extent should be full 224, vertical should be ~149
    w, h = img_rect.size  # 384 × 256
    scale = 224 / max(w, h)
    expected_h = max(1, int(round(h * scale)))
    expected_w = max(1, int(round(w * scale)))
    # Sample a pixel at the padded border (should be near the fill colour)
    arr = np.array(out_rect)
    pad_y = (224 - expected_h) // 2
    if pad_y > 0:
        border_pixel = arr[pad_y // 2, 112]  # In the top padding region
        fill_match = all(abs(int(border_pixel[c]) - 185) < 20 for c in range(3))
        R.report("Padding fill region is approximately neutral grey (185,185,185)",
                 fill_match, f"Border pixel: {border_pixel}")
    else:
        R.report("Padding fill region check", True)  # No padding for this image


def test_output_schema():
    print(f"\n{BOLD}[5] Output Schema Validation{RESET}")
    if not DEFAULT_MODEL_PATH.exists():
        R.report("Output schema (skipped — model missing)", False,
                 "SKIPPED", skip=True)
        return
    img = _make_synthetic_image(color_rgb=(220, 200, 50))
    result = predict_ripeness(img)
    err = _validate_ripeness_schema(result)
    R.report("Output schema is complete and valid", err == "", err)


def test_all_four_classes():
    """
    Verify the model produces a valid prediction for synthetic images of
    each dominant color roughly associated with each ripeness stage.
    We cannot guarantee the model predicts the 'correct' class on synthetic
    solid-color patches, but we verify it returns valid, reproducible output.
    """
    print(f"\n{BOLD}[6] All Four Class Predictions (Synthetic Images){RESET}")
    if not DEFAULT_MODEL_PATH.exists():
        R.report("Four-class predictions (skipped — model missing)", False,
                 "SKIPPED", skip=True)
        return

    color_map = {
        "unripe":    (100, 160, 60),    # green
        "semi_ripe": (180, 200, 80),    # greenish-yellow
        "ripe":      (240, 200, 30),    # yellow
        "overripe":  (130, 80, 30),     # brown
    }

    for cls_name, rgb in color_map.items():
        img = _make_synthetic_image(color_rgb=rgb, size=(120, 90))
        result = predict_ripeness(img)
        schema_err = _validate_ripeness_schema(result)
        R.report(
            f"Prediction on {cls_name}-coloured image — valid schema",
            result["status"] == "ok" and schema_err == "",
            schema_err or result.get("error", "")
        )
        # Check result is reproducible
        result2 = predict_ripeness(img)
        R.report(
            f"Prediction on {cls_name}-coloured image — repeatable",
            result["predicted_class"] == result2["predicted_class"] and
            abs(result["confidence"] - result2["confidence"]) < 1e-5,
            f"Got {result['predicted_class']}→{result2['predicted_class']}"
        )


def test_invalid_inputs():
    print(f"\n{BOLD}[7] Invalid Input Handling{RESET}")

    # Missing file
    result = predict_ripeness("nonexistent_banana_xyz.jpg")
    R.report("Missing file → status=error",
             result["status"] == "error" and result["error"] is not None,
             f"Got status={result['status']}")

    # Non-image file (text file)
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False, mode="w") as f:
        f.write("this is not a valid JPEG")
        tmp_path = Path(f.name)
    try:
        result = predict_ripeness(tmp_path)
        R.report("Non-image file → status=error",
                 result["status"] == "error" and result["error"] is not None,
                 f"Got status={result['status']}")
    finally:
        tmp_path.unlink(missing_ok=True)

    # Wrong type
    result = predict_ripeness(12345)
    R.report("Wrong input type (int) → status=error",
             result["status"] == "error" and result["error"] is not None,
             f"Got status={result['status']}")

    # PIL Image directly (valid)
    img = _make_synthetic_image((200, 180, 50))
    result = predict_ripeness(img)
    R.report("PIL Image directly → status=ok",
             result["status"] == "ok",
             result.get("error", ""))

    # Non-existent model path
    result = predict_ripeness(img, model_path="models/nonexistent_xyz.pt")
    R.report("Non-existent model path → status=error",
             result["status"] == "error",
             f"Got status={result['status']}")


def test_low_confidence_warning():
    print(f"\n{BOLD}[8] Low-Confidence Warning{RESET}")
    if not DEFAULT_MODEL_PATH.exists():
        R.report("Low-confidence warning (skipped — model missing)", False,
                 "SKIPPED", skip=True)
        return

    # Ambiguous transitional-colored image — grey approximates borderline
    img = _make_synthetic_image(color_rgb=(180, 165, 90), size=(100, 100))
    result = predict_ripeness(img)
    R.report("Low-confidence flag is a bool",
             isinstance(result.get("low_confidence"), bool),
             f"Got {type(result.get('low_confidence'))}")
    R.report("When low_confidence=True, warning is non-null",
             not result["low_confidence"] or result["warning"] is not None,
             "Warning is None despite low confidence flag")
    R.report("When low_confidence=False, warning is None",
             result["low_confidence"] or result["warning"] is None,
             f"Warning: {result.get('warning')}")


def test_adapter_schema():
    print(f"\n{BOLD}[9] Adapter Output Schema Tests{RESET}")
    if not DEFAULT_MODEL_PATH.exists():
        R.report("Adapter schema (skipped — model missing)", False,
                 "SKIPPED", skip=True)
        return

    img = _make_synthetic_image((220, 195, 40))
    tmp = _save_temp_image(img)
    try:
        result = run_integrated_prediction(
            image_path=tmp,
            category="banana",
            harvest_date="2026-09-20",
            storage_temperature=13.5,
            humidity=90.0,
        )
        required_top = {"status", "ripeness", "freshness", "integration_mode",
                        "disclaimer", "total_time_ms"}
        missing = required_top - set(result.keys())
        R.report("Adapter output has all top-level keys", missing == set(), str(missing))
        R.report("Adapter status is 'ok'",
                 result.get("status") == "ok",
                 f"Got status={result.get('status')}")
        R.report("Adapter ripeness result is populated",
                 result.get("ripeness") is not None and
                 result["ripeness"].get("status") == "ok",
                 f"ripeness={result.get('ripeness', {}).get('status')}")
        R.report("Adapter integration_mode is PARALLEL_INDEPENDENT",
                 result.get("integration_mode") == "PARALLEL_INDEPENDENT",
                 f"Got {result.get('integration_mode')}")
        R.report("Adapter disclaimer present",
                 bool(result.get("disclaimer")))
        R.report("total_time_ms is a positive float",
                 isinstance(result.get("total_time_ms"), float) and result["total_time_ms"] > 0,
                 f"Got {result.get('total_time_ms')}")
    finally:
        tmp.unlink(missing_ok=True)


def test_adapter_missing_image():
    print(f"\n{BOLD}[10] Adapter Error Handling — Missing Image{RESET}")
    result = run_integrated_prediction(
        image_path="nonexistent_banana.jpg",
        category="banana",
        harvest_date="2026-09-20",
    )
    R.report("Adapter returns error for missing image",
             result.get("status") == "error" and result.get("error") is not None,
             f"Got status={result.get('status')}, error={result.get('error')}")


def test_adapter_ripeness_only():
    """Test that adapter works and ripeness result is always present,
    even if freshness pipeline is unavailable."""
    print(f"\n{BOLD}[11] Adapter — Ripeness Result Always Present{RESET}")
    if not DEFAULT_MODEL_PATH.exists():
        R.report("Ripeness-only adapter (skipped — model missing)", False,
                 "SKIPPED", skip=True)
        return

    img = _make_synthetic_image((220, 195, 40))
    tmp = _save_temp_image(img)
    try:
        result = run_integrated_prediction(
            image_path=tmp,
            category="banana",
            harvest_date="2026-09-20",
        )
        R.report("Ripeness result present regardless of freshness status",
                 result.get("ripeness") is not None and
                 result["ripeness"].get("status") in ("ok", "error"),
                 f"ripeness={result.get('ripeness')}")
        R.report("Freshness result key always present",
                 "freshness" in result,
                 "Key 'freshness' missing from adapter output")
    finally:
        tmp.unlink(missing_ok=True)


def test_freshness_pipeline_load():
    print(f"\n{BOLD}[12] Freshness Pipeline Load Test{RESET}")
    pipeline, error = _load_freshness_pipeline()
    if pipeline is not None:
        R.report("ExpiryInferencePipeline loads successfully", True)
        R.report("Pipeline has model_version attribute",
                 hasattr(pipeline, "model_version"))
        R.report("Pipeline has predict method",
                 callable(getattr(pipeline, "predict", None)))
        R.report("Pipeline has vision_extractor attribute",
                 hasattr(pipeline, "vision_extractor"))

        # Run a tabular-only prediction
        try:
            res = pipeline.predict({
                "category": "banana",
                "harvest_date": "2026-09-20",
                "storage_temperature": 13.5,
                "humidity": 90.0,
            })
            required_keys = {
                "product", "visual_condition", "visual_confidence",
                "estimated_remaining_days", "expiry_window", "sellable",
                "sellability_confidence", "model_version"
            }
            missing = required_keys - set(res.keys())
            R.report("Freshness tabular-only prediction schema valid",
                     missing == set(), f"Missing keys: {missing}")
            R.report("estimated_remaining_days is non-negative",
                     res.get("estimated_remaining_days", -1) >= 0,
                     f"Got {res.get('estimated_remaining_days')}")
            R.report("sellable is a bool",
                     isinstance(res.get("sellable"), bool),
                     f"Got type={type(res.get('sellable'))}")
        except Exception as e:
            R.report("Freshness tabular-only prediction", False, str(e))
    else:
        R.report("ExpiryInferencePipeline loaded", False,
                 f"SKIPPED — {error}", skip=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Runner
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    print(f"\n{'='*60}")
    print(f"{BOLD}Banana Ripeness + Freshness Integration Test Suite{RESET}")
    print(f"{'='*60}")

    test_imports()
    test_model_load()
    test_class_mapping()
    test_preprocessing_determinism()
    test_output_schema()
    test_all_four_classes()
    test_invalid_inputs()
    test_low_confidence_warning()
    test_adapter_schema()
    test_adapter_missing_image()
    test_adapter_ripeness_only()
    test_freshness_pipeline_load()

    print(f"\n{'='*60}")
    total = R.passed + R.failed + R.skipped
    print(f"{BOLD}Results: {R.passed}/{total} passed, {R.failed} failed, {R.skipped} skipped{RESET}")
    if R.failures:
        print(f"\n{RED}Failures:{RESET}")
        for name, detail in R.failures:
            print(f"  {RED}✗{RESET} {name}: {detail}")
    print(f"{'='*60}\n")
    sys.exit(0 if R.failed == 0 else 1)


if __name__ == "__main__":
    main()
