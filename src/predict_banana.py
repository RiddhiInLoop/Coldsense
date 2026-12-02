"""
ColdSense -- Banana Ripeness Prediction Function
=================================================
Deployment interface for the final banana ripeness model.

Usage:
    from src.predict_banana import predict_banana
    result = predict_banana({"TGS20": 450.0, "TGS02": 2100.0, ...})

Returns:
    {
        "stage": int (1-5),
        "stage_probabilities": {"1": float, ..., "5": float},
        "model": "RandomForest",
        "status": "VALID" | "INPUT_OUT_OF_RANGE" | "INVALID_INPUT"
    }

IMPORTANT:
    This model predicts BANANA RIPENESS STAGE only.
    It does NOT predict freshness percentage, spoilage, remaining
    shelf life, or any other quality metric.
    Results apply to bananas only and cannot be generalised to
    other fruits.
"""

import os
import json
import math
import numpy as np
import joblib

# ---------------------------------------------------------------------------
# Resolve paths relative to this file (works regardless of cwd)
# ---------------------------------------------------------------------------
_HERE        = os.path.dirname(os.path.abspath(__file__))
_BASE        = os.path.dirname(_HERE)           # d:\Ai_project
_BANANA_DIR  = os.path.join(_BASE, "banana_model")  # moved here during reorganisation
_MODEL_PATH  = os.path.join(_BANANA_DIR, "final_banana_model.joblib")
_RANGES_PATH = os.path.join(_BANANA_DIR, "training_ranges.json")
_FEATS_PATH  = os.path.join(_BANANA_DIR, "final_banana_features.json")

# ---------------------------------------------------------------------------
# Lazy load model artefacts (loaded once on first call)
# ---------------------------------------------------------------------------
_model          = None
_training_ranges = None
_required_features = None
_model_name     = None

def _load_artefacts():
    global _model, _training_ranges, _required_features, _model_name

    if _model is not None:
        return  # already loaded

    if not os.path.isfile(_MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found: {_MODEL_PATH}\n"
            "Run step2_banana_model.py first to generate the model."
        )
    if not os.path.isfile(_RANGES_PATH):
        raise FileNotFoundError(
            f"Training ranges file not found: {_RANGES_PATH}"
        )
    if not os.path.isfile(_FEATS_PATH):
        raise FileNotFoundError(
            f"Feature list file not found: {_FEATS_PATH}"
        )

    _model = joblib.load(_MODEL_PATH)

    with open(_RANGES_PATH, "r") as f:
        _training_ranges = json.load(f)

    with open(_FEATS_PATH, "r") as f:
        feat_info = json.load(f)
    _required_features = feat_info["features"]
    _model_name        = feat_info.get("model_feature_set", "Unknown")


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _is_numeric(value):
    """Return True if value can be used as a float (not NaN, not Inf)."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return False, "non-numeric"
    if math.isnan(v):
        return False, "NaN"
    if math.isinf(v):
        return False, "infinite"
    return True, None


def _validate_input(sensors: dict):
    """
    Validate a sensor dictionary.

    Returns:
        (status, message, feature_vector or None)

    status is one of:
        "VALID"
        "INVALID_INPUT"
        "INPUT_OUT_OF_RANGE"
    """
    _load_artefacts()

    # 1. Check for missing features
    missing = [f for f in _required_features if f not in sensors]
    if missing:
        return (
            "INVALID_INPUT",
            f"Missing required features: {missing}",
            None,
        )

    # 2. Check numeric / NaN / Inf per feature
    values = []
    for feat in _required_features:
        ok, reason = _is_numeric(sensors[feat])
        if not ok:
            return (
                "INVALID_INPUT",
                f"Feature '{feat}' has invalid value ({reason}): {sensors[feat]}",
                None,
            )
        values.append(float(sensors[feat]))

    # 3. Check range against training min/max
    out_of_range = []
    for feat, val in zip(_required_features, values):
        lo = _training_ranges[feat]["min"]
        hi = _training_ranges[feat]["max"]
        if val < lo or val > hi:
            out_of_range.append(
                f"{feat}={val:.4g} (training range [{lo:.4g}, {hi:.4g}])"
            )

    if out_of_range:
        return (
            "INPUT_OUT_OF_RANGE",
            f"Features outside observed training range: {out_of_range}",
            None,
        )

    return "VALID", "OK", np.array(values, dtype=float)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def predict_banana(sensors: dict) -> dict:
    """
    Predict banana ripeness stage from sensor readings.

    Parameters
    ----------
    sensors : dict
        Dictionary mapping feature name -> numeric value.
        Must contain all required features (see final_banana_features.json).

    Returns
    -------
    dict with keys:
        stage              : int (1-5)  -- predicted ripeness stage
        stage_probabilities: dict       -- {"1": float, ..., "5": float}
        model              : str        -- model name
        status             : str        -- "VALID" | "INPUT_OUT_OF_RANGE" | "INVALID_INPUT"
        message            : str        -- human-readable status detail

    IMPORTANT:
        stage is BANANA RIPENESS STAGE, not freshness percentage,
        spoilage probability, or remaining shelf life.
    """
    _load_artefacts()

    status, message, feature_vector = _validate_input(sensors)

    if status != "VALID":
        return {
            "stage"               : None,
            "stage_probabilities" : None,
            "model"               : "RandomForest",
            "status"              : status,
            "message"             : message,
        }

    # Run model
    X = feature_vector.reshape(1, -1)
    stage_pred  = int(_model.predict(X)[0])
    stage_proba = _model.predict_proba(X)[0]
    classes     = [int(c) for c in _model.classes_]

    proba_dict = {str(cls): round(float(p), 6)
                  for cls, p in zip(classes, stage_proba)}

    return {
        "stage"               : stage_pred,
        "stage_probabilities" : proba_dict,
        "model"               : "RandomForest",
        "status"              : "VALID",
        "message"             : "OK",
    }


def get_required_features() -> list:
    """Return the list of required sensor feature names."""
    _load_artefacts()
    return list(_required_features)


def get_training_ranges() -> dict:
    """Return per-feature training min/max/mean/std."""
    _load_artefacts()
    return dict(_training_ranges)


# ---------------------------------------------------------------------------
# Quick smoke-test when run directly
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    _load_artefacts()
    feats = get_required_features()
    ranges = get_training_ranges()

    # Build a mid-range sample
    sample = {f: (ranges[f]["min"] + ranges[f]["max"]) / 2 for f in feats}
    result = predict_banana(sample)
    print("Smoke test (mid-range sample):")
    print(f"  Status : {result['status']}")
    print(f"  Stage  : {result['stage']}")
    probs = result["stage_probabilities"]
    print(f"  Probs  : { {k: round(v,3) for k,v in probs.items()} }")
    total = sum(probs.values())
    print(f"  Prob sum: {total:.6f}")
