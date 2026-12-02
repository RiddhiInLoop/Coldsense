"""
ColdSense -- Freshness & Spoilage Intelligence
===============================================
Main inference entry point for the Step 5 deployment pipeline.

ONE CLEAN ENTRY POINT:
    predict_freshness(input_data) -> structured result dict

ARCHITECTURE:
    Input -> validate() -> feature_engineering() -> model() -> post-process() -> output

IMPORTANT SCIENTIFIC DISTINCTIONS:
  A. REAL-DATA MODEL (Banana Ripeness)
       predict_banana_ripeness(sensors) -- from src/predict_banana.py (Step 2)
       Trained on University of Bath real sensor data.
       Predicts RIPENESS STAGE 1-5 only.
       GroupKFold accuracy ~98%.

  B. SYNTHETIC-DATA MODELS (All other fruits + Banana cold-storage)
       predict_freshness(input_data)
       Trained on EVIDENCE-CONSTRAINED SYNTHETIC cold-storage data.
       PROTOTYPE -- NOT experimentally validated.
       Suitable for system integration demos only.

NEVER conflate A and B. They have different validation status.

Raspberry Pi integration:
    Input dict can be constructed from live sensor readings:
      {
        "product": "Apple",
        "batch_id": "BATCH_001",
        "storage_hour": 120,
        "temp_c": 2.1,
        "humidity_pct": 92.0,
        "temp_history": [2.3, 2.1, 2.0, 1.9, 2.2, 2.1],
        ...
      }
    No synthetic CSV files are needed at runtime.
"""

import datetime
import math
import numpy as np

from src.validation       import full_input_validation, PRODUCT_ENC
from src.feature_engineering import (
    build_features, FRUIT_T_REF, FRUIT_CHILL_THRESH, FEATURE_ORDER
)
from src.model_loader     import (
    get_cold_storage_models, get_training_ranges,
    get_fruit_params, get_banana_ripeness_model,
)
from src.explanations     import (
    build_explanation, build_banana_explanation,
    build_reliability_indicator,
    classify_risk, classify_freshness,
    RISK_THRESHOLDS, FRESHNESS_THRESHOLDS,
)

# ---------------------------------------------------------------------------
# Module version
# ---------------------------------------------------------------------------
MODEL_VERSION = "1.0.0-prototype"
PIPELINE_NOTE = (
    "ColdSense Freshness & Spoilage Intelligence -- PROTOTYPE. "
    "Non-banana models trained on synthetic data. NOT experimentally validated."
)


# ---------------------------------------------------------------------------
# MAIN ENTRY POINT
# ---------------------------------------------------------------------------

def predict_freshness(input_data: dict) -> dict:
    """
    Main inference function for cold-storage Freshness & Spoilage Intelligence.

    Parameters
    ----------
    input_data : dict
        Required keys:
            product       (str)          -- fruit name
            storage_hour  (int/float)    -- hours in cold storage
            temp_c        (float)        -- current temperature (°C)

        Optional but recommended:
            batch_id      (str)          -- batch identifier
            humidity_pct  (float)        -- current relative humidity (%)
            temp_history  (list[float])  -- recent hourly temperatures
            hum_history   (list[float])  -- recent hourly humidities
            door_events   (list[int])    -- 1=door open event per hour
            hours_in_chilling (int)      -- cumulative hours below chill threshold

    Returns
    -------
    dict with keys:
        product, batch_id, freshness_index, freshness_status,
        remaining_shelf_life_days, spoilage_risk, spoilage_risk_pct,
        spoilage_status, spoiled, chilling_flag, temperature_exposure,
        prediction_timestamp, model_used, model_version, model_type,
        prediction_valid, confidence_reliability, warnings, explanation,
        feature_importances (if available), dashboard_data
    """
    timestamp = datetime.datetime.now().isoformat()

    # ------------------------------------------------------------------
    # STEP 1: VALIDATE
    # ------------------------------------------------------------------
    training_ranges = get_training_ranges()
    val_result = full_input_validation(input_data, training_ranges)

    if not val_result["valid"]:
        return _error_response(
            product     = input_data.get("product", "UNKNOWN"),
            batch_id    = input_data.get("batch_id", "UNKNOWN"),
            errors      = val_result["errors"],
            warnings    = val_result["warnings"],
            timestamp   = timestamp,
        )

    cleaned  = val_result["cleaned"]
    warnings = list(val_result["warnings"])  # carry forward soft warnings

    # ------------------------------------------------------------------
    # STEP 2: FEATURE ENGINEERING
    # ------------------------------------------------------------------
    feat_result  = build_features(cleaned)
    feature_vec  = feat_result["feature_vector"]
    feature_dict = feat_result["feature_dict"]
    chilling_flag = feat_result["chilling_flag"]
    temp_exposure = feat_result["temp_exposure"]
    t_ref         = feat_result["t_ref"]
    chill_thresh  = feat_result["chill_thresh"]

    # Add chilling warnings
    if chilling_flag == 1:
        thresh_str = f"{chill_thresh:.0f}°C" if chill_thresh is not None else "unknown"
        warnings.append(
            f"Chilling risk: current temperature ({cleaned['temp_c']:.1f}°C) "
            f"is below the documented chilling threshold for "
            f"{cleaned['product']} ({thresh_str}). "
            "No numerical chilling damage is applied -- flag-based warning only."
        )

    # Add degradation proximity warning
    # When storage_hour is a large fraction of L_ref, the sample-trained
    # prototype model becomes less reliable (under-represents near-spoilage
    # conditions in its 15% training sample).
    fruit_params_check = get_fruit_params()
    fp_check = fruit_params_check.get(cleaned["product"], {})
    l_ref_check = fp_check.get("l_ref", None)
    if l_ref_check is not None:
        storage_hour_val = float(cleaned.get("storage_hour", 0))
        pct_life = storage_hour_val / (l_ref_check * 24.0)
        if pct_life > 0.70:
            warnings.append(
                f"PROTOTYPE RELIABILITY WARNING: Batch age ({storage_hour_val/24:.1f} days) "
                f"is {pct_life*100:.0f}% of the reference shelf life "
                f"(L_ref={l_ref_check:.1f} days). "
                "The prototype model (trained on 15% sample) is less reliable "
                "at near-end-of-life conditions. Freshness and spoilage risk "
                "estimates carry higher uncertainty here. "
                "Retrain on the full dataset for production use."
            )

    # ------------------------------------------------------------------
    # STEP 3: RANGE CHECK BEFORE PREDICTION
    # ------------------------------------------------------------------
    prediction_valid = True
    out_of_range_features = []
    for feat, val in feature_dict.items():
        tr = training_ranges.get(feat)
        if tr is None:
            continue
        if val < tr["min"] or val > tr["max"]:
            out_of_range_features.append(
                f"{feat}={val:.4g} (range [{tr['min']:.4g}, {tr['max']:.4g}])"
            )

    if out_of_range_features:
        prediction_valid = False
        warnings.append(
            "Input feature(s) outside validated training range: "
            + "; ".join(out_of_range_features)
            + ". Predictions may be unreliable. Not silently extrapolating."
        )

    # ------------------------------------------------------------------
    # STEP 4: MODEL INFERENCE
    # ------------------------------------------------------------------
    models = get_cold_storage_models()
    X      = np.array(feature_vec, dtype=float).reshape(1, -1)

    # Shelf-life regression
    shelf_raw = float(models["shelf_life"]["model"].predict(X)[0])
    shelf_pred = max(0.0, shelf_raw)

    # Freshness regression
    fresh_raw  = float(models["freshness"]["model"].predict(X)[0])
    fresh_pred = float(np.clip(fresh_raw, 0.0, 100.0))

    # Spoilage classification
    spoil_pred   = int(models["spoilage"]["model"].predict(X)[0])
    spoil_proba  = models["spoilage"]["model"].predict_proba(X)[0]
    spoil_risk   = float(spoil_proba[1])   # probability of class 1 (spoiled)
    spoil_risk   = float(np.clip(spoil_risk, 0.0, 1.0))

    # Ensure consistency: if model says spoiled, freshness=0 and shelf=0
    if spoil_pred == 1:
        fresh_pred = 0.0
        shelf_pred = 0.0

    # ------------------------------------------------------------------
    # STEP 5: POST-PROCESSING
    # ------------------------------------------------------------------
    fresh_status  = classify_freshness(fresh_pred)
    spoil_status  = classify_risk(spoil_risk)
    spoiled_bool  = (spoil_pred == 1)

    # Fruit params for reference values
    fruit_params = get_fruit_params()
    fp           = fruit_params.get(cleaned["product"], {})
    l_ref        = fp.get("l_ref", 30.0)
    sl_min       = fp.get("sl_min_days", l_ref * 0.5)
    sl_max       = fp.get("sl_max_days", l_ref * 1.5)

    # ------------------------------------------------------------------
    # STEP 6: RELIABILITY INDICATOR
    # ------------------------------------------------------------------
    reliability = build_reliability_indicator(
        prediction_valid = prediction_valid,
        model_type       = "SYNTHETIC_PROTOTYPE",
        warnings         = warnings,
        feature_dict     = feature_dict,
        training_ranges  = training_ranges,
    )

    # ------------------------------------------------------------------
    # STEP 7: EXPLANATION
    # ------------------------------------------------------------------
    explanation = build_explanation(
        product               = cleaned["product"],
        freshness_index       = fresh_pred,
        remaining_shelf_life  = shelf_pred,
        spoilage_risk         = spoil_risk,
        spoiled               = spoiled_bool,
        chilling_flag         = chilling_flag,
        temp_exposure         = temp_exposure,
        storage_hour          = float(cleaned["storage_hour"]),
        prediction_valid      = prediction_valid,
        warnings              = warnings,
        feature_dict          = feature_dict,
    )

    # ------------------------------------------------------------------
    # STEP 8: DASHBOARD-READY STRUCTURE
    # ------------------------------------------------------------------
    storage_day   = float(cleaned["storage_hour"]) / 24.0
    spoil_date    = None
    if not spoiled_bool and shelf_pred > 0:
        from datetime import timedelta
        est_spoil = datetime.datetime.now() + timedelta(days=shelf_pred)
        spoil_date = est_spoil.strftime("%Y-%m-%d")

    dashboard_data = {
        "batch": {
            "product"     : cleaned["product"],
            "batch_id"    : cleaned["batch_id"],
            "storage_age_days": round(storage_day, 2),
        },
        "freshness": {
            "freshness_index"  : round(fresh_pred, 2),
            "freshness_status" : fresh_status,
            "label"            : "AI Freshness Index (simulation-derived)",
        },
        "spoilage": {
            "spoilage_risk"    : round(spoil_risk, 4),
            "spoilage_risk_pct": round(spoil_risk * 100, 1),
            "spoilage_status"  : spoil_status,
            "spoiled"          : spoiled_bool,
        },
        "shelf_life": {
            "remaining_days"           : round(shelf_pred, 2),
            "estimated_spoilage_date"  : spoil_date,
            "reference_l_ref_days"     : l_ref,
            "documented_range_days"    : f"{sl_min:.0f}-{sl_max:.0f}",
        },
        "environment": {
            "current_temp_c"           : round(cleaned["temp_c"], 3),
            "current_humidity_pct"     : round(cleaned.get("humidity_pct", 0), 2),
            "temperature_exposure"     : temp_exposure,
            "chilling_flag"            : bool(chilling_flag),
            "chilling_threshold_c"     : chill_thresh,
        },
        "explanation": {
            "main_explanation" : explanation,
            "warnings"         : warnings,
        },
        "model": {
            "model_used"       : "HistGradientBoosting (cold-storage prototype)",
            "model_version"    : MODEL_VERSION,
            "model_type"       : "SYNTHETIC_DATA_PROTOTYPE",
            "prediction_valid" : prediction_valid,
            "reliability"      : reliability["reliability"],
            "reliability_note" : reliability["reliability_note"],
            "scientific_warning": (
                "This model was trained on evidence-constrained synthetic "
                "cold-storage data. It has NOT been experimentally validated "
                "against real fruit quality measurements. "
                "Treat as a decision-support prototype."
            ),
        },
    }

    return {
        # Core fields
        "product"                  : cleaned["product"],
        "batch_id"                 : cleaned["batch_id"],
        # Freshness
        "freshness_index"          : round(fresh_pred, 2),
        "freshness_status"         : fresh_status,
        # Shelf life
        "remaining_shelf_life_days": round(shelf_pred, 2),
        "estimated_spoilage_date"  : spoil_date,
        # Spoilage
        "spoilage_risk"            : round(spoil_risk, 4),
        "spoilage_risk_pct"        : round(spoil_risk * 100, 1),
        "spoilage_status"          : spoil_status,
        "spoiled"                  : spoiled_bool,
        # Environment
        "chilling_flag"            : bool(chilling_flag),
        "chilling_threshold_c"     : chill_thresh,
        "temperature_exposure"     : temp_exposure,
        # Metadata
        "storage_age_days"         : round(storage_day, 2),
        "prediction_timestamp"     : timestamp,
        "model_used"               : "HistGradientBoosting",
        "model_version"            : MODEL_VERSION,
        "model_type"               : "SYNTHETIC_DATA_PROTOTYPE",
        "prediction_valid"         : prediction_valid,
        # Reliability
        "confidence_reliability"   : reliability,
        # Explanation
        "warnings"                 : warnings,
        "explanation"              : explanation,
        # Dashboard
        "dashboard_data"           : dashboard_data,
        # Status
        "status"                   : "OK",
    }


# ---------------------------------------------------------------------------
# BANANA RIPENESS (separate real-data model)
# ---------------------------------------------------------------------------

def predict_banana_ripeness_from_sensors(sensors: dict) -> dict:
    """
    Predict banana ripeness stage using the REAL University of Bath model.

    This is a SEPARATE function from predict_freshness().
    Uses 26 sensor features (Temp-int, Press-int, Humid-int, Temp-ext,
    Press-ext, Humid-ext, TGS20, TGS02, SGP, SpA410..SpL940).

    Returns:
        {
          "ripeness_stage": int (1-5),
          "stage_label": str,
          "stage_probabilities": dict,
          "model_type": "REAL_DATA_VALIDATED",
          "model_accuracy": "GroupKFold ~98.03%",
          "important_note": str,
          "explanation": str,
          "status": "OK" | "INVALID_INPUT" | "INPUT_OUT_OF_RANGE"
        }

    NOTE: This function relies on src/predict_banana.py from Step 2.
    """
    try:
        from src.predict_banana import predict_banana as _predict_banana
    except ImportError:
        return {
            "status"        : "MODULE_NOT_FOUND",
            "error"         : "src/predict_banana.py not found. Run Step 2 first.",
            "ripeness_stage": None,
        }

    result = _predict_banana(sensors)

    stage_labels = {
        1: "Very green (unripe)",
        2: "Green, beginning to ripen",
        3: "Yellow-green (turning)",
        4: "Yellow (ripe)",
        5: "Very ripe / overripe",
    }

    base = {
        "ripeness_stage"      : result.get("stage"),
        "stage_label"         : stage_labels.get(result.get("stage"), "Unknown"),
        "stage_probabilities" : result.get("stage_probabilities"),
        "model_type"          : "REAL_DATA_VALIDATED",
        "model_accuracy"      : "GroupKFold ~98.03% (University of Bath dataset)",
        "important_note"      : (
            "Ripeness stage is NOT equivalent to freshness percentage, "
            "remaining shelf life, or spoilage probability. "
            "This is the ONLY banana-specific model with real-data validation."
        ),
        "status"              : result.get("status", "UNKNOWN"),
        "message"             : result.get("message", ""),
    }

    if result.get("stage") is not None:
        temp_list = [v for k, v in sensors.items()
                     if k in ("Temp-int", "Temp-ext") and v is not None]
        base["explanation"] = build_banana_explanation(
            ripeness_stage  = result["stage"],
            probabilities   = result.get("stage_probabilities", {}),
            storage_hour    = 0,
            temp_readings   = [float(t) for t in temp_list if isinstance(t, (int, float))],
            warnings        = [],
        )

    return base


# ---------------------------------------------------------------------------
# COMBINED BANANA INTELLIGENCE (both models if sensors available)
# ---------------------------------------------------------------------------

def predict_banana_combined(
    cold_storage_input: dict,
    sensor_input: dict = None,
) -> dict:
    """
    Combined banana intelligence output.

    Returns both:
      1. Cold-storage freshness/spoilage estimate (SYNTHETIC prototype)
      2. Ripeness stage from real sensor data (REAL-DATA model, if sensors provided)

    Both outputs are clearly labelled with their different validation status.
    """
    cold_storage_input["product"] = "Banana"
    cold_result = predict_freshness(cold_storage_input)

    ripeness_result = None
    if sensor_input is not None:
        ripeness_result = predict_banana_ripeness_from_sensors(sensor_input)

    return {
        "product"          : "Banana",
        "batch_id"         : cold_storage_input.get("batch_id", "UNKNOWN"),
        "cold_storage_prediction": {
            "model_type"   : "SYNTHETIC_DATA_PROTOTYPE",
            "warning"      : (
                "This component uses the synthetic cold-storage model for Banana. "
                "It is a PROTOTYPE and has NOT been validated on real Banana "
                "cold-storage sensor data with independent quality labels."
            ),
            "freshness_index"          : cold_result.get("freshness_index"),
            "remaining_shelf_life_days": cold_result.get("remaining_shelf_life_days"),
            "spoilage_risk"            : cold_result.get("spoilage_risk"),
            "spoilage_status"          : cold_result.get("spoilage_status"),
            "chilling_flag"            : cold_result.get("chilling_flag"),
            "prediction_valid"         : cold_result.get("prediction_valid"),
            "warnings"                 : cold_result.get("warnings"),
        },
        "ripeness_prediction": ripeness_result,
        "interpretation"   : (
            "These are TWO SEPARATE intelligence outputs for Banana. "
            "The ripeness prediction uses REAL sensor data (Steps 1-2). "
            "The cold-storage prediction uses SYNTHETIC data (Steps 3-4). "
            "Do NOT interpret them as having equivalent scientific validity."
        ),
    }


# ---------------------------------------------------------------------------
# UTILITY: get supported fruits
# ---------------------------------------------------------------------------

def get_supported_fruits() -> list:
    """Return the list of supported products."""
    return sorted(PRODUCT_ENC.keys())


def get_model_info() -> dict:
    """Return model metadata for all loaded models."""
    models = get_cold_storage_models()
    return {
        "cold_storage_models": {
            task: {
                "model_name"      : info["metadata"]["model_name"],
                "n_features"      : info["metadata"]["n_features"],
                "training_data"   : info["metadata"]["training_data"],
                "scientific_warning": info["metadata"]["scientific_warning"],
            }
            for task, info in models.items()
        },
        "banana_ripeness_model": {
            "model_name"  : "RandomForest",
            "n_features"  : 26,
            "training_data": "Real University of Bath Banana Sensor Dataset",
            "accuracy"    : "GroupKFold ~98.03%",
            "target"      : "ripeness_stage (1-5)",
            "validation"  : "REAL_DATA_VALIDATED",
        },
        "pipeline_version" : MODEL_VERSION,
        "pipeline_note"    : PIPELINE_NOTE,
    }


# ---------------------------------------------------------------------------
# INTERNAL: error response structure
# ---------------------------------------------------------------------------

def _error_response(product, batch_id, errors, warnings, timestamp):
    return {
        "product"                   : product,
        "batch_id"                  : batch_id,
        "freshness_index"           : None,
        "freshness_status"          : None,
        "remaining_shelf_life_days" : None,
        "estimated_spoilage_date"   : None,
        "spoilage_risk"             : None,
        "spoilage_risk_pct"         : None,
        "spoilage_status"           : None,
        "spoiled"                   : None,
        "chilling_flag"             : None,
        "chilling_threshold_c"      : None,
        "temperature_exposure"      : None,
        "storage_age_days"          : None,
        "prediction_timestamp"      : timestamp,
        "model_used"                : None,
        "model_version"             : MODEL_VERSION,
        "model_type"                : None,
        "prediction_valid"          : False,
        "confidence_reliability"    : {
            "reliability"      : "INVALID",
            "reliability_note" : "Prediction blocked due to invalid input.",
            "issues"           : errors,
            "model_type"       : None,
        },
        "warnings"                  : warnings,
        "explanation"               : "Prediction blocked: " + "; ".join(errors),
        "dashboard_data"            : None,
        "status"                    : "INVALID_INPUT",
        "errors"                    : errors,
    }


# ---------------------------------------------------------------------------
# Quick smoke test when run directly
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import json

    print("ColdSense Freshness & Spoilage Intelligence -- Smoke Test")
    print("="*60)

    # Valid Apple batch, mid-range conditions
    sample = {
        "product"      : "Apple",
        "batch_id"     : "APPLE_SMOKE_001",
        "storage_hour" : 72,
        "temp_c"       : 2.0,
        "humidity_pct" : 92.0,
        "temp_history" : [2.1, 2.0, 1.9, 2.0, 2.1, 2.0],
        "hum_history"  : [92.0, 91.5, 92.0],
        "door_events"  : [0, 0, 1, 0, 0, 0],
    }

    result = predict_freshness(sample)
    print(f"Product         : {result['product']}")
    print(f"Freshness       : {result['freshness_index']}% ({result['freshness_status']})")
    print(f"Remaining life  : {result['remaining_shelf_life_days']} days")
    print(f"Spoilage risk   : {result['spoilage_risk']} ({result['spoilage_status']})")
    print(f"Chilling flag   : {result['chilling_flag']}")
    print(f"Prediction valid: {result['prediction_valid']}")
    print(f"Model type      : {result['model_type']}")
    print(f"Status          : {result['status']}")
    print(f"\nExplanation (truncated):")
    print(result["explanation"][:300] + "...")
    print("\nSmoke test PASSED.")
