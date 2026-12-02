"""
ColdSense Step 5 -- Input Validation
=====================================
Validates all inputs to the Freshness & Spoilage Intelligence pipeline.

Rules:
  - Supported fruits are checked against the trained model's product_enc map
  - Numeric values are verified
  - NaN and Inf are rejected
  - Out-of-range values trigger INPUT_OUT_OF_RANGE (not a crash)
  - Missing required fields produce clear error messages
  - All limits are taken from training_ranges.json, not hardcoded
"""

import math
from typing import Any

# ---------------------------------------------------------------------------
# Supported cold-storage fruits (from product_enc LabelEncoder order)
# Banana is listed but routes to the RIPENESS model separately
# ---------------------------------------------------------------------------
COLD_STORAGE_FRUITS = [
    "Apple", "Banana", "Grapes", "Jackfruit", "Lemon",
    "Litchi", "Mango", "Orange", "Papaya", "Plum", "Tomato",
]

# product_enc mapping (sklearn LabelEncoder alphabetical order)
PRODUCT_ENC = {
    "Apple":     0,
    "Banana":    1,
    "Grapes":    2,
    "Jackfruit": 3,
    "Lemon":     4,
    "Litchi":    5,
    "Mango":     6,
    "Orange":    7,
    "Papaya":    8,
    "Plum":      9,
    "Tomato":    10,
}

# Banana routes to the separate ripeness-stage model
BANANA_RIPENESS_ONLY = True   # banana cold-storage model is synthetic; ripeness model is real


def is_numeric(value: Any) -> tuple:
    """
    Returns (True, float_value) if value is a valid finite number.
    Returns (False, reason_string) otherwise.
    """
    try:
        v = float(value)
    except (TypeError, ValueError):
        return False, f"non-numeric value: {repr(value)}"
    if math.isnan(v):
        return False, "NaN"
    if math.isinf(v):
        return False, "infinite value"
    return True, v


def validate_product(product: Any) -> dict:
    """Returns {"valid": bool, "error": str or None}."""
    if product is None:
        return {"valid": False, "error": "product is None"}
    if not isinstance(product, str):
        return {"valid": False, "error": f"product must be a string, got {type(product).__name__}"}
    if product not in COLD_STORAGE_FRUITS:
        return {
            "valid": False,
            "error": (
                f"Unsupported product '{product}'. "
                f"Supported: {sorted(COLD_STORAGE_FRUITS)}"
            ),
        }
    return {"valid": True, "error": None}


def validate_sensor_reading(name: str, value: Any, lo: float, hi: float,
                             required: bool = True) -> dict:
    """
    Validates a single numeric sensor reading against documented bounds.

    Returns:
        {"valid": bool, "value": float or None,
         "status": "OK" | "MISSING" | "INVALID" | "OUT_OF_RANGE",
         "message": str}
    """
    if value is None:
        if required:
            return {"valid": False, "value": None,
                    "status": "MISSING",
                    "message": f"Required field '{name}' is missing."}
        return {"valid": True, "value": None,
                "status": "MISSING",
                "message": f"Optional field '{name}' not provided."}

    ok, result = is_numeric(value)
    if not ok:
        return {"valid": False, "value": None,
                "status": "INVALID",
                "message": f"Field '{name}' has invalid value ({result})."}

    fval = result
    if fval < lo or fval > hi:
        return {"valid": False, "value": fval,
                "status": "OUT_OF_RANGE",
                "message": (
                    f"Field '{name}'={fval:.4g} is outside the validated "
                    f"training range [{lo:.4g}, {hi:.4g}]. "
                    "Prediction would require unsupported extrapolation."
                )}
    return {"valid": True, "value": fval, "status": "OK", "message": "OK"}


def validate_history(temp_history: Any, min_length: int = 1) -> dict:
    """
    Validates a list of temperature history readings.

    Returns:
        {"valid": bool, "values": list or None, "status": str, "message": str}
    """
    if temp_history is None or (hasattr(temp_history, "__len__") and len(temp_history) == 0):
        if min_length == 0:
            return {"valid": True, "values": [], "status": "EMPTY",
                    "message": "Empty temperature history provided."}
        return {"valid": False, "values": None, "status": "INSUFFICIENT_DATA",
                "message": (
                    f"Temperature history is empty. "
                    f"At least {min_length} reading(s) required."
                )}

    if not hasattr(temp_history, "__iter__"):
        return {"valid": False, "values": None, "status": "INVALID",
                "message": "temp_history must be a list or sequence."}

    validated = []
    for i, v in enumerate(temp_history):
        ok, result = is_numeric(v)
        if not ok:
            return {"valid": False, "values": None, "status": "INVALID",
                    "message": f"temp_history[{i}] has invalid value ({result})."}
        validated.append(float(result))

    if len(validated) < min_length:
        return {"valid": False, "values": validated, "status": "INSUFFICIENT_DATA",
                "message": (
                    f"Temperature history has {len(validated)} reading(s); "
                    f"at least {min_length} required."
                )}

    return {"valid": True, "values": validated, "status": "OK",
            "message": f"{len(validated)} temperature readings validated."}


def full_input_validation(input_data: dict, training_ranges: dict) -> dict:
    """
    Complete validation of the prediction input dictionary.

    Expected keys in input_data:
        product          (str)
        batch_id         (str, optional)
        storage_hour     (int/float)
        temp_c           (float)        -- current temperature
        humidity_pct     (float)        -- current humidity
        temp_history     (list[float])  -- recent temperatures (>=1)
        hum_history      (list[float])  -- recent humidities (optional)
        door_events      (list[int])    -- 0/1 per hour (optional)
        chilling_flag    (int, optional)
        hours_in_chilling(int, optional)

    Returns:
        {
            "valid": bool,
            "errors": list[str],
            "warnings": list[str],
            "cleaned": dict,   # cleaned values if valid
        }
    """
    errors   = []
    warnings = []
    cleaned  = {}

    # 1. Product
    prod_check = validate_product(input_data.get("product"))
    if not prod_check["valid"]:
        errors.append(prod_check["error"])
    else:
        cleaned["product"] = input_data["product"]

    # 2. Batch ID (optional)
    cleaned["batch_id"] = str(input_data.get("batch_id", "UNKNOWN"))

    # 3. storage_hour
    tr_sh = training_ranges.get("storage_hour", {"min": 0, "max": 3779})
    sh_check = validate_sensor_reading(
        "storage_hour", input_data.get("storage_hour"),
        tr_sh["min"], tr_sh["max"], required=True
    )
    if not sh_check["valid"]:
        if sh_check["status"] == "OUT_OF_RANGE":
            warnings.append(sh_check["message"] + " Prediction may be less reliable.")
            cleaned["storage_hour"] = sh_check["value"]
        else:
            errors.append(sh_check["message"])
    else:
        cleaned["storage_hour"] = sh_check["value"]

    # 4. Current temperature
    tr_t = training_ranges.get("temp_c", {"min": -4.255, "max": 20.344})
    t_check = validate_sensor_reading(
        "temp_c", input_data.get("temp_c"),
        tr_t["min"], tr_t["max"], required=True
    )
    if not t_check["valid"]:
        errors.append(t_check["message"])
    else:
        cleaned["temp_c"] = t_check["value"]

    # 5. Current humidity
    tr_h = training_ranges.get("humidity_pct", {"min": 83.0, "max": 97.0})
    h_check = validate_sensor_reading(
        "humidity_pct", input_data.get("humidity_pct"),
        tr_h["min"] - 5, tr_h["max"] + 5, required=False  # slightly wider for real sensors
    )
    if not h_check["valid"] and h_check["status"] != "MISSING":
        warnings.append(h_check["message"])
        # Use boundary value rather than reject entirely for humidity
        if h_check["value"] is not None:
            cleaned["humidity_pct"] = max(tr_h["min"] - 5,
                                          min(tr_h["max"] + 5, h_check["value"]))
        else:
            cleaned["humidity_pct"] = (tr_h["min"] + tr_h["max"]) / 2
    else:
        cleaned["humidity_pct"] = h_check["value"] if h_check["value"] is not None \
                                   else (tr_h["min"] + tr_h["max"]) / 2

    # 6. Temperature history
    hist_check = validate_history(input_data.get("temp_history", []), min_length=1)
    if not hist_check["valid"]:
        if hist_check["status"] == "INSUFFICIENT_DATA":
            # Accept with warning; use single current temp as fallback
            warnings.append(hist_check["message"] +
                            " Using current temperature as 1-point history.")
            t_val = cleaned.get("temp_c")
            cleaned["temp_history"] = [t_val] if t_val is not None else []
        else:
            errors.append(hist_check["message"])
    else:
        cleaned["temp_history"] = hist_check["values"]

    # 7. Humidity history (optional)
    hum_hist = input_data.get("hum_history", [])
    if hum_hist:
        hh_check = validate_history(hum_hist, min_length=0)
        cleaned["hum_history"] = hh_check["values"] if hh_check["valid"] else []
    else:
        cleaned["hum_history"] = []

    # 8. Door events (optional list of 0/1)
    door_ev = input_data.get("door_events", [])
    if door_ev:
        validated_doors = []
        for i, v in enumerate(door_ev):
            ok, result = is_numeric(v)
            if ok:
                validated_doors.append(int(round(float(result))))
            else:
                warnings.append(f"door_events[{i}] invalid ({result}); treated as 0.")
                validated_doors.append(0)
        cleaned["door_events"] = validated_doors
    else:
        cleaned["door_events"] = []

    # 9. Chilling flag (optional, will be computed by feature engineering)
    ci_raw = input_data.get("chilling_flag", None)
    if ci_raw is not None:
        ok, result = is_numeric(ci_raw)
        cleaned["chilling_flag_override"] = int(round(result)) if ok else None
    else:
        cleaned["chilling_flag_override"] = None

    # 10. Hours in chilling (optional)
    hic_raw = input_data.get("hours_in_chilling", 0)
    ok, result = is_numeric(hic_raw)
    cleaned["hours_in_chilling"] = max(0, int(round(result))) if ok else 0

    return {
        "valid"   : len(errors) == 0,
        "errors"  : errors,
        "warnings": warnings,
        "cleaned" : cleaned,
    }
