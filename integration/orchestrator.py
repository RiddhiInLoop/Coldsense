"""
integration/orchestrator.py
============================
Orchestrates calls to the three AI pipelines via the router.

Imports model entry points directly — does NOT copy or replicate their logic.
Never modifies src/, models/, banana_model/, cold_storage_model/,
friend_banana_images/, or friend_expiry_synthetic/.

Model entry points (all verified in Step 1):
  A. run_banana_pipeline(image_path, ...) -> dict
       friend_banana_images/AI Banana dataset model/banana_pipeline.py
       Basis: REAL_DATA_VALIDATED_NARROW_SCOPE (Cavendish, ambient, 0-7 days)

  B. ExpiryInferencePipeline.predict(input_data) -> dict
       friend_expiry_synthetic/AI mini project/src/pipeline/inference.py
       Basis: SYNTHETIC (Q10, 5 commodities)

  C. predict_freshness(input_data) -> dict
       src/freshness_predictor.py   (Track A, 11 fruits, SIMULATED)

  D. predict_banana(sensors) -> dict
       src/predict_banana.py        (Track B, real Bath data, ripeness stage 1-5)
"""

from __future__ import annotations

import sys
import os
import datetime

# ---------------------------------------------------------------------------
# CRITICAL: insert project root FIRST before any other imports that touch src.*
# ---------------------------------------------------------------------------
_EARLY_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _EARLY_BASE not in sys.path:
    sys.path.insert(0, _EARLY_BASE)
from typing import Optional, Any

# ---------------------------------------------------------------------------
# Path setup — add the three external package roots to sys.path
# ---------------------------------------------------------------------------
_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_FRIEND_BANANA_ROOT = os.path.join(
    _BASE, "friend_banana_images", "AI Banana dataset model"
)
_FRIEND_EXPIRY_ROOT = os.path.join(
    _BASE, "friend_expiry_synthetic", "AI mini project"
)
_SRC_ROOT = os.path.join(_BASE, "src")

# _BASE must be FIRST so that `src` resolves to d:\Ai_project\src,
# not to friend_expiry_synthetic/.../src which also has a src/ folder.
for _p in [_BASE, _FRIEND_BANANA_ROOT, _FRIEND_EXPIRY_ROOT]:
    if _p not in sys.path:
        sys.path.insert(0, _p)
# Re-insert _BASE at position 0 to guarantee it wins over friend paths
if sys.path[0] != _BASE:
    sys.path.insert(0, _BASE)

# ---------------------------------------------------------------------------
# Lazy imports — wrapped in functions to avoid import errors at module load
# when a dependency is missing (e.g. torch not installed)
# ---------------------------------------------------------------------------
def _get_run_banana_pipeline():
    from banana_pipeline import run_banana_pipeline  # noqa: PLC0415
    return run_banana_pipeline


def _get_expiry_pipeline():
    from src.pipeline.inference import ExpiryInferencePipeline  # noqa: PLC0415
    pipeline = ExpiryInferencePipeline(
        models_dir=os.path.join(_FRIEND_EXPIRY_ROOT, "models")
    )
    return pipeline


def _get_predict_freshness():
    from src.freshness_predictor import predict_freshness  # noqa: PLC0415
    return predict_freshness


def _get_predict_banana():
    from src.predict_banana import predict_banana  # noqa: PLC0415
    return predict_banana


# ---------------------------------------------------------------------------
# In-memory batch store (Step 4 requirement — replace with DB later)
# ---------------------------------------------------------------------------
_BATCH_STORE: dict = {}


# ---------------------------------------------------------------------------
# register_batch
# ---------------------------------------------------------------------------
def register_batch(
    product: str,
    batch_id: str,
    photo_path: Optional[str] = None,
    harvest_date: Optional[str] = None,  # ISO 8601 string YYYY-MM-DD
    category: Optional[str] = None,       # used by friend_synthetic_expiry
) -> dict:
    """
    Determine expiry / shelf-life estimate for a freshly registered batch.

    Routing (via router.route_intake):
      banana + photo      -> friend_image_expiry   (run_banana_pipeline)
      5-commodity + date  -> friend_synthetic_expiry (ExpiryInferencePipeline)
      else                -> reference_lookup (fruit_params.csv L_ref)

    Returns:
        {
          "batch_id":              str,
          "product":               str,
          "predicted_expiry_date": str | None,
          "source":                str,
          "basis":                 str,
          "scope_note":            str,
          "raw_model_output":      dict | None,
          "status":                "ok" | "error",
          "detail":                str | None,
        }
    """
    from integration.router import route_intake  # local import to allow patching in tests

    has_photo        = bool(photo_path)
    has_harvest_date = bool(harvest_date)

    routing = route_intake(product, has_photo, has_harvest_date)
    route   = routing["route"]

    result = {
        "batch_id":              batch_id,
        "product":               routing["product"],
        "source":                route,
        "basis":                 routing["basis"],
        "scope_note":            routing["note"],
        "predicted_expiry_date": None,
        "raw_model_output":      None,
        "status":                "ok",
        "detail":                None,
    }

    # ---- Route A: friend image expiry (banana + photo) ----------------------
    if route == "friend_image_expiry":
        try:
            fn = _get_run_banana_pipeline()
            raw = fn(photo_path)
            result["raw_model_output"] = raw
            # Extract days from expiry_shelf_life_assessment
            expiry_sub = raw.get("expiry_shelf_life_assessment", {})
            rem_days   = expiry_sub.get("predicted_remaining_days")
            if rem_days is not None:
                result["predicted_expiry_date"] = (
                    datetime.date.today()
                    + datetime.timedelta(days=float(rem_days))
                ).isoformat()
        except Exception as exc:
            result["status"] = "error"
            result["detail"] = str(exc)

    # ---- Route B: friend synthetic expiry -----------------------------------
    elif route == "friend_synthetic_expiry":
        try:
            pipeline = _get_expiry_pipeline()
            input_payload = {
                "product_category": category or product.lower(),
                "harvest_date":     harvest_date,
            }
            if photo_path:
                input_payload["photo"] = photo_path
            raw = pipeline.predict(input_payload)
            result["raw_model_output"] = raw
            # expiry_window.start is the conservative end
            ew = raw.get("expiry_window", {})
            result["predicted_expiry_date"] = ew.get("end") or ew.get("start")
            if raw.get("error") == "INVALID_INPUT":
                result["status"] = "error"
                result["detail"] = raw.get("message", "INVALID_INPUT")
        except Exception as exc:
            result["status"] = "error"
            result["detail"] = str(exc)

    # ---- Route C: reference lookup (not a prediction) -----------------------
    elif route == "reference_lookup":
        result["predicted_expiry_date"] = routing.get("estimated_expiry_date")
        result["raw_model_output"] = {
            "l_ref_days": routing.get("l_ref_days"),
            "note":       routing["note"],
        }
        # No model was called — nothing can fail here

    # Store in memory
    _BATCH_STORE[batch_id] = {**result, "registered_at": datetime.datetime.now().isoformat()}

    return result


# ---------------------------------------------------------------------------
# monitor_batch
# ---------------------------------------------------------------------------
def monitor_batch(
    product: str,
    batch_id: str,
    temp_c: float,
    storage_hour: int,
    humidity_pct: Optional[float] = None,
    sensor_reading: Optional[dict] = None,  # VOC/spectral for Track B
) -> dict:
    """
    Run monitoring predictions for an in-storage batch.

    Routing (via router.route_monitoring):
      no sensor history    -> empty predictions list
      sensor history       -> Track A (predict_freshness)
      Banana + VOC/spectral -> also Track B (predict_banana)

    Returns:
        {
          "batch_id":           str,
          "product":            str,
          "models_called":      list[str],
          "predictions":        list[dict],  # each tagged source/basis/scope_note
          "recommended_action": str,
          "models_disagree":    bool,
          "status":             "ok" | "partial",
        }
    """
    from integration.router import route_monitoring  # local import

    has_sensor_history    = True   # temp_c + storage_hour always provided
    has_voc_spectral      = bool(sensor_reading)

    routes = route_monitoring(product, has_sensor_history, has_voc_spectral)

    predictions = []
    errors      = []

    # ---- Track A: predict_freshness ----------------------------------------
    if "track_a" in routes:
        try:
            fn = _get_predict_freshness()
            input_data: dict = {
                "product":       product,
                "batch_id":      batch_id,
                "storage_hour":  storage_hour,
                "temp_c":        temp_c,
            }
            if humidity_pct is not None:
                input_data["humidity_pct"] = humidity_pct
            raw = fn(input_data)
            predictions.append({
                "source":      "track_a_freshness",
                "basis":       "SYNTHETIC",
                "scope_note":  (
                    "ColdSense Track A — evidence-constrained synthetic cold-storage model. "
                    "11 fruits, HistGradientBoosting. NOT real-world validated."
                ),
                # Native output fields — untouched
                **{k: v for k, v in raw.items() if k != "dashboard_data"},
            })
        except Exception as exc:
            errors.append({"source": "track_a_freshness", "error": str(exc)})

    # ---- Track B: predict_banana (Banana + VOC/spectral) --------------------
    if "track_b" in routes and sensor_reading:
        try:
            fn = _get_predict_banana()
            raw = fn(sensor_reading)
            predictions.append({
                "source":     "track_b_banana_ripeness",
                "basis":      "REAL_DATA_VALIDATED",
                "scope_note": (
                    "ColdSense Track B — real University of Bath banana sensor dataset. "
                    "RandomForest, GroupKFold accuracy ~98.03%. "
                    "Predicts RIPENESS STAGE (1-5) only — "
                    "NOT freshness %, shelf life, or spoilage probability."
                ),
                **{k: v for k, v in raw.items()},
            })
        except Exception as exc:
            errors.append({"source": "track_b_banana_ripeness", "error": str(exc)})

    # ---- Recommended action (simple rule, not a model) ---------------------
    recommended_action = _recommend_action(predictions)
    models_disagree    = _check_disagree(predictions)

    result = {
        "batch_id":           batch_id,
        "product":            product,
        "models_called":      routes,
        "predictions":        predictions,
        "errors":             errors,
        "recommended_action": recommended_action,
        "models_disagree":    models_disagree,
        "status":             "ok" if not errors else "partial",
    }

    # Update in-memory store
    if batch_id in _BATCH_STORE:
        _BATCH_STORE[batch_id]["last_monitor"] = result
    else:
        _BATCH_STORE[batch_id] = {
            "product":    product,
            "last_monitor": result,
            "registered_at": datetime.datetime.now().isoformat(),
        }

    return result


# ---------------------------------------------------------------------------
# Recommended action helper (rule-based, not a model)
# ---------------------------------------------------------------------------
def _recommend_action(predictions: list) -> str:
    """
    Simple rule applied to Track A output (if present).
    Track B (ripeness stage) is observational — not combined with risk.

    Rules:
      spoilage_risk > 0.8  OR  spoiled=True  OR  remaining_shelf_life_days < 1
          -> "URGENT: Inspect/dispatch immediately"
      models_disagree on remaining_shelf_life_days by >2 days or >30%
          -> handled by caller (models_disagree flag)
      else -> "Normal - monitor"
    """
    for pred in predictions:
        if pred.get("source") != "track_a_freshness":
            continue
        risk     = pred.get("spoilage_risk", 0.0) or 0.0
        spoiled  = pred.get("spoiled", False)
        rem_days = pred.get("remaining_shelf_life_days", 999.0) or 999.0

        if risk > 0.8 or spoiled or rem_days < 1:
            return "URGENT: Inspect/dispatch immediately"

    return "Normal - monitor"


def _check_disagree(predictions: list) -> bool:
    """
    If two predictions give remaining_shelf_life_days, check whether they
    differ by >2 days or >30%.  Returns True if they disagree.
    """
    days_values = [
        p["remaining_shelf_life_days"]
        for p in predictions
        if p.get("remaining_shelf_life_days") is not None
        and p.get("source") == "track_a_freshness"
    ]
    if len(days_values) < 2:
        return False
    d1, d2 = days_values[0], days_values[1]
    if abs(d1 - d2) > 2.0:
        return True
    if max(d1, d2) > 0 and abs(d1 - d2) / max(d1, d2) > 0.30:
        return True
    return False


# ---------------------------------------------------------------------------
# Retrieve stored batch profile
# ---------------------------------------------------------------------------
def get_batch_profile(batch_id: str) -> Optional[dict]:
    return _BATCH_STORE.get(batch_id)
