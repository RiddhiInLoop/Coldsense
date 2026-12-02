"""
ColdSense Step 5 -- Model Loader
==================================
Loads and caches the Step 4 cold-storage ML models and the Step 2 Banana
ripeness model.

IMPORTANT DISTINCTION:
  Cold-storage models (freshness, shelf-life, spoilage):
    - Trained on EVIDENCE-CONSTRAINED SYNTHETIC data
    - HistGradientBoosting, 13 features
    - PROTOTYPE -- NOT experimentally validated
    - Stored in: d:/Ai_project/models/{task}/

  Banana ripeness model:
    - Trained on REAL University of Bath sensor data
    - RandomForest, 26 sensor features
    - GroupKFold accuracy ~98%
    - Stored in: d:/Ai_project/final_banana_model.joblib

These two model types have DIFFERENT validation status and must NEVER be
presented as equivalent.
"""

import os
import json
import joblib

# ---------------------------------------------------------------------------
# Resolve base path from this file's location
# ---------------------------------------------------------------------------
_HERE    = os.path.dirname(os.path.abspath(__file__))
_BASE    = os.path.dirname(_HERE)   # d:\Ai_project
_MODELS  = os.path.join(_BASE, "models")

# Model task names (match directory names)
TASK_SHELF  = "shelf_life_regression"
TASK_FRESH  = "freshness_regression"
TASK_SPOIL  = "spoilage_classification"

# ---------------------------------------------------------------------------
# Module-level cache (lazy load on first call)
# ---------------------------------------------------------------------------
_cache = {}


def _load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _require_file(path: str, description: str):
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"{description} not found at: {path}\n"
            "Run step4_simulate.py and step4_patch_models.py first."
        )


def _load_cold_storage_task(task_name: str) -> dict:
    """Load model + artefacts for one cold-storage task."""
    task_dir = os.path.join(_MODELS, task_name)
    model_path  = os.path.join(task_dir, "model.joblib")
    meta_path   = os.path.join(task_dir, "metadata.json")
    feat_path   = os.path.join(task_dir, "feature_list.json")
    range_path  = os.path.join(task_dir, "training_ranges.json")

    _require_file(model_path,  f"Model ({task_name})")
    _require_file(meta_path,   f"Metadata ({task_name})")
    _require_file(feat_path,   f"Feature list ({task_name})")
    _require_file(range_path,  f"Training ranges ({task_name})")

    return {
        "model"           : joblib.load(model_path),
        "metadata"        : _load_json(meta_path),
        "feature_list"    : _load_json(feat_path)["features"],
        "training_ranges" : _load_json(range_path),
        "task"            : task_name,
        "model_type"      : "SYNTHETIC_PROTOTYPE",
        "scientific_warning": (
            "Trained on 15% sample of evidence-constrained SYNTHETIC cold-storage data. "
            "NOT experimentally validated. "
            "Results are proof-of-concept estimates only."
        ),
    }


def get_cold_storage_models() -> dict:
    """
    Returns dict with keys: shelf_life, freshness, spoilage.
    Lazy-loads on first call; cached thereafter.
    """
    global _cache
    if "cold_storage" not in _cache:
        _cache["cold_storage"] = {
            "shelf_life" : _load_cold_storage_task(TASK_SHELF),
            "freshness"  : _load_cold_storage_task(TASK_FRESH),
            "spoilage"   : _load_cold_storage_task(TASK_SPOIL),
        }
    return _cache["cold_storage"]


def get_training_ranges() -> dict:
    """Returns training ranges from the shelf-life model (same for all tasks)."""
    models = get_cold_storage_models()
    return models["shelf_life"]["training_ranges"]


def get_banana_ripeness_model() -> dict:
    """
    Loads the real Banana ripeness model (University of Bath, Steps 1-2).

    Returns dict with model, features, training_ranges, metadata.
    """
    global _cache
    if "banana" not in _cache:
        _BANANA_DIR = os.path.join(_BASE, "banana_model")
        model_path  = os.path.join(_BANANA_DIR, "final_banana_model.joblib")
        meta_path   = os.path.join(_BANANA_DIR, "final_banana_metadata.json")
        feat_path   = os.path.join(_BANANA_DIR, "final_banana_features.json")
        range_path  = os.path.join(_BANANA_DIR, "training_ranges.json")

        _require_file(model_path, "Banana ripeness model")
        _require_file(meta_path,  "Banana model metadata")
        _require_file(feat_path,  "Banana feature list")
        _require_file(range_path, "Banana training ranges")

        _cache["banana"] = {
            "model"          : joblib.load(model_path),
            "metadata"       : _load_json(meta_path),
            "features"       : _load_json(feat_path)["features"],
            "training_ranges": _load_json(range_path),
            "task"           : "banana_ripeness_stage",
            "model_type"     : "REAL_DATA_VALIDATED",
            "scientific_note": (
                "Trained on real University of Bath Banana Ripeness Sensor Dataset. "
                "GroupKFold accuracy ~98.03%. "
                "Predicts RIPENESS STAGE (1-5) only -- "
                "NOT freshness percentage, shelf life, or spoilage probability."
            ),
        }
    return _cache["banana"]


def get_fruit_params() -> dict:
    """
    Returns fruit parameters from fruit_params.csv as a dict keyed by product name.
    """
    global _cache
    if "fruit_params" not in _cache:
        import pandas as pd
        path = os.path.join(_BASE, "fruit_params.csv")
        _require_file(path, "fruit_params.csv")
        df = pd.read_csv(path)
        params = {}
        for _, row in df.iterrows():
            q10_raw = row["q10"]
            import math as _math
            q10 = (float(q10_raw)
                   if not (isinstance(q10_raw, float) and _math.isnan(q10_raw))
                   and str(q10_raw) not in ("", "nan", "MISSING")
                   else 2.5)
            q10_prov = (str(row["q10_source"])
                        if not (isinstance(q10_raw, float) and _math.isnan(q10_raw))
                        and str(q10_raw) not in ("", "nan", "MISSING")
                        else "ASSUMED")
            chill = (float(row["chilling_threshold_c"])
                     if not (isinstance(row.get("chilling_threshold_c"), float)
                             and _math.isnan(row.get("chilling_threshold_c", float("nan"))))
                     else None)
            params[row["product"]] = {
                "t_opt_min"   : float(row["t_opt_min_c"]),
                "t_opt_max"   : float(row["t_opt_max_c"]),
                "t_ref"       : (float(row["t_opt_min_c"]) + float(row["t_opt_max_c"])) / 2,
                "rh_min"      : float(row["rh_opt_min_pct"]),
                "rh_max"      : float(row["rh_opt_max_pct"]),
                "l_ref"       : (float(row["storage_life_min_days"]) +
                                 float(row["storage_life_max_days"])) / 2,
                "sl_min_days" : float(row["storage_life_min_days"]),
                "sl_max_days" : float(row["storage_life_max_days"]),
                "q10"         : q10,
                "q10_prov"    : q10_prov,
                "chill_thresh": chill,
                "source"      : str(row["source_document"]),
            }
        _cache["fruit_params"] = params
    return _cache["fruit_params"]


def clear_cache():
    """Clear the model cache (useful for testing)."""
    global _cache
    _cache = {}
