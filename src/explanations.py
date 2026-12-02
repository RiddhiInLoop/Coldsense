"""
ColdSense Step 5 -- Explanation Generator
==========================================
Generates human-readable explanations for cold-storage predictions.

All explanations are based on actual observed input conditions and feature
values. They do NOT claim causal relationships beyond what is supported by
the model features.

IMPORTANT: Explanations use the phrase "Model feature importance" rather
than "cause of spoilage" -- correlation within simulation, not causality.
"""

from src.feature_engineering import FRUIT_T_REF, FRUIT_CHILL_THRESH
from src.model_loader import get_fruit_params

# Risk thresholds (explicitly documented, not arbitrary)
# These map spoilage_risk (0-1) to human-readable categories
# Based on the simulated spoilage_risk = min(1, consumed^0.6)
# Risk=0.5 corresponds to consumed~0.59 (approaching spoilage)
# Risk=0.8 corresponds to consumed~0.84 (near spoilage)
RISK_THRESHOLDS = {
    "LOW"    : (0.0,  0.3),
    "MEDIUM" : (0.3,  0.6),
    "HIGH"   : (0.6,  0.9),
    "SPOILED": (0.9,  1.01),
}

FRESHNESS_THRESHOLDS = {
    "EXCELLENT": (80, 100),
    "GOOD"     : (60,  80),
    "FAIR"     : (40,  60),
    "POOR"     : (20,  40),
    "CRITICAL" : (0,   20),
}


def classify_risk(risk_score: float) -> str:
    """Map continuous risk (0-1) to category string."""
    for category, (lo, hi) in RISK_THRESHOLDS.items():
        if lo <= risk_score < hi:
            return category
    return "SPOILED"


def classify_freshness(freshness: float) -> str:
    """Map freshness index (0-100) to category string."""
    for category, (lo, hi) in FRESHNESS_THRESHOLDS.items():
        if lo <= freshness <= hi:
            return category
    return "CRITICAL" if freshness < 20 else "EXCELLENT"


def build_explanation(
    product: str,
    freshness_index: float,
    remaining_shelf_life: float,
    spoilage_risk: float,
    spoiled: bool,
    chilling_flag: int,
    temp_exposure: dict,
    storage_hour: float,
    prediction_valid: bool,
    warnings: list,
    feature_dict: dict,
) -> str:
    """
    Build a human-readable explanation of the current prediction.

    Based ONLY on observed input conditions and model feature values.
    Does NOT claim causality.
    """
    lines = []
    fruit_params = get_fruit_params()
    fp = fruit_params.get(product, {})
    t_opt_min = fp.get("t_opt_min", FRUIT_T_REF.get(product, 10) - 1)
    t_opt_max = fp.get("t_opt_max", FRUIT_T_REF.get(product, 10) + 1)
    t_ref     = fp.get("t_ref", FRUIT_T_REF.get(product, 10))
    l_ref     = fp.get("l_ref", 30)
    chill_thresh = fp.get("chill_thresh", FRUIT_CHILL_THRESH.get(product))

    mean_temp   = temp_exposure.get("mean_temp_c", feature_dict.get("temp_c", t_ref))
    max_temp    = temp_exposure.get("max_temp_c", mean_temp)
    min_temp    = temp_exposure.get("min_temp_c", mean_temp)
    mean_dev    = temp_exposure.get("mean_deviation_from_tref", 0)
    n_chilling  = temp_exposure.get("hours_in_chilling", 0)
    n_door      = temp_exposure.get("n_door_events", 0)
    n_readings  = temp_exposure.get("n_history_readings", 1)

    # --- Storage age context ---
    storage_day = storage_hour / 24.0
    pct_life_consumed = min(100, 100 * storage_day / max(l_ref, 0.01))
    lines.append(
        f"Storage age: {storage_day:.1f} days "
        f"({pct_life_consumed:.0f}% of reference shelf life "
        f"[L_ref = {l_ref:.0f} days at T_ref = {t_ref:.1f}°C])."
    )

    # --- Temperature context ---
    if mean_dev > 1.5:
        lines.append(
            f"Mean temperature ({mean_temp:.1f}°C) is {mean_dev:.1f}°C above the "
            f"reference temperature ({t_ref:.1f}°C). "
            f"Higher temperatures are associated with faster estimated degradation "
            f"in the simulation model."
        )
    elif mean_dev < -1.5:
        lines.append(
            f"Mean temperature ({mean_temp:.1f}°C) is {abs(mean_dev):.1f}°C below the "
            f"reference temperature ({t_ref:.1f}°C). "
            f"Lower temperatures are associated with slower estimated degradation "
            f"in the simulation model."
        )
    else:
        lines.append(
            f"Mean temperature ({mean_temp:.1f}°C) is close to the "
            f"reference temperature ({t_ref:.1f}°C). "
            f"Storage conditions are within the expected range."
        )

    # Temperature range note
    if max_temp > t_opt_max + 1.0:
        lines.append(
            f"Temperature peaked at {max_temp:.1f}°C, which is above the "
            f"documented optimum storage range ({t_opt_min:.0f}–{t_opt_max:.0f}°C)."
        )
    if min_temp < t_opt_min - 0.5 and chill_thresh is None:
        lines.append(
            f"Temperature dropped to {min_temp:.1f}°C, below the lower end "
            f"of the documented optimum range ({t_opt_min:.0f}°C)."
        )

    # --- Chilling context ---
    if chilling_flag == 1 or n_chilling > 0:
        if chill_thresh is not None:
            lines.append(
                f"CHILLING RISK: Temperature was below the documented chilling "
                f"threshold ({chill_thresh:.0f}°C) for {n_chilling} recorded "
                f"reading(s). Chilling injury is a documented risk for {product} "
                f"at temperatures below this threshold. "
                f"No numerical chilling-damage estimate is applied -- "
                f"this is a flag-based warning only."
            )
        else:
            lines.append(
                f"Low temperatures detected (min {min_temp:.1f}°C). "
                f"No specific chilling threshold is documented for {product}."
            )

    # --- Freshness / spoilage context ---
    fresh_cat = classify_freshness(freshness_index)
    risk_cat  = classify_risk(spoilage_risk)

    if spoiled:
        lines.append(
            f"The batch is estimated as SPOILED "
            f"(AI Freshness Index = {freshness_index:.1f}%). "
            f"Estimated remaining shelf life = 0 days."
        )
    else:
        lines.append(
            f"AI Freshness Index: {freshness_index:.1f}% ({fresh_cat}). "
            f"Estimated remaining shelf life: {remaining_shelf_life:.1f} days. "
            f"Simulated spoilage risk: {spoilage_risk:.2f} ({risk_cat})."
        )

    # --- Door events ---
    if n_door > 0:
        lines.append(
            f"{n_door} door-opening event(s) detected in the recorded history. "
            f"Door events create temporary temperature disturbances in the simulation."
        )

    # --- Validation status ---
    if not prediction_valid:
        lines.append(
            "WARNING: One or more inputs were outside the validated model range. "
            "Predictions may be less reliable. See warnings for details."
        )

    # --- Scientific disclosure ---
    lines.append(
        "[Note: This prediction is generated by an evidence-constrained "
        "prototype model trained on synthetic cold-storage data. "
        "It has NOT been experimentally validated against real fruit quality. "
        "Treat as a decision-support estimate only.]"
    )

    return " ".join(lines)


def build_banana_explanation(
    ripeness_stage: int,
    probabilities: dict,
    storage_hour: float,
    temp_readings: list,
    warnings: list,
) -> str:
    """
    Explanation for the Banana Ripeness model output.
    Clearly distinguishes this REAL-DATA model from synthetic models.
    """
    stage_labels = {
        1: "Very green (unripe)",
        2: "Green, beginning to ripen",
        3: "Yellow-green (turning)",
        4: "Yellow (ripe)",
        5: "Very ripe / overripe",
    }
    label = stage_labels.get(ripeness_stage, "Unknown")
    dominant_prob = probabilities.get(str(ripeness_stage), 0.0)
    mean_temp = sum(temp_readings) / len(temp_readings) if temp_readings else None

    lines = [
        f"Banana Ripeness Stage: {ripeness_stage} -- {label}. "
        f"Model confidence for this stage: {dominant_prob*100:.1f}%. "
    ]
    if mean_temp is not None:
        lines.append(
            f"Mean sensor temperature: {mean_temp:.1f}°C. "
        )
    lines.append(
        "This prediction uses the REAL-DATA banana ripeness model "
        "(University of Bath dataset, GroupKFold accuracy ~98%). "
        "Ripeness stage is NOT equivalent to freshness percentage, "
        "remaining shelf life, or spoilage probability."
    )
    return " ".join(lines)


def build_reliability_indicator(
    prediction_valid: bool,
    model_type: str,
    warnings: list,
    feature_dict: dict,
    training_ranges: dict,
) -> dict:
    """
    Build a reliability / confidence indicator for the prediction.

    Does NOT claim calibrated probabilistic confidence.
    Returns a structured reliability assessment.
    """
    issues = []

    if model_type == "SYNTHETIC_PROTOTYPE":
        issues.append(
            "Model trained on SYNTHETIC data; NOT experimentally validated."
        )

    if not prediction_valid:
        issues.append(
            "One or more input features were outside the validated training range."
        )

    # Check how many features are near the extremes of training range
    n_near_edge = 0
    for feat, val in feature_dict.items():
        tr = training_ranges.get(feat)
        if tr is None:
            continue
        feat_range = tr["max"] - tr["min"]
        if feat_range < 1e-6:
            continue
        pct = (val - tr["min"]) / feat_range
        if pct < 0.05 or pct > 0.95:
            n_near_edge += 1

    if n_near_edge >= 3:
        issues.append(
            f"{n_near_edge} features are near the edge of the training distribution."
        )

    if warnings:
        issues.extend(warnings[:3])   # include up to 3 input warnings

    # Overall reliability label
    if not prediction_valid or model_type == "SYNTHETIC_PROTOTYPE":
        if not prediction_valid:
            reliability = "LOW"
            reliability_note = (
                "Prediction reliability is LOW: input outside training range. "
                "Treat as indicative only."
            )
        else:
            reliability = "PROTOTYPE"
            reliability_note = (
                "Prediction reliability is PROTOTYPE: synthetic-data model. "
                "Suitable for system integration demos; not for real quality decisions."
            )
    elif n_near_edge >= 3:
        reliability = "MODERATE"
        reliability_note = (
            "Moderate reliability: several features near training distribution edges."
        )
    else:
        reliability = "PROTOTYPE"
        reliability_note = (
            "Model is a synthetic-data prototype. Predictions are estimates only."
        )

    return {
        "reliability"      : reliability,
        "reliability_note" : reliability_note,
        "issues"           : issues,
        "model_type"       : model_type,
    }
