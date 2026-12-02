"""
ColdSense Step 5 -- Feature Engineering
=========================================
Constructs the exact 13-feature vector expected by the Step 4 cold-storage models,
from validated cleaned input data.

FEATURE ORDER (must match training exactly):
  0  product_enc
  1  storage_hour
  2  storage_day
  3  temp_c
  4  humidity_pct
  5  temp_roll6_mean
  6  temp_roll6_std
  7  temp_max_sofar
  8  temp_min_sofar
  9  cum_deg_hours_above_ref
  10 chilling_flag
  11 hours_in_chilling
  12 door_event

All features use only PAST and CURRENT observations.
No future values are used (no leakage).
"""

import math
import numpy as np
from src.validation import PRODUCT_ENC


# Fruit-specific reference temperatures (T_ref) from fruit_params.csv (Step 3/4)
# T_ref = midpoint of documented optimum storage temperature range
FRUIT_T_REF = {
    "Apple":     1.5,
    "Banana":    13.5,
    "Grapes":    -0.25,
    "Jackfruit": 13.0,
    "Lemon":     10.5,
    "Litchi":    3.25,
    "Mango":     11.5,
    "Orange":    6.0,
    "Papaya":    10.0,
    "Plum":      -0.5,
    "Tomato":    8.5,
}

# Fruit-specific chilling thresholds from fruit_params.csv (Step 3)
# None means no documented threshold or NOT_APPLICABLE
FRUIT_CHILL_THRESH = {
    "Apple":     None,    # cultivar-dependent
    "Banana":    13.0,
    "Grapes":    None,    # NOT_APPLICABLE (no CI above freezing)
    "Jackfruit": None,    # not found in sources
    "Lemon":     7.0,
    "Litchi":    None,    # not found in sources
    "Mango":     10.0,
    "Orange":    None,    # cultivar-dependent
    "Papaya":    12.0,
    "Plum":      None,    # NOT_APPLICABLE
    "Tomato":    10.0,
}

FEATURE_ORDER = [
    "product_enc",
    "storage_hour",
    "storage_day",
    "temp_c",
    "humidity_pct",
    "temp_roll6_mean",
    "temp_roll6_std",
    "temp_max_sofar",
    "temp_min_sofar",
    "cum_deg_hours_above_ref",
    "chilling_flag",
    "hours_in_chilling",
    "door_event",
]


def build_features(cleaned: dict) -> dict:
    """
    Build the 13-feature vector from cleaned input data.

    Parameters
    ----------
    cleaned : dict
        Output of validation.full_input_validation()["cleaned"]

    Returns
    -------
    dict with keys:
        "feature_vector"  : list[float] -- 13 values in FEATURE_ORDER
        "feature_dict"    : dict        -- named features for transparency
        "chilling_flag"   : int         -- 0 or 1
        "temp_exposure"   : dict        -- environmental summary
        "t_ref"           : float       -- fruit-specific reference temperature
        "chill_thresh"    : float|None  -- documented chilling threshold
    """
    product      = cleaned["product"]
    storage_hour = float(cleaned.get("storage_hour", 0))
    temp_c       = float(cleaned["temp_c"])
    humidity_pct = float(cleaned.get("humidity_pct", 90.0))
    temp_history = cleaned.get("temp_history", [temp_c])
    door_events  = cleaned.get("door_events", [])
    hours_chilling_override = cleaned.get("hours_in_chilling", 0)
    chilling_flag_override  = cleaned.get("chilling_flag_override", None)

    # Product encoding
    product_enc = float(PRODUCT_ENC[product])

    # Storage day
    storage_day = storage_hour / 24.0

    # T_ref for this fruit
    t_ref = FRUIT_T_REF.get(product, 10.0)

    # Chilling threshold
    chill_thresh = FRUIT_CHILL_THRESH.get(product, None)

    # Chilling flag
    if chilling_flag_override is not None:
        chilling_flag = int(chilling_flag_override)
    elif chill_thresh is not None:
        chilling_flag = 1 if temp_c < chill_thresh else 0
    else:
        chilling_flag = 0   # no documented threshold

    # Rolling temperature features (last 6 readings including current)
    # Use temp_history (most recent values); current temp_c is the latest
    history_with_current = list(temp_history) + [temp_c]
    window6 = history_with_current[-6:]

    temp_roll6_mean = float(np.mean(window6))
    temp_roll6_std  = float(np.std(window6)) if len(window6) > 1 else 0.0

    # Max and min observed so far (entire history)
    all_temps = history_with_current
    temp_max_sofar = float(max(all_temps))
    temp_min_sofar = float(min(all_temps))

    # Cumulative degree-hours above T_ref
    # For each historical hour, accumulate max(0, T - T_ref)
    cum_deg = sum(max(0.0, t - t_ref) for t in all_temps)

    # Hours in chilling
    hours_in_chilling = hours_chilling_override
    if chill_thresh is not None:
        computed_chilling_hours = sum(1 for t in all_temps if t < chill_thresh)
        hours_in_chilling = max(hours_in_chilling, computed_chilling_hours)

    # Door event: 1 if the most recent reading was a door event, else 0
    door_event = 1 if (door_events and door_events[-1] == 1) else 0

    feature_dict = {
        "product_enc"               : product_enc,
        "storage_hour"              : storage_hour,
        "storage_day"               : storage_day,
        "temp_c"                    : temp_c,
        "humidity_pct"              : humidity_pct,
        "temp_roll6_mean"           : temp_roll6_mean,
        "temp_roll6_std"            : temp_roll6_std,
        "temp_max_sofar"            : temp_max_sofar,
        "temp_min_sofar"            : temp_min_sofar,
        "cum_deg_hours_above_ref"   : cum_deg,
        "chilling_flag"             : float(chilling_flag),
        "hours_in_chilling"         : float(hours_in_chilling),
        "door_event"                : float(door_event),
    }

    feature_vector = [feature_dict[f] for f in FEATURE_ORDER]

    # Temperature exposure summary for the output
    temp_exposure = _build_temp_exposure(
        product, temp_c, temp_history, t_ref, chill_thresh,
        storage_hour, door_events
    )

    return {
        "feature_vector"  : feature_vector,
        "feature_dict"    : feature_dict,
        "chilling_flag"   : chilling_flag,
        "temp_exposure"   : temp_exposure,
        "t_ref"           : t_ref,
        "chill_thresh"    : chill_thresh,
    }


def _build_temp_exposure(product, current_temp, temp_history,
                          t_ref, chill_thresh, storage_hour, door_events):
    """
    Build a human-readable temperature exposure summary.
    Uses only observed historical data -- no future values.
    """
    all_temps = list(temp_history) + [current_temp]

    mean_temp  = float(np.mean(all_temps))
    min_temp   = float(min(all_temps))
    max_temp   = float(max(all_temps))
    std_temp   = float(np.std(all_temps))

    # Temperature deviation from T_ref
    mean_dev   = mean_temp - t_ref

    # Count hours above T_ref (warmth excursions)
    n_above_ref = sum(1 for t in all_temps if t > t_ref)
    n_below_ref = len(all_temps) - n_above_ref

    # Chilling hours
    n_chilling = (sum(1 for t in all_temps if t < chill_thresh)
                  if chill_thresh is not None else 0)

    # Door events
    n_door_events = sum(1 for d in door_events if d == 1)

    return {
        "mean_temp_c"          : round(mean_temp, 3),
        "min_temp_c"           : round(min_temp, 3),
        "max_temp_c"           : round(max_temp, 3),
        "temp_std_c"           : round(std_temp, 3),
        "t_ref_c"              : t_ref,
        "mean_deviation_from_tref": round(mean_dev, 3),
        "hours_above_tref"     : n_above_ref,
        "hours_below_tref"     : n_below_ref,
        "hours_in_chilling"    : n_chilling,
        "chill_threshold_c"    : chill_thresh,
        "n_door_events"        : n_door_events,
        "n_history_readings"   : len(all_temps),
        "storage_hour"         : storage_hour,
    }
