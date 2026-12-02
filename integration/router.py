"""
integration/router.py
======================
Routing logic for ColdSense integration layer.

Decides WHICH model or lookup to call for a given product and available data.
Does NOT call any model — only returns routing decisions.

NEVER modifies any file in src/, models/, banana_model/,
cold_storage_model/, friend_banana_images/, or friend_expiry_synthetic/.
"""

from __future__ import annotations
import os
import csv
import datetime
from typing import Optional

# ---------------------------------------------------------------------------
# Coverage constants — matches what each friend model actually covers
# ---------------------------------------------------------------------------
FIVE_FRUIT_COVERAGE = ["banana", "apple", "avocado", "tomato", "leafy_greens"]
ALL_ELEVEN = [
    "Apple", "Banana", "Grapes", "Jackfruit", "Lemon",
    "Litchi", "Mango", "Orange", "Papaya", "Plum", "Tomato",
]

# Fruit name normalisation map (lowercase input -> canonical form)
_NORMALISE = {f.lower(): f for f in ALL_ELEVEN}
_NORMALISE.update({
    "leafy_greens": "leafy_greens",  # not in ALL_ELEVEN — friend synthetic only
    "avocado":      "avocado",       # not in ALL_ELEVEN — friend synthetic only
})

# ---------------------------------------------------------------------------
# fruit_params.csv loader — L_ref = midpoint of shelf-life range
# ---------------------------------------------------------------------------
_LREF_CACHE: Optional[dict] = None
_FRUIT_PARAMS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "fruit_params.csv"
)

def _load_lref() -> dict:
    global _LREF_CACHE
    if _LREF_CACHE is not None:
        return _LREF_CACHE
    lref = {}
    with open(_FRUIT_PARAMS_PATH, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            product = row["product"]
            sl_min = float(row["storage_life_min_days"])
            sl_max = float(row["storage_life_max_days"])
            lref[product] = (sl_min + sl_max) / 2.0
    _LREF_CACHE = lref
    return lref


def _canonical(product: str) -> str:
    """Return canonical product name (e.g. 'mango' -> 'Mango').
    Returns original if not found."""
    return _NORMALISE.get(product.lower(), product)


# ---------------------------------------------------------------------------
# route_intake
# ---------------------------------------------------------------------------
def route_intake(
    product: str,
    has_photo: bool,
    has_harvest_date: bool,
) -> dict:
    """
    Decide which intake model / lookup to use.

    Returns:
        {
          "route":   str,          # "friend_image_expiry" | "friend_synthetic_expiry"
                                   #   | "reference_lookup"
          "product": str,          # canonical product name
          "basis":   str,          # routing basis label
          "note":    str,          # one-line human explanation
        }

    Rules (in priority order):
      1. banana + has_photo           -> "friend_image_expiry"
      2. product in FIVE_FRUIT_COVERAGE (non-banana) + has_harvest_date
                                      -> "friend_synthetic_expiry"
      3. all others                   -> "reference_lookup"
         (uses fruit_params.csv L_ref — NEVER called a prediction)
    """
    canon = _canonical(product)
    norm  = product.strip().lower()

    # Rule 1 — banana image model (REAL, narrow scope)
    if norm == "banana" and has_photo:
        return {
            "route":   "friend_image_expiry",
            "product": canon,
            "basis":   "REAL_DATA_VALIDATED_NARROW_SCOPE",
            "note":    (
                "Image-based expiry regressor (Cavendish banana, ambient 0-7 days, "
                "REAL data) + 4-class ripeness classifier. "
                "Scope: Cavendish banana at room temperature only."
            ),
        }

    # Rule 2 — synthetic expiry model (5-commodity coverage)
    if norm in FIVE_FRUIT_COVERAGE and norm != "banana" and has_harvest_date:
        return {
            "route":   "friend_synthetic_expiry",
            "product": canon,
            "basis":   "SYNTHETIC",
            "note":    (
                "Synthetic cold-storage expiry regressor + sellability classifier "
                "(XGBoost, Q10-based synthetic data, 5 commodities). "
                "Requires harvest_date. Prototype — not experimentally validated."
            ),
        }

    # Rule 3 — reference lookup (not a prediction)
    lref_map = _load_lref()
    lref = lref_map.get(canon)
    if lref is not None:
        estimated_expiry = (
            datetime.date.today() + datetime.timedelta(days=lref)
        ).isoformat()
    else:
        estimated_expiry = None

    return {
        "route":                "reference_lookup",
        "product":              canon,
        "basis":                "LOOKUP_NOT_PREDICTED",
        "l_ref_days":           lref,
        "estimated_expiry_date": estimated_expiry,
        "note":                 (
            "No model covers this product/data combination. "
            "L_ref from fruit_params.csv (USDA/UC Davis documented range midpoint). "
            "This is a reference lookup — NEVER call it a prediction."
        ),
    }


# ---------------------------------------------------------------------------
# route_monitoring
# ---------------------------------------------------------------------------
def route_monitoring(
    product: str,
    has_sensor_history: bool,
    has_voc_spectral_sensors: bool,
) -> list:
    """
    Decide which monitoring model(s) to use for an ongoing batch.

    Returns:
        List of model keys (may be empty):
          []               — no sensor history yet
          ["track_a"]      — cold-storage history available
          ["track_a", "track_b"]  — banana + cold-storage history + VOC/spectral sensors

    Rules:
      - No sensor history yet                           -> []
      - has_sensor_history                              -> ["track_a"]
      - product == "Banana" AND has_voc_spectral_sensors
                                                        -> append "track_b"
    """
    if not has_sensor_history:
        return []

    routes = ["track_a"]

    canon = _canonical(product)
    if canon == "Banana" and has_voc_spectral_sensors:
        routes.append("track_b")

    return routes
