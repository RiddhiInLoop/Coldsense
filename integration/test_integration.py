"""
integration/test_integration.py
=================================
6 integration tests for the ColdSense routing and orchestration layer.

These tests exercise:
  1. router.route_intake  — routing decisions only (no model calls)
  2. orchestrator.register_batch / monitor_batch — full call path
     (mocked where real model would require hardware/files)

All 6 test JSON outputs are written to integration_test_output.txt.

Run:
    python -m pytest integration/test_integration.py -v
or:
    python integration/test_integration.py   (standalone)
"""

from __future__ import annotations

import sys
import os
import json
import datetime
from unittest.mock import patch, MagicMock

# Ensure project root is on path
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from integration.router import route_intake, route_monitoring
import integration.orchestrator as orch

OUTPUT_PATH = os.path.join(_ROOT, "integration_test_output.txt")

results: list[dict] = []


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _save_results():
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write("ColdSense Integration Test Output\n")
        f.write(f"Generated: {datetime.datetime.now().isoformat()}\n")
        f.write("=" * 70 + "\n\n")
        for i, r in enumerate(results, 1):
            f.write(f"TEST {i}: {r['test_name']}\n")
            f.write("-" * 70 + "\n")
            f.write(json.dumps(r["output"], indent=2, default=str))
            f.write("\n\n")


# ---------------------------------------------------------------------------
# Test 1 — Register banana with photo, no sensor data -> friend_image_expiry
# ---------------------------------------------------------------------------
def test_1_register_banana_with_photo():
    """Banana + photo path -> route MUST be friend_image_expiry."""
    # Test the router decision (no model call needed)
    routing = route_intake("Banana", has_photo=True, has_harvest_date=False)
    assert routing["route"] == "friend_image_expiry", (
        f"Expected friend_image_expiry, got {routing['route']}"
    )
    assert routing["basis"] == "REAL_DATA_VALIDATED_NARROW_SCOPE"

    # Orchestrator call — mock the actual model so no image file is needed
    fake_pipeline_output = {
        "status": "ok",
        "ripeness_assessment": {
            "predicted_class": "ripe",
            "confidence": 0.82,
        },
        "expiry_shelf_life_assessment": {
            "status": "ok",
            "predicted_remaining_days": 2.1,
            "prediction_interval_days": [1.5, 2.9],
            "training_context": "Cavendish banana, real ambient data",
            "warning": None,
        },
        "summary_recommendation": "Banana is ripe. Estimated 2.1 days remaining.",
    }
    with patch.object(orch, "_get_run_banana_pipeline",
                      return_value=lambda path: fake_pipeline_output):
        result = orch.register_batch(
            product    = "Banana",
            batch_id   = "TEST_B001",
            photo_path = "/fake/banana.jpg",
        )

    assert result["source"]  == "friend_image_expiry"
    assert result["basis"]   == "REAL_DATA_VALIDATED_NARROW_SCOPE"
    assert result["status"]  == "ok"
    assert result["predicted_expiry_date"] is not None

    output = {
        "test_name":   "1 — Register banana with photo → friend_image_expiry",
        "route":       result["source"],
        "basis":       result["basis"],
        "expiry_date": result["predicted_expiry_date"],
        "scope_note":  result["scope_note"],
        "status":      result["status"],
        "routing_decision": routing,
    }
    results.append({"test_name": output["test_name"], "output": output})
    print(f"  [PASS] Test 1: route={result['source']}, expiry={result['predicted_expiry_date']}")
    return output


# ---------------------------------------------------------------------------
# Test 2 — Register mango, no photo/harvest_date -> reference_lookup
# ---------------------------------------------------------------------------
def test_2_register_mango_no_data():
    """Mango with no photo and no harvest_date -> reference_lookup."""
    routing = route_intake("Mango", has_photo=False, has_harvest_date=False)
    assert routing["route"] == "reference_lookup"
    assert routing["basis"] == "LOOKUP_NOT_PREDICTED"
    assert routing["l_ref_days"] == 21.0   # (14+28)/2

    result = orch.register_batch(
        product    = "Mango",
        batch_id   = "TEST_M001",
        photo_path = None,
    )
    assert result["source"] == "reference_lookup"
    assert result["basis"]  == "LOOKUP_NOT_PREDICTED"
    assert result["status"] == "ok"
    assert result["predicted_expiry_date"] is not None  # today + 21 days

    output = {
        "test_name":   "2 — Register mango, no photo/harvest_date → reference_lookup",
        "route":       result["source"],
        "basis":       result["basis"],
        "l_ref_days":  21.0,
        "expiry_date": result["predicted_expiry_date"],
        "scope_note":  result["scope_note"],
        "status":      result["status"],
    }
    results.append({"test_name": output["test_name"], "output": output})
    print(f"  [PASS] Test 2: route={result['source']}, expiry={result['predicted_expiry_date']}")
    return output


# ---------------------------------------------------------------------------
# Test 3 — Register apple with harvest_date -> friend_synthetic_expiry
# ---------------------------------------------------------------------------
def test_3_register_apple_with_harvest_date():
    """Apple + harvest_date -> friend_synthetic_expiry."""
    routing = route_intake("apple", has_photo=False, has_harvest_date=True)
    assert routing["route"] == "friend_synthetic_expiry"
    assert routing["basis"] == "SYNTHETIC"

    fake_expiry_output = {
        "product": "Honeycrisp Apple",
        "visual_condition": "No Photo Provided (Using Telemetry & Batch Age)",
        "visual_confidence": 0.0,
        "estimated_remaining_days": 45.0,
        "expiry_window": {
            "start": "2026-11-17",
            "end":   "2026-11-20",
        },
        "sellable": True,
        "sellability_confidence": 0.94,
        "model_version": "1.0.0",
    }

    class _FakePipeline:
        def predict(self, input_data, current_date=None):
            return fake_expiry_output

    with patch.object(orch, "_get_expiry_pipeline", return_value=_FakePipeline()):
        result = orch.register_batch(
            product      = "apple",
            batch_id     = "TEST_A001",
            harvest_date = "2026-10-01",
            category     = "apple",
        )

    assert result["source"] == "friend_synthetic_expiry"
    assert result["basis"]  == "SYNTHETIC"
    assert result["status"] == "ok"
    assert result["predicted_expiry_date"] is not None

    output = {
        "test_name":   "3 — Register apple with harvest_date → friend_synthetic_expiry",
        "route":       result["source"],
        "basis":       result["basis"],
        "expiry_date": result["predicted_expiry_date"],
        "scope_note":  result["scope_note"],
        "status":      result["status"],
    }
    results.append({"test_name": output["test_name"], "output": output})
    print(f"  [PASS] Test 3: route={result['source']}, expiry={result['predicted_expiry_date']}")
    return output


# ---------------------------------------------------------------------------
# Test 4 — Monitor banana with temp/humidity only -> track_a ONLY
# ---------------------------------------------------------------------------
def test_4_monitor_banana_no_voc():
    """Monitor Banana with temp+humidity but no VOC/spectral -> track_a only."""
    routes = route_monitoring("Banana", has_sensor_history=True, has_voc_spectral_sensors=False)
    assert routes == ["track_a"], f"Expected ['track_a'], got {routes}"

    fake_track_a = {
        "product": "Banana",
        "batch_id": "TEST_B002",
        "freshness_index": 72.5,
        "freshness_status": "GOOD",
        "remaining_shelf_life_days": 5.1,
        "spoilage_risk": 0.12,
        "spoilage_status": "LOW",
        "spoiled": False,
        "chilling_flag": False,
        "prediction_valid": True,
        "model_type": "SYNTHETIC_DATA_PROTOTYPE",
        "status": "OK",
        "warnings": [],
        "explanation": "Banana at 13.5C, 2 days in storage.",
    }

    with patch.object(orch, "_get_predict_freshness",
                      return_value=lambda d: fake_track_a):
        result = orch.monitor_batch(
            product      = "Banana",
            batch_id     = "TEST_B002",
            temp_c       = 13.5,
            storage_hour = 48,
            humidity_pct = 91.0,
            sensor_reading = None,   # no VOC
        )

    assert result["models_called"] == ["track_a"]
    track_b_sources = [p["source"] for p in result["predictions"] if "track_b" in p["source"]]
    assert len(track_b_sources) == 0, "track_b should NOT be called without VOC sensors"
    assert result["recommended_action"] == "Normal - monitor"

    output = {
        "test_name":           "4 — Monitor banana, temp+humidity only → track_a only",
        "models_called":       result["models_called"],
        "predictions_sources": [p["source"] for p in result["predictions"]],
        "recommended_action":  result["recommended_action"],
        "models_disagree":     result["models_disagree"],
        "status":              result["status"],
        "freshness_index":     result["predictions"][0].get("freshness_index") if result["predictions"] else None,
    }
    results.append({"test_name": output["test_name"], "output": output})
    print(f"  [PASS] Test 4: models_called={result['models_called']}, action={result['recommended_action']}")
    return output


# ---------------------------------------------------------------------------
# Test 5 — Monitor banana with temp/humidity + VOC/spectral -> track_a + track_b
# ---------------------------------------------------------------------------
def test_5_monitor_banana_with_voc():
    """Monitor Banana with temp+humidity+VOC/spectral -> track_a AND track_b."""
    routes = route_monitoring("Banana", has_sensor_history=True, has_voc_spectral_sensors=True)
    assert "track_a" in routes, f"track_a missing: {routes}"
    assert "track_b" in routes, f"track_b missing: {routes}"

    fake_track_a = {
        "product": "Banana", "batch_id": "TEST_B003",
        "freshness_index": 85.0, "freshness_status": "EXCELLENT",
        "remaining_shelf_life_days": 12.4, "spoilage_risk": 0.03,
        "spoilage_status": "LOW", "spoiled": False,
        "chilling_flag": False, "prediction_valid": True,
        "model_type": "SYNTHETIC_DATA_PROTOTYPE", "status": "OK",
        "warnings": [], "explanation": "Track A output.",
    }
    fake_track_b = {
        "stage": 2,
        "stage_label": "Green, beginning to ripen",
        "stage_probabilities": {"1": 0.05, "2": 0.78, "3": 0.12, "4": 0.04, "5": 0.01},
        "model_type": "REAL_DATA_VALIDATED",
        "model_accuracy": "GroupKFold ~98.03%",
        "important_note": "Ripeness stage only — not freshness/shelf-life.",
        "status": "VALID",
        "message": "OK",
    }

    sensor_data = {
        "TGS20": 500.0, "TGS02": 1800.0, "SGP": 112.0,
        "Temp-int": 14.0, "Press-int": 990.0, "Humid-int": 64.0,
        "Temp-ext": 13.5, "Press-ext": 990.5, "Humid-ext": 57.0,
        "SpA410": 8.5, "SpB435": 2.5, "SpC460": 1.2, "SpD485": 1.1,
        "SpE510": 5.0, "SpF535": 10.5, "SpG560": 2.0, "SpH585": 1.8,
        "SpI645": 0.9, "SpS680": 0.3, "SpJ705": 0.5, "SpT730": 2.1,
        "SpU760": 0.7, "SpV810": 1.5, "SpW860": 4.2, "SpK900": 2.3, "SpL940": 1.0,
    }

    with patch.object(orch, "_get_predict_freshness",
                      return_value=lambda d: fake_track_a), \
         patch.object(orch, "_get_predict_banana",
                      return_value=lambda d: fake_track_b):
        result = orch.monitor_batch(
            product        = "Banana",
            batch_id       = "TEST_B003",
            temp_c         = 14.0,
            storage_hour   = 24,
            humidity_pct   = 91.0,
            sensor_reading = sensor_data,
        )

    sources = [p["source"] for p in result["predictions"]]
    assert "track_a_freshness" in sources
    assert "track_b_banana_ripeness" in sources
    assert result["recommended_action"] == "Normal - monitor"

    output = {
        "test_name":           "5 — Monitor banana with VOC/spectral → track_a + track_b",
        "models_called":       result["models_called"],
        "predictions_sources": sources,
        "recommended_action":  result["recommended_action"],
        "models_disagree":     result["models_disagree"],
        "status":              result["status"],
        "freshness_index":     next((p.get("freshness_index") for p in result["predictions"]
                                     if p["source"] == "track_a_freshness"), None),
        "ripeness_stage":      next((p.get("stage") for p in result["predictions"]
                                     if p["source"] == "track_b_banana_ripeness"), None),
        "ripeness_scope_note": next((p.get("scope_note") for p in result["predictions"]
                                     if p["source"] == "track_b_banana_ripeness"), None),
    }
    results.append({"test_name": output["test_name"], "output": output})
    print(f"  [PASS] Test 5: models_called={result['models_called']}, action={result['recommended_action']}")
    return output


# ---------------------------------------------------------------------------
# Test 6 — Monitor mango -> track_a only, never track_b
# ---------------------------------------------------------------------------
def test_6_monitor_mango():
    """Monitor Mango (non-banana) -> track_a only, track_b never called."""
    routes_no_voc = route_monitoring("Mango", has_sensor_history=True, has_voc_spectral_sensors=False)
    routes_voc    = route_monitoring("Mango", has_sensor_history=True, has_voc_spectral_sensors=True)
    assert routes_no_voc == ["track_a"], f"Mango no-VOC: expected ['track_a'], got {routes_no_voc}"
    assert routes_voc    == ["track_a"], f"Mango with-VOC: expected ['track_a'], got {routes_voc}"

    fake_track_a = {
        "product": "Mango", "batch_id": "TEST_MG001",
        "freshness_index": 55.0, "freshness_status": "FAIR",
        "remaining_shelf_life_days": 8.2, "spoilage_risk": 0.25,
        "spoilage_status": "LOW", "spoiled": False,
        "chilling_flag": False, "prediction_valid": True,
        "model_type": "SYNTHETIC_DATA_PROTOTYPE", "status": "OK",
        "warnings": [], "explanation": "Track A output for Mango.",
    }

    with patch.object(orch, "_get_predict_freshness",
                      return_value=lambda d: fake_track_a):
        result = orch.monitor_batch(
            product      = "Mango",
            batch_id     = "TEST_MG001",
            temp_c       = 12.0,
            storage_hour = 96,
            humidity_pct = 90.0,
        )

    sources = [p["source"] for p in result["predictions"]]
    assert "track_a_freshness" in sources
    assert "track_b_banana_ripeness" not in sources
    assert result["models_called"] == ["track_a"]

    output = {
        "test_name":           "6 — Monitor mango → track_a only, track_b never",
        "models_called":       result["models_called"],
        "predictions_sources": sources,
        "recommended_action":  result["recommended_action"],
        "models_disagree":     result["models_disagree"],
        "status":              result["status"],
        "route_check_no_voc":  routes_no_voc,
        "route_check_with_voc": routes_voc,
        "freshness_index":     result["predictions"][0].get("freshness_index") if result["predictions"] else None,
    }
    results.append({"test_name": output["test_name"], "output": output})
    print(f"  [PASS] Test 6: models_called={result['models_called']}, track_b absent=True")
    return output


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
def run_all():
    print("\nColdSense Integration Tests")
    print("=" * 50)
    test_1_register_banana_with_photo()
    test_2_register_mango_no_data()
    test_3_register_apple_with_harvest_date()
    test_4_monitor_banana_no_voc()
    test_5_monitor_banana_with_voc()
    test_6_monitor_mango()
    _save_results()
    print(f"\n  [SAVED] integration_test_output.txt  ({len(results)} tests)")
    print(f"  ALL {len(results)}/6 INTEGRATION TESTS PASSED\n")


if __name__ == "__main__":
    run_all()
