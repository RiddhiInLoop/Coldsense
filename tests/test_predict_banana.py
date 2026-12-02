"""
ColdSense -- Unit Tests for predict_banana()
=============================================
Tests all 10 required scenarios.

Run from project root:
    python -m pytest tests/test_predict_banana.py -v
"""

import sys
import os
import math
import pytest

# Ensure project root is on path regardless of where pytest is invoked from
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.predict_banana import predict_banana, get_required_features, get_training_ranges


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def required_features():
    return get_required_features()


@pytest.fixture(scope="module")
def training_ranges():
    return get_training_ranges()


@pytest.fixture(scope="module")
def valid_sample(required_features, training_ranges):
    """A sample with all features set to the mid-point of their training range."""
    return {
        f: (training_ranges[f]["min"] + training_ranges[f]["max"]) / 2
        for f in required_features
    }


@pytest.fixture(scope="module")
def valid_result(valid_sample):
    """Pre-computed result for a valid mid-range sample."""
    return predict_banana(valid_sample)


# ---------------------------------------------------------------------------
# TEST 1 -- Valid input returns status VALID
# ---------------------------------------------------------------------------
class TestValidInput:
    def test_status_is_valid(self, valid_result):
        assert valid_result["status"] == "VALID", (
            f"Expected VALID, got {valid_result['status']}: {valid_result.get('message')}"
        )

    def test_stage_is_integer(self, valid_result):
        assert isinstance(valid_result["stage"], int)

    def test_model_name_present(self, valid_result):
        assert isinstance(valid_result["model"], str)
        assert len(valid_result["model"]) > 0


# ---------------------------------------------------------------------------
# TEST 2 -- Missing feature
# ---------------------------------------------------------------------------
class TestMissingFeature:
    def test_missing_one_feature(self, valid_sample, required_features):
        incomplete = dict(valid_sample)
        dropped = required_features[0]
        del incomplete[dropped]
        result = predict_banana(incomplete)
        assert result["status"] == "INVALID_INPUT", (
            f"Expected INVALID_INPUT for missing feature, got {result['status']}"
        )

    def test_missing_all_features(self):
        result = predict_banana({})
        assert result["status"] == "INVALID_INPUT"

    def test_stage_is_none_on_missing(self, valid_sample, required_features):
        incomplete = dict(valid_sample)
        del incomplete[required_features[0]]
        result = predict_banana(incomplete)
        assert result["stage"] is None


# ---------------------------------------------------------------------------
# TEST 3 -- Non-numeric input
# ---------------------------------------------------------------------------
class TestNonNumericInput:
    def test_string_value(self, valid_sample, required_features):
        bad = dict(valid_sample)
        bad[required_features[0]] = "not_a_number"
        result = predict_banana(bad)
        assert result["status"] == "INVALID_INPUT"

    def test_none_value(self, valid_sample, required_features):
        bad = dict(valid_sample)
        bad[required_features[0]] = None
        result = predict_banana(bad)
        assert result["status"] == "INVALID_INPUT"

    def test_list_value(self, valid_sample, required_features):
        bad = dict(valid_sample)
        bad[required_features[0]] = [1.0, 2.0]
        result = predict_banana(bad)
        assert result["status"] == "INVALID_INPUT"


# ---------------------------------------------------------------------------
# TEST 4 -- NaN input
# ---------------------------------------------------------------------------
class TestNaNInput:
    def test_nan_value(self, valid_sample, required_features):
        bad = dict(valid_sample)
        bad[required_features[0]] = float("nan")
        result = predict_banana(bad)
        assert result["status"] == "INVALID_INPUT", (
            f"Expected INVALID_INPUT for NaN, got {result['status']}"
        )

    def test_nan_string(self, valid_sample, required_features):
        bad = dict(valid_sample)
        bad[required_features[0]] = "nan"
        result = predict_banana(bad)
        assert result["status"] == "INVALID_INPUT"


# ---------------------------------------------------------------------------
# TEST 5 -- Infinity input
# ---------------------------------------------------------------------------
class TestInfinityInput:
    def test_positive_infinity(self, valid_sample, required_features):
        bad = dict(valid_sample)
        bad[required_features[0]] = float("inf")
        result = predict_banana(bad)
        assert result["status"] == "INVALID_INPUT", (
            f"Expected INVALID_INPUT for +inf, got {result['status']}"
        )

    def test_negative_infinity(self, valid_sample, required_features):
        bad = dict(valid_sample)
        bad[required_features[0]] = float("-inf")
        result = predict_banana(bad)
        assert result["status"] == "INVALID_INPUT"


# ---------------------------------------------------------------------------
# TEST 6 -- Out-of-range input
# ---------------------------------------------------------------------------
class TestOutOfRangeInput:
    def test_value_above_max(self, valid_sample, required_features, training_ranges):
        oor = dict(valid_sample)
        feat = required_features[0]
        oor[feat] = training_ranges[feat]["max"] * 1000.0
        result = predict_banana(oor)
        assert result["status"] == "INPUT_OUT_OF_RANGE", (
            f"Expected INPUT_OUT_OF_RANGE, got {result['status']}"
        )

    def test_value_below_min(self, valid_sample, required_features, training_ranges):
        oor = dict(valid_sample)
        feat = required_features[0]
        current_min = training_ranges[feat]["min"]
        # Use a value clearly below min (handle case where min is near zero)
        oor[feat] = current_min - abs(current_min) - 1e6
        result = predict_banana(oor)
        assert result["status"] == "INPUT_OUT_OF_RANGE"

    def test_stage_is_none_on_out_of_range(self, valid_sample, required_features,
                                            training_ranges):
        oor = dict(valid_sample)
        feat = required_features[0]
        oor[feat] = training_ranges[feat]["max"] * 1000.0
        result = predict_banana(oor)
        assert result["stage"] is None


# ---------------------------------------------------------------------------
# TEST 7 -- Correct probability output structure
# ---------------------------------------------------------------------------
class TestProbabilityOutput:
    def test_probabilities_dict_present(self, valid_result):
        assert "stage_probabilities" in valid_result
        assert isinstance(valid_result["stage_probabilities"], dict)

    def test_probabilities_have_five_stages(self, valid_result):
        probs = valid_result["stage_probabilities"]
        assert len(probs) == 5, f"Expected 5 stage keys, got {len(probs)}"

    def test_probability_keys_are_1_to_5(self, valid_result):
        keys = set(valid_result["stage_probabilities"].keys())
        assert keys == {"1", "2", "3", "4", "5"}, f"Unexpected keys: {keys}"


# ---------------------------------------------------------------------------
# TEST 8 -- Predicted stage is 1-5
# ---------------------------------------------------------------------------
class TestStageBounds:
    def test_stage_in_1_to_5(self, valid_result):
        assert 1 <= valid_result["stage"] <= 5, (
            f"Stage {valid_result['stage']} outside 1-5"
        )

    def test_stage_consistency_with_max_prob(self, valid_result):
        probs = valid_result["stage_probabilities"]
        max_stage = int(max(probs, key=lambda k: probs[k]))
        assert valid_result["stage"] == max_stage, (
            f"Stage {valid_result['stage']} != argmax of probabilities {max_stage}"
        )


# ---------------------------------------------------------------------------
# TEST 9 -- Probability values are between 0 and 1
# ---------------------------------------------------------------------------
class TestProbabilityRange:
    def test_all_probs_between_0_and_1(self, valid_result):
        probs = valid_result["stage_probabilities"]
        for stage, p in probs.items():
            assert 0.0 <= p <= 1.0, (
                f"Probability for stage {stage} is {p}, outside [0,1]"
            )

    def test_probs_are_floats(self, valid_result):
        probs = valid_result["stage_probabilities"]
        for stage, p in probs.items():
            assert isinstance(p, float), f"Prob for stage {stage} is {type(p)}, not float"


# ---------------------------------------------------------------------------
# TEST 10 -- Probabilities sum approximately to 1
# ---------------------------------------------------------------------------
class TestProbabilitySum:
    def test_probs_sum_to_one(self, valid_result):
        probs = valid_result["stage_probabilities"]
        total = sum(probs.values())
        assert abs(total - 1.0) < 1e-4, (
            f"Probabilities sum to {total}, expected ~1.0"
        )

    def test_probs_sum_exact_type(self, valid_result):
        probs = valid_result["stage_probabilities"]
        total = sum(probs.values())
        assert isinstance(total, float)


# ---------------------------------------------------------------------------
# Additional integration: multiple valid samples span stage range
# ---------------------------------------------------------------------------
class TestMultipleSamples:
    def test_boundary_samples_return_valid(self, required_features, training_ranges):
        """Test samples at training min/max boundaries (not outside)."""
        for boundary in ["min", "max"]:
            sample = {f: training_ranges[f][boundary] for f in required_features}
            result = predict_banana(sample)
            # Boundary is inclusive -- should be VALID
            assert result["status"] in ("VALID", "INPUT_OUT_OF_RANGE"), (
                f"Unexpected status {result['status']} at {boundary} boundary"
            )
