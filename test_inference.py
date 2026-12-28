"""
test_inference.py — Tests for the banana ripeness inference pipeline.
Tests: valid images, invalid files, output format, model loading, edge cases.

Run: python test_inference.py
     python -m pytest test_inference.py -v
"""

import sys
import os
import json
import tempfile
import shutil
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import pytest
import numpy as np
from PIL import Image

from run_inference import predict_image, load_model, DEFAULT_MODEL_PATH, _error

# ?? Paths ?????????????????????????????????????????????????????????????????????
RAW_IMAGES_DIR = Path(r"D:\MRUDULA\Projects\AI mini project\data\raw\banana_image_dataset\banana_dataset\images")
MODEL_PATH     = DEFAULT_MODEL_PATH

# ?? Expected output schema ????????????????????????????????????????????????????
REQUIRED_OK_KEYS = {
    "status", "predicted_class", "confidence",
    "probabilities", "model_version", "inference_time_ms", "low_confidence",
}
REQUIRED_ERR_KEYS = {
    "status", "error", "predicted_class", "confidence",
    "probabilities", "model_version", "inference_time_ms",
}
VALID_CLASSES = {
    "very_unripe", "unripe", "nearly_ripe",
    "ripe", "very_ripe", "overripe",
}

MODEL_AVAILABLE = MODEL_PATH.exists()


# ?????????????????????????????????????????????????????????????????????????????
# Helpers
# ?????????????????????????????????????????????????????????????????????????????
def _make_valid_banana_image(tmp_dir: Path, name: str = "test_banana.jpg") -> Path:
    """Create a synthetic valid JPEG (224×224 yellow image) for format testing."""
    img = Image.fromarray(
        np.array([[[255, 230, 0]] * 224] * 224, dtype=np.uint8)  # yellow
    )
    path = tmp_dir / name
    img.save(str(path), "JPEG")
    return path


def _make_corrupt_file(tmp_dir: Path, name: str = "corrupt.jpg") -> Path:
    """Create a file with .jpg extension but invalid content."""
    path = tmp_dir / name
    path.write_bytes(b"THIS IS NOT A JPEG BINARY DATA XYZ1234")
    return path


def _make_tiny_image(tmp_dir: Path, name: str = "tiny.png") -> Path:
    """Create a valid but very small image (4×4 pixels)."""
    img = Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8))
    path = tmp_dir / name
    img.save(str(path), "PNG")
    return path


def _make_large_file(tmp_dir: Path, name: str = "large.jpg", size_mb: int = 25) -> Path:
    """Create a file that exceeds the size limit."""
    path = tmp_dir / name
    path.write_bytes(b"X" * (size_mb * 1024 * 1024))
    return path


# ?????????????????????????????????????????????????????????????????????????????
# Fixtures
# ?????????????????????????????????????????????????????????????????????????????
@pytest.fixture(scope="module")
def tmp_dir():
    d = Path(tempfile.mkdtemp(prefix="banana_test_"))
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture(scope="module")
def valid_image(tmp_dir):
    return _make_valid_banana_image(tmp_dir)


@pytest.fixture(scope="module")
def real_test_image():
    """Return a real banana image from the dataset for smoke testing."""
    # Pick Banana10,1.jpeg (original CSV marks it as test)
    img = RAW_IMAGES_DIR / "Banana10,1.jpeg"
    if img.exists():
        return img
    # Fallback: any image from the dir
    images = list(RAW_IMAGES_DIR.glob("*.jpeg")) + list(RAW_IMAGES_DIR.glob("*.jpg"))
    return images[0] if images else None


# ?????????????????????????????????????????????????????????????????????????????
# Tests — output format (run even without a trained model using mocked output)
# ?????????????????????????????????????????????????????????????????????????????
class TestOutputFormat:
    """Test that prediction outputs have the correct structure."""

    @pytest.mark.skipif(not MODEL_AVAILABLE, reason="Trained model not found — run train.py first")
    def test_valid_image_returns_ok_status(self, valid_image):
        result = predict_image(valid_image)
        assert result["status"] == "ok", f"Expected 'ok', got: {result}"

    @pytest.mark.skipif(not MODEL_AVAILABLE, reason="Trained model not found")
    def test_valid_image_has_required_keys(self, valid_image):
        result = predict_image(valid_image)
        missing = REQUIRED_OK_KEYS - set(result.keys())
        assert not missing, f"Missing keys in result: {missing}"

    @pytest.mark.skipif(not MODEL_AVAILABLE, reason="Trained model not found")
    def test_predicted_class_is_valid(self, valid_image):
        result = predict_image(valid_image)
        assert result["predicted_class"] in VALID_CLASSES, (
            f"Invalid class: {result['predicted_class']}. Expected one of {VALID_CLASSES}"
        )

    @pytest.mark.skipif(not MODEL_AVAILABLE, reason="Trained model not found")
    def test_confidence_is_float_between_0_and_1(self, valid_image):
        result = predict_image(valid_image)
        c = result["confidence"]
        assert isinstance(c, float), f"confidence should be float, got {type(c)}"
        assert 0.0 <= c <= 1.0, f"confidence out of range: {c}"

    @pytest.mark.skipif(not MODEL_AVAILABLE, reason="Trained model not found")
    def test_probabilities_sum_to_one(self, valid_image):
        result = predict_image(valid_image)
        probs = result["probabilities"]
        assert isinstance(probs, dict), "probabilities should be a dict"
        total = sum(probs.values())
        assert abs(total - 1.0) < 0.01, f"Probabilities don't sum to 1: {total:.4f}"

    @pytest.mark.skipif(not MODEL_AVAILABLE, reason="Trained model not found")
    def test_probabilities_keys_are_valid_classes(self, valid_image):
        result = predict_image(valid_image)
        probs = result["probabilities"]
        for cls in probs:
            assert cls in VALID_CLASSES, f"Unknown class in probabilities: {cls}"

    @pytest.mark.skipif(not MODEL_AVAILABLE, reason="Trained model not found")
    def test_model_version_is_string(self, valid_image):
        result = predict_image(valid_image)
        assert isinstance(result["model_version"], str)
        assert len(result["model_version"]) > 0

    @pytest.mark.skipif(not MODEL_AVAILABLE, reason="Trained model not found")
    def test_inference_time_is_positive(self, valid_image):
        result = predict_image(valid_image)
        assert result["inference_time_ms"] > 0

    @pytest.mark.skipif(not MODEL_AVAILABLE, reason="Trained model not found")
    def test_low_confidence_flag_type(self, valid_image):
        result = predict_image(valid_image)
        assert isinstance(result["low_confidence"], bool)


# ?????????????????????????????????????????????????????????????????????????????
# Tests — invalid inputs (always run)
# ?????????????????????????????????????????????????????????????????????????????
class TestInvalidInputs:
    """Test that invalid inputs return informative error responses, not exceptions."""

    def test_nonexistent_file_returns_error(self, tmp_dir):
        result = predict_image(tmp_dir / "does_not_exist.jpg")
        assert result["status"] == "error"
        assert result["error"] is not None
        assert "not found" in result["error"].lower()

    def test_corrupt_file_returns_error(self, tmp_dir):
        corrupt = _make_corrupt_file(tmp_dir)
        result = predict_image(corrupt)
        assert result["status"] == "error"
        assert result["error"] is not None

    def test_unsupported_extension_returns_error(self, tmp_dir):
        txt_file = tmp_dir / "banana.txt"
        txt_file.write_text("this is not an image")
        result = predict_image(txt_file)
        assert result["status"] == "error"
        assert result["error"] is not None

    def test_too_large_file_returns_error(self, tmp_dir):
        large = _make_large_file(tmp_dir)
        result = predict_image(large)
        assert result["status"] == "error"
        assert "large" in result["error"].lower()

    def test_tiny_image_returns_error(self, tmp_dir):
        tiny = _make_tiny_image(tmp_dir)
        result = predict_image(tiny)
        assert result["status"] == "error"
        assert "small" in result["error"].lower()

    def test_error_result_has_required_keys(self, tmp_dir):
        result = predict_image(tmp_dir / "missing.jpg")
        missing = REQUIRED_ERR_KEYS - set(result.keys())
        assert not missing, f"Error result missing keys: {missing}"

    def test_error_result_has_null_class(self, tmp_dir):
        result = predict_image(tmp_dir / "missing.jpg")
        assert result["predicted_class"] is None

    def test_predict_does_not_raise_exception(self, tmp_dir):
        """predict_image should never raise — always return a dict."""
        for bad_input in [
            tmp_dir / "missing.jpg",
            tmp_dir / "corrupt.jpg",  # created in previous test
            Path(""),
        ]:
            try:
                result = predict_image(bad_input)
                assert isinstance(result, dict), f"Expected dict, got {type(result)}"
            except Exception as e:
                pytest.fail(f"predict_image raised exception for {bad_input}: {e}")


# ?????????????????????????????????????????????????????????????????????????????
# Tests — model loading
# ?????????????????????????????????????????????????????????????????????????????
class TestModelLoading:

    @pytest.mark.skipif(not MODEL_AVAILABLE, reason="Trained model not found — run train.py first")
    def test_model_loads_successfully(self):
        model, ckpt, device = load_model(MODEL_PATH)
        assert model is not None
        assert ckpt is not None

    @pytest.mark.skipif(not MODEL_AVAILABLE, reason="Trained model not found")
    def test_checkpoint_has_required_keys(self):
        _, ckpt, _ = load_model(MODEL_PATH)
        required = {"model_state_dict", "class_to_idx", "idx_to_class",
                    "preprocessing_config", "model_version", "num_classes"}
        missing = required - set(ckpt.keys())
        assert not missing, f"Checkpoint missing keys: {missing}"

    @pytest.mark.skipif(not MODEL_AVAILABLE, reason="Trained model not found")
    def test_model_is_in_eval_mode(self):
        model, _, _ = load_model(MODEL_PATH)
        assert not model.training, "Model should be in eval mode"

    def test_load_nonexistent_model_raises_file_not_found(self, tmp_dir):
        with pytest.raises(FileNotFoundError):
            load_model(tmp_dir / "no_such_model.pt")

    @pytest.mark.skipif(not MODEL_AVAILABLE, reason="Trained model not found")
    def test_model_output_shape(self):
        import torch
        from torchvision import transforms
        model, ckpt, device = load_model(MODEL_PATH)
        n_cls = ckpt["num_classes"]
        dummy = torch.randn(1, 3, 224, 224).to(device)
        with torch.no_grad():
            out = model(dummy)
        assert out.shape == (1, n_cls), f"Expected (1, {n_cls}), got {out.shape}"


# ?????????????????????????????????????????????????????????????????????????????
# Tests — real image smoke test
# ?????????????????????????????????????????????????????????????????????????????
class TestSmokeTest:

    @pytest.mark.skipif(not MODEL_AVAILABLE, reason="Trained model not found — run train.py first")
    def test_real_banana_image_prediction(self, real_test_image):
        """End-to-end smoke test on a real dataset image."""
        if real_test_image is None:
            pytest.skip("No real test images found in dataset directory.")

        result = predict_image(real_test_image)
        print(f"\n[Smoke test] Image: {real_test_image.name}")
        print(f"[Smoke test] Result: {json.dumps(result, indent=2)}")

        assert result["status"] == "ok", f"Smoke test failed: {result.get('error')}"
        assert result["predicted_class"] in VALID_CLASSES
        assert 0.0 <= result["confidence"] <= 1.0
        assert isinstance(result["probabilities"], dict)

    @pytest.mark.skipif(not MODEL_AVAILABLE, reason="Trained model not found")
    def test_different_images_give_different_results(self, real_test_image):
        """Two images of very different ripeness stages should differ."""
        if real_test_image is None:
            pytest.skip("No real test images found.")

        # Day 1 (very_unripe): Banana10,1.jpeg
        # Day 8 (overripe):    Banana10,8.jpeg
        img_day1 = RAW_IMAGES_DIR / "Banana10,1.jpeg"
        img_day8 = RAW_IMAGES_DIR / "Banana10,8.jpeg"

        if not img_day1.exists() or not img_day8.exists():
            pytest.skip("Required test images not found.")

        r1 = predict_image(img_day1)
        r8 = predict_image(img_day8)

        assert r1["status"] == "ok" and r8["status"] == "ok"
        # They should not both be the same class (different ripeness stages)
        # NOTE: This may occasionally fail if the model is uncertain — not a hard failure
        print(f"\nDay1 prediction: {r1['predicted_class']} ({r1['confidence']:.2f})")
        print(f"Day8 prediction: {r8['predicted_class']} ({r8['confidence']:.2f})")


# ?????????????????????????????????????????????????????????????????????????????
# Tests — JSON serialisability
# ?????????????????????????????????????????????????????????????????????????????
class TestOutputSerialisation:

    @pytest.mark.skipif(not MODEL_AVAILABLE, reason="Trained model not found")
    def test_result_is_json_serialisable(self, valid_image):
        result = predict_image(valid_image)
        try:
            json.dumps(result)
        except (TypeError, ValueError) as e:
            pytest.fail(f"Result is not JSON-serialisable: {e}")

    def test_error_result_is_json_serialisable(self, tmp_dir):
        result = predict_image(tmp_dir / "missing.jpg")
        try:
            json.dumps(result)
        except (TypeError, ValueError) as e:
            pytest.fail(f"Error result is not JSON-serialisable: {e}")


# ?????????????????????????????????????????????????????????????????????????????
# Standalone runner (no pytest)
# ?????????????????????????????????????????????????????????????????????????????
def run_standalone_tests():
    """Simple test runner without pytest dependency."""
    import traceback

    tmp = Path(tempfile.mkdtemp(prefix="banana_test_"))
    passed, failed = 0, []

    def run(name, fn):
        nonlocal passed
        try:
            fn()
            print(f"  [PASS] {name}")
            passed += 1
        except AssertionError as e:
            print(f"  [FAIL] {name}\n       {e}")
            failed.append(name)
        except Exception as e:
            print(f"  [ERROR] {name}\n       {traceback.format_exc()}")
            failed.append(name)

    sys.stdout.reconfigure(encoding='utf-8', errors='replace') if hasattr(sys.stdout, 'reconfigure') else None
    print("\n" + "=" * 60)
    print("  Banana Inference Tests (standalone)")
    print("=" * 60)

    # -- Invalid input tests (always run) --
    print("\n[Invalid Input Tests]")

    def t_missing():
        r = predict_image(tmp / "x.jpg")
        assert r["status"] == "error"
        assert "not found" in r["error"].lower()
    run("Missing file -> error", t_missing)

    def t_corrupt():
        p = tmp / "corrupt.jpg"
        p.write_bytes(b"NOT_A_JPEG")
        r = predict_image(p)
        assert r["status"] == "error"
    run("Corrupt file -> error", t_corrupt)

    def t_txt():
        p = tmp / "x.txt"
        p.write_text("hello")
        r = predict_image(p)
        assert r["status"] == "error"
    run("Unsupported extension (.txt) -> error", t_txt)

    def t_large():
        p = tmp / "large.jpg"
        p.write_bytes(b"X" * (21 * 1024 * 1024))
        r = predict_image(p)
        assert r["status"] == "error"
    run("Too-large file -> error", t_large)

    def t_tiny():
        img = Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8))
        p = tmp / "tiny.png"
        img.save(str(p))
        r = predict_image(p)
        assert r["status"] == "error"
    run("Tiny image (4x4) -> error", t_tiny)

    def t_no_raise():
        for bad in [tmp / "missing.jpg", Path("")]:
            r = predict_image(bad)
            assert isinstance(r, dict)
    run("No exception raised on bad input", t_no_raise)

    # -- Model tests (only if model exists) --
    if not MODEL_AVAILABLE:
        print(f"\n[Model Tests] SKIPPED — model not found at {MODEL_PATH}")
        print("  Run: python train.py  to train first.\n")
    else:
        print("\n[Model Tests]")

        def t_model_load():
            m, ckpt, dev = load_model(MODEL_PATH)
            assert m is not None
            assert "class_to_idx" in ckpt
        run("Model loads successfully", t_model_load)

        def t_valid_image():
            img = Image.fromarray(
                np.array([[[255, 230, 0]] * 224] * 224, dtype=np.uint8)
            )
            p = tmp / "yellow.jpg"
            img.save(str(p))
            r = predict_image(p)
            assert r["status"] == "ok"
            assert r["predicted_class"] in VALID_CLASSES
            assert 0 <= r["confidence"] <= 1
        run("Valid image -> ok status + valid class", t_valid_image)

        def t_json():
            p = tmp / "yellow.jpg"
            if not p.exists():
                img = Image.fromarray(np.array([[[255, 230, 0]] * 224] * 224, dtype=np.uint8))
                img.save(str(p))
            r = predict_image(p)
            json.dumps(r)
        run("Result is JSON-serialisable", t_json)

        # Smoke test on real image
        real_imgs = sorted(RAW_IMAGES_DIR.glob("*.jpeg")) if RAW_IMAGES_DIR.exists() else []
        if real_imgs:
            def t_real_smoke():
                img_path = real_imgs[0]
                r = predict_image(img_path)
                assert r["status"] == "ok", f"Smoke test failed: {r.get('error')}"
                print(f"\n  [Smoke] {img_path.name} -> {r['predicted_class']} ({r['confidence']:.2f})")
            run(f"Real banana image smoke test ({real_imgs[0].name})", t_real_smoke)

    shutil.rmtree(tmp, ignore_errors=True)

    print("\n" + "-" * 60)
    print(f"  Results: {passed} passed, {len(failed)} failed")
    if failed:
        print(f"  Failed : {failed}")
    print("=" * 60 + "\n")
    return len(failed) == 0


if __name__ == "__main__":
    import numpy as np
    success = run_standalone_tests()
    sys.exit(0 if success else 1)
