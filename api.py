"""
api.py — FastAPI inference endpoint for Banana Ripeness Classifier.
Port   : 8081 (separate from existing Expiry API on port 8080)
Input  : POST /predict-image — multipart/form-data with 'file' field (image)
Output : JSON with predicted class, probabilities, confidence, model version.

Run: python api.py
     uvicorn api:app --host 0.0.0.0 --port 8081
"""

import io
import sys
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# Import from run_inference (same package)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_inference import predict_image, DEFAULT_MODEL_PATH, load_model, _build_transform, _error
from PIL import Image, UnidentifiedImageError
import torch
import tempfile
import os
import time

# ?? App ???????????????????????????????????????????????????????????????????????
app = FastAPI(
    title="Banana Ripeness Classifier API",
    description=(
        "Image-only banana ripeness/freshness classification.\n\n"
        "- **Input**: One banana image (JPEG, PNG, BMP, WebP, TIFF)\n"
        "- **Output**: Predicted visual ripeness class, confidence scores, model version\n"
        "- **Port**: 8081 (separate from Expiry API on port 8080)\n"
        "- **No metadata required**: The model uses only the image for prediction."
    ),
    version="1.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Pre-load model at startup for faster inference
_model_loaded = False


@app.on_event("startup")
async def startup_event():
    global _model_loaded
    try:
        load_model(DEFAULT_MODEL_PATH)
        _model_loaded = True
        print(f"[API] Model loaded from: {DEFAULT_MODEL_PATH}")
    except FileNotFoundError:
        print(f"[API] WARNING: Model not found at {DEFAULT_MODEL_PATH}")
        print("[API] Train the model first: python train.py")
        _model_loaded = False


# ?? Response schema ???????????????????????????????????????????????????????????
class PredictionResponse(BaseModel):
    status: str
    predicted_class: str | None
    description: str | None = None
    confidence: float | None
    low_confidence: bool | None = None
    warning: str | None = None
    probabilities: dict | None
    model_version: str | None
    inference_time_ms: float
    error: str | None = None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_path: str
    api_version: str


# ?? Endpoints ?????????????????????????????????????????????????????????????????
@app.get("/", include_in_schema=False)
async def root():
    return {
        "service": "Banana Ripeness Classifier API",
        "version": "1.0",
        "port": 8081,
        "docs": "/docs",
        "health": "/health",
        "predict_endpoint": "POST /predict-image",
    }


@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check — reports whether the model is loaded and ready."""
    return HealthResponse(
        status="ok" if _model_loaded else "model_not_loaded",
        model_loaded=_model_loaded,
        model_path=str(DEFAULT_MODEL_PATH),
        api_version="1.0",
    )


@app.post(
    "/predict-image",
    response_model=PredictionResponse,
    summary="Classify banana ripeness from an image",
    description=(
        "Upload a single banana image to get a ripeness classification.\n\n"
        "**Accepted formats**: JPEG, PNG, BMP, WebP, TIFF\n"
        "**No metadata required**: prediction is based solely on the image.\n\n"
        "**Classes**: `very_unripe`, `unripe`, `nearly_ripe`, `ripe`, `very_ripe`, `overripe`\n\n"
        "**Sample request (curl)**:\n"
        "```bash\n"
        "curl -X POST http://localhost:8081/predict-image \\\n"
        "     -F 'file=@banana.jpg'\n"
        "```\n\n"
        "**Sample response**:\n"
        "```json\n"
        '{"status": "ok", "predicted_class": "ripe", "confidence": 0.87, '
        '"low_confidence": false, "probabilities": {"ripe": 0.87, "very_ripe": 0.09, ...}, '
        '"model_version": "v1.0", "inference_time_ms": 120.5}\n'
        "```"
    ),
)
async def predict_image_endpoint(file: UploadFile = File(..., description="Banana image file")):
    """POST /predict-image — classify banana ripeness from an uploaded image."""
    t0 = time.time()

    if not _model_loaded:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Train the model first: python train.py",
        )

    # Validate content type (best-effort — browsers/clients may send wrong type)
    valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}
    filename = file.filename or "upload"
    ext = Path(filename).suffix.lower()

    # ?? Save to temp file, run inference ???????????????????????????????????
    suffix = ext if ext in valid_extensions else ".jpg"
    try:
        contents = await file.read()
        if not contents:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        max_bytes = 20 * 1024 * 1024
        if len(contents) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File too large ({len(contents)/(1024*1024):.1f} MB). Max 20 MB.",
            )

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(contents)
            tmp_path = tmp.name

        result = predict_image(tmp_path, model_path=DEFAULT_MODEL_PATH)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference failed: {e}")
    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass

    return PredictionResponse(**{k: result.get(k) for k in PredictionResponse.model_fields})


# ?? Run ???????????????????????????????????????????????????????????????????????
if __name__ == "__main__":
    import uvicorn
    print("\n" + "=" * 55)
    print("  Banana Ripeness Classifier API")
    print("  Port: 8081  (separate from Expiry API on 8080)")
    print("  Docs: http://localhost:8081/docs")
    print("=" * 55 + "\n")
    uvicorn.run(app, host="0.0.0.0", port=8081, log_level="info")
