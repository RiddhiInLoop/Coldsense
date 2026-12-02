"""
integration/api.py
===================
FastAPI application for ColdSense Integration Layer.

Endpoints:
  POST /batch/register  -> register_batch()
  POST /batch/monitor   -> monitor_batch()
  GET  /health
  GET  /batch/{batch_id} -> last known profile (in-memory)

Run with:
  pip install fastapi uvicorn
  uvicorn integration.api:app --reload --port 8000
"""

from __future__ import annotations

# Ensure the project root is always on sys.path regardless of how uvicorn
# launches the reloader subprocess (PYTHONPATH is not reliably inherited).
import sys, os as _os
_PROJECT_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from typing import Optional, Any
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import datetime

from integration.orchestrator import register_batch, monitor_batch, get_batch_profile

app = FastAPI(
    title="ColdSense Integration API",
    description=(
        "Unified API combining: "
        "(1) friend image-based banana expiry [REAL, narrow scope], "
        "(2) friend synthetic 5-commodity expiry [SYNTHETIC], "
        "(3) ColdSense Track A 11-fruit cold-storage freshness/spoilage [SIMULATED], "
        "(4) ColdSense Track B banana ripeness sensor model [REAL_DATA_VALIDATED]."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class RegisterRequest(BaseModel):
    product:       str            = Field(..., example="Banana")
    batch_id:      str            = Field(..., example="BATCH_001")
    photo_path:    Optional[str]  = Field(None, example="/data/images/banana01.jpg")
    harvest_date:  Optional[str]  = Field(None, example="2026-09-28")
    category:      Optional[str]  = Field(None, example="banana",
                                          description="Product category for friend synthetic model")


class MonitorRequest(BaseModel):
    product:        str           = Field(..., example="Apple")
    batch_id:       str           = Field(..., example="BATCH_001")
    temp_c:         float         = Field(..., example=2.0)
    storage_hour:   int           = Field(..., example=72)
    humidity_pct:   Optional[float] = Field(None, example=92.0)
    sensor_reading: Optional[dict]  = Field(
        None,
        description=(
            "VOC / spectral sensor readings dict for Track B banana model. "
            "Required fields: TGS20, TGS02, SGP, Temp-int, Temp-ext, "
            "Press-int, Press-ext, Humid-int, Humid-ext, SpA410..SpL940"
        )
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {
        "status":    "ok",
        "timestamp": datetime.datetime.now().isoformat(),
        "service":   "ColdSense Integration API v1.0.0",
        "note":      (
            "Non-banana synthetic model metrics are SYNTHETIC-DATA only. "
            "Banana image model is REAL but Cavendish/ambient-only. "
            "See /docs for full scope notes per endpoint."
        ),
    }


@app.post("/batch/register")
def api_register_batch(req: RegisterRequest):
    """
    Register a new product batch and obtain an expiry estimate.

    Routing:
    - Banana + photo            -> image-based expiry (REAL, narrow scope)
    - Apple/Avocado/Tomato/
      Leafy_Greens + harvest_date -> synthetic expiry (SYNTHETIC)
    - All others                -> reference lookup (LOOKUP_NOT_PREDICTED)
    """
    result = register_batch(
        product      = req.product,
        batch_id     = req.batch_id,
        photo_path   = req.photo_path,
        harvest_date = req.harvest_date,
        category     = req.category,
    )
    if result.get("status") == "error":
        # Still return 200 with error detail — caller decides severity
        return result
    return result


@app.post("/batch/monitor")
def api_monitor_batch(req: MonitorRequest):
    """
    Monitor an in-storage batch with current sensor readings.

    Returns predictions from each applicable model, tagged by source/basis.
    Models are NEVER averaged or blended.
    """
    result = monitor_batch(
        product       = req.product,
        batch_id      = req.batch_id,
        temp_c        = req.temp_c,
        storage_hour  = req.storage_hour,
        humidity_pct  = req.humidity_pct,
        sensor_reading = req.sensor_reading,
    )
    return result


@app.get("/batch/{batch_id}")
def api_get_batch(batch_id: str):
    """
    Retrieve the last known profile for a registered batch (in-memory store).
    """
    profile = get_batch_profile(batch_id)
    if profile is None:
        raise HTTPException(status_code=404, detail=f"Batch '{batch_id}' not found.")
    return profile
