import io
import datetime
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, validator
from PIL import Image
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline.inference import ExpiryInferencePipeline, COMMODITY_PROFILES

MODELS_DIR = Path(__file__).resolve().parents[1] / 'models'
app = FastAPI(title='Expiry AI', version='1.0.0', docs_url='/docs', redoc_url='/redoc')
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['*'], allow_headers=['*'])
pipeline = None
startup_error = None

@app.on_event('startup')
async def load_pipeline():
    global pipeline, startup_error
    try:
        pipeline = ExpiryInferencePipeline(models_dir=str(MODELS_DIR), device='cpu')
    except Exception as exc:
        startup_error = str(exc)

class PredictRequest(BaseModel):
    product_name: Optional[str] = None
    category: str
    harvest_date: Optional[str] = None
    manufacturing_date: Optional[str] = None
    verified_expiry: Optional[str] = None
    supplier: Optional[str] = None
    storage_temperature: Optional[float] = None
    humidity: Optional[float] = None
    @validator('category')
    def norm(cls, v): return v.lower().strip()

class ExpiryWindowSchema(BaseModel):
    start: str
    end: str

class PredictResponse(BaseModel):
    product: str
    visual_condition: str
    visual_confidence: float
    estimated_remaining_days: float
    expiry_window: ExpiryWindowSchema
    sellable: bool
    sellability_confidence: float
    model_version: str
    source: Optional[str] = None
    note: Optional[str] = None

def _req():
    if pipeline is None: raise HTTPException(503, startup_error or 'not loaded')

def _inv(p, img=None):
    if img: p['photo'] = img
    r = pipeline.predict(p, current_date=datetime.date.today())
    if r.get('status') == 'FAILED': raise HTTPException(422, r.get('message'))
    return r

@app.get('/health', tags=['System'])
def health():
    if pipeline is None: return JSONResponse(503, {'status':'unhealthy','error':startup_error})
    return {'status':'healthy','model_version':pipeline.model_version}

@app.get('/info', tags=['System'])
def info():
    _req()
    return {'model_version':pipeline.model_version,'supported_categories':list(COMMODITY_PROFILES.keys()),'visual_extractor_active':pipeline.vision_extractor is not None}

@app.post('/predict', response_model=PredictResponse, tags=['Prediction'])
def predict_json(req: PredictRequest):
    _req()
    try: return _inv(req.dict(exclude_none=False))
    except HTTPException: raise
    except Exception as e: raise HTTPException(500, str(e))

@app.post('/predict/with-photo', response_model=PredictResponse, tags=['Prediction'])
async def predict_photo(category: str=Form(...), harvest_date: Optional[str]=Form(None), manufacturing_date: Optional[str]=Form(None), verified_expiry: Optional[str]=Form(None), product_name: Optional[str]=Form(None), supplier: Optional[str]=Form(None), storage_temperature: Optional[float]=Form(None), humidity: Optional[float]=Form(None), photo: Optional[UploadFile]=File(None)):
    _req()
    img = None
    if photo and photo.filename:
        try: img = Image.open(io.BytesIO(await photo.read())).convert('RGB')
        except Exception as e: raise HTTPException(400, str(e))
    try: return _inv({'category':category,'product_name':product_name,'harvest_date':harvest_date,'manufacturing_date':manufacturing_date,'verified_expiry':verified_expiry,'supplier':supplier,'storage_temperature':storage_temperature,'humidity':humidity}, img)
    except HTTPException: raise
    except Exception as e: raise HTTPException(500, str(e))

if __name__ == '__main__':
    import uvicorn
    uvicorn.run('api.main:app', host='0.0.0.0', port=8000, reload=False)
