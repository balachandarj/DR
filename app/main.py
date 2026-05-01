"""
FastAPI application for DR severity prediction.
Run from project root: python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.predictor import DRPredictor
from app.schemas import PredictionResponse

MAX_UPLOAD_BYTES = 10 * 1024 * 1024   # 10 MB


@asynccontextmanager
async def lifespan(app: FastAPI):
    DRPredictor.load()   # warm up model at startup
    yield


app = FastAPI(
    title="DR Severity Classifier",
    description="Diabetic Retinopathy severity classification using DenseNet201",
    version="1.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory="app/static"), name="static")


@app.get("/", include_in_schema=False)
async def serve_frontend():
    return FileResponse("app/static/index.html")


@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": DRPredictor._model is not None}


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    contents = await file.read()
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 10 MB limit.")

    try:
        result = DRPredictor.predict(contents)
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {e}")

    return result
