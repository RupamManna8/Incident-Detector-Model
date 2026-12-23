import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
import hashlib
import secrets
from fastapi.responses import JSONResponse

# Allow `python src/api.py` to resolve this repository's `src` package before
# same-named packages that may exist elsewhere on the machine.
if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import CLASSES, DEFAULT_MODEL_PATH
from src.inference.predictor import load_model, predict_log


class LogRequest(BaseModel):
    service: str = Field(min_length=1)
    environment: str = Field(min_length=1)
    log_level: str = Field(min_length=1)
    message: str = Field(min_length=1)
    status_code: int | None = Field(default=None, ge=100, le=599)
    dependency: str | None = None


class PredictionResponse(BaseModel):
    risk_level: str
    risk_score: float
    confidence: float
    predicted_class_probability: float
    probabilities: dict[str, float]


def model_path() -> str:
    return os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH))


@asynccontextmanager
async def lifespan(_: FastAPI):
    if restricted:
        if len(os.getenv("DETECTOR_SERVICE_TOKEN", "")) < 32:
            raise RuntimeError("Detector service identity is required")
        if hashlib.sha256(Path(model_path()).read_bytes()).hexdigest() != "3a6cbf9fac1597a77c14c1e41ab9e1d39d0a177f8a9c262bf9be051be513cc9b":
            raise RuntimeError("Detector model does not match the release")
    if Path(model_path()).exists():
        load_model(model_path())
    yield


restricted = os.getenv("NODE_ENV") in {"production", "staging"}
app = FastAPI(title="Log Risk Detector API", version="0.1.0", lifespan=lifespan)


@app.middleware("http")
async def service_identity(request, call_next):
    if restricted:
        expected = "Bearer " + os.environ["DETECTOR_SERVICE_TOKEN"]
        if not secrets.compare_digest(request.headers.get("authorization", "").encode(), expected.encode()):
            return JSONResponse({"error": "Unauthorized"}, status_code=401)
    return await call_next(request)


@app.get("/health")
def health():
    path = Path(model_path())
    return {"status": "ok" if path.exists() else "degraded", "model_loaded": path.exists(), "model_path": str(path), "classes": list(CLASSES)}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: LogRequest):
    if not Path(model_path()).exists():
        raise HTTPException(status_code=503, detail="Model artifact not found. Train the model first.")
    prediction = predict_log(**request.model_dump(), model_path=model_path())
    return prediction.__dict__


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.getenv("API_HOST", "0.0.0.0"), port=int(os.getenv("API_PORT", "8000")))
