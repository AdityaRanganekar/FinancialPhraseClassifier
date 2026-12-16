from contextlib import asynccontextmanager
import hmac
import os
import subprocess
import sys
import threading

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
import uvicorn

from src.logger.logger import logger
from src.pipeline.prediction import PredictionPipeline

MODEL_DIR = os.path.join("artifacts", "model_trainer", "finbert-model")
DEFAULT_ALLOWED_ORIGINS = "http://localhost:8000,http://localhost:5173"
_pipeline_lock = threading.Lock()


def _parse_allowed_origins() -> list[str]:
    raw = os.environ.get("ALLOWED_ORIGINS", DEFAULT_ALLOWED_ORIGINS)
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI):
    fastapi_app.state.predictor = None
    if os.path.isdir(MODEL_DIR):
        try:
            fastapi_app.state.predictor = PredictionPipeline(MODEL_DIR)
            logger.info("Preloaded FinBERT prediction pipeline from %s", MODEL_DIR)
        except Exception:
            logger.exception("Failed to preload model artifact from %s", MODEL_DIR)
    else:
        logger.warning("Model artifact directory not found at %s; /predict will return 503.", MODEL_DIR)
    try:
        yield
    finally:
        fastapi_app.state.predictor = None


app = FastAPI(
    title="Financial Sentiment API",
    description="Fine-tuned ProsusAI/finbert 3-class financial sentiment classification (bearish, bullish, neutral)",
    version="1.0",
    lifespan=lifespan,
)

allowed_origins = _parse_allowed_origins()
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials="*" not in allowed_origins,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


class TextInput(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)

    @field_validator("text")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be empty or whitespace-only")
        return value


def _verify_train_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> None:
    expected_key = os.environ.get("TRAIN_API_KEY", "")
    if expected_key:
        if not x_api_key or not hmac.compare_digest(x_api_key, expected_key):
            raise HTTPException(status_code=401, detail="Invalid or missing API key.")


def _run_pipeline_and_reload(target_app: FastAPI) -> None:
    if not _pipeline_lock.acquire(blocking=False):
        logger.warning("Background pipeline execution skipped; another run is already in progress.")
        return
    try:
        logger.info("Starting background training/evaluation pipeline.")
        subprocess.run([sys.executable, "main.py"], check=True)
        if os.path.isdir(MODEL_DIR):
            target_app.state.predictor = PredictionPipeline(MODEL_DIR)
            logger.info("Reloaded FinBERT prediction pipeline after background run.")
    except Exception:
        logger.exception("Background pipeline execution failed.")
    finally:
        _pipeline_lock.release()


@app.get("/", tags=["General"])
def index():
    return {"message": "Financial Sentiment API is running. Visit /docs for the Swagger UI."}


@app.get("/health", tags=["General"])
def health_check(request: Request):
    predictor = getattr(request.app.state, "predictor", None)
    return {"status": "ok", "model_loaded": predictor is not None}


@app.post("/train", tags=["Training Pipeline"])
def trigger_training(
    background_tasks: BackgroundTasks,
    request: Request,
    _: None = Depends(_verify_train_api_key),
):
    background_tasks.add_task(_run_pipeline_and_reload, request.app)
    return {"message": "Pipeline execution scheduled in the background."}


@app.post("/predict", tags=["Prediction Pipeline"])
def predict_sentiment(input_data: TextInput, request: Request):
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model artifact is not loaded.")

    try:
        result = predictor.predict(input_data.text)
        return {
            "text": input_data.text,
            "sentiment": result["label"],
            "confidence": round(float(result["score"]), 4),
        }
    except Exception:
        logger.exception("Sentiment prediction failed.")
        raise HTTPException(
            status_code=500,
            detail="An internal sentiment prediction error occurred.",
        )


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
