from contextlib import asynccontextmanager
from enum import Enum
from pathlib import Path
import time

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field, field_validator


MODEL_PATH = (
    Path(__file__).resolve().parents[2]
    / "models"
    / "movie_sentiment_pipeline.joblib"
)

REQUEST_COUNT = Counter(
    "classify_requests_total",
    "Total number of classification requests",
    ["label", "status"],
)
REQUEST_LATENCY = Histogram(
    "classify_latency_seconds",
    "Classification request duration in seconds",
)
ERROR_COUNT = Counter(
    "classify_errors_total",
    "Total number of classification errors",
)
MODEL_LOADED = Gauge(
    "model_loaded",
    "Whether the sentiment model is loaded",
)


class SentimentLabel(str, Enum):
    NEGATIVE = "NEGATIVE"
    NEUTRAL = "NEUTRAL"
    POSITIVE = "POSITIVE"


class ClassifyRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10_000)

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Отзыв не должен быть пустым")
        return value


class ClassifyResponse(BaseModel):
    label: SentimentLabel


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = None
    try:
        app.state.model = joblib.load(MODEL_PATH)
        MODEL_LOADED.set(1)
    except Exception:
        MODEL_LOADED.set(0)
    yield


app = FastAPI(
    title="Классификация тональности отзывов о фильмах",
    version="0.1.0",
    lifespan=lifespan,
)


@app.post("/v1/classify", response_model=ClassifyResponse)
async def classify(request: ClassifyRequest) -> ClassifyResponse:
    started_at = time.perf_counter()

    if app.state.model is None:
        ERROR_COUNT.inc()
        REQUEST_COUNT.labels(label="unknown", status="error").inc()
        raise HTTPException(status_code=503, detail="Модель не загружена")

    try:
        prediction = int(app.state.model.predict([request.text])[0])
        labels = {
            0: SentimentLabel.NEGATIVE,
            1: SentimentLabel.NEUTRAL,
            2: SentimentLabel.POSITIVE,
        }
        label = labels[prediction]
        REQUEST_COUNT.labels(label=label.value, status="success").inc()
        return ClassifyResponse(label=label)
    except Exception as error:
        ERROR_COUNT.inc()
        REQUEST_COUNT.labels(label="unknown", status="error").inc()
        raise HTTPException(status_code=500, detail="Ошибка классификации") from error
    finally:
        REQUEST_LATENCY.observe(time.perf_counter() - started_at)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    loaded = app.state.model is not None
    return HealthResponse(
        status="ok" if loaded else "unavailable",
        model_loaded=loaded,
    )


@app.get("/metrics", response_class=PlainTextResponse)
async def metrics() -> PlainTextResponse:
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)
