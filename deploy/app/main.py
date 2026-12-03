"""FastAPI-сервис прогноза оттока.

Эндпоинты:
- POST /v1/predict — контракт части 1
- GET  /health — живость из того же контракта
- GET  /healthcheck — готовность: модель и база логов
- GET  /v1/model/info — метаданные модели (MINOR 1.1.0)
- GET  /metrics — счётчики для дашборда
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.predictor import predictor, risk_level
from app.schemas import (
    CustomerFeatures,
    ErrorBody,
    Health,
    Healthcheck,
    MetricsResponse,
    ModelInfo,
    PredictionResponse,
)
from app.telemetry import LoggingMiddleware, configure_logging, log_store, metrics

configure_logging()
logger = logging.getLogger("churn-service")
API_VERSION = "1.1.0"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    predictor.load()
    log_store.start()
    logger.info(
        '{"event": "startup", "model_version": "%s", "database": "%s"}'
        % (predictor.metadata.get("model_version"), log_store.mode)
    )
    yield
    log_store.stop()


app = FastAPI(
    title="Churn Prediction API",
    version=API_VERSION,
    description=(
        "Вероятность ухода клиента телеком-оператора и группа риска. "
        "Контракт 1.0.0 сохранён: POST /v1/predict и GET /health. "
        "Версия 1.1.0 добавляет /healthcheck, /v1/model/info и /metrics. "
        "Цель SLA: p95 < 200 мс."
    ),
    lifespan=lifespan,
)
app.add_middleware(LoggingMiddleware)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
    """Контракт ждёт detail строкой, а не списком ошибок FastAPI."""
    parts = []
    for error in exc.errors():
        location = ".".join(str(item) for item in error.get("loc", []) if item != "body")
        message = error.get("msg", "invalid value")
        parts.append(f"{location}: {message}" if location else message)
    return JSONResponse(status_code=422, content={"detail": "; ".join(parts)})


@app.get("/health", response_model=Health, tags=["service"])
def health() -> Health:
    if not predictor.loaded:
        raise HTTPException(status_code=503, detail="model not loaded")
    return Health(status="ok")


@app.get("/healthcheck", response_model=Healthcheck, tags=["service"])
def healthcheck() -> Healthcheck:
    if not predictor.loaded:
        raise HTTPException(status_code=503, detail="model not loaded")
    database = log_store.mode
    status = "degraded" if database == "down" else "ok"
    return Healthcheck(
        status=status,
        model_loaded=True,
        model_version=predictor.metadata.get("model_version"),
        database=database,
    )


@app.get("/v1/model/info", response_model=ModelInfo, tags=["service"])
def model_info() -> ModelInfo:
    if not predictor.loaded:
        raise HTTPException(status_code=503, detail="model not loaded")
    meta = predictor.metadata
    return ModelInfo(
        model_version=meta["model_version"],
        api_version=API_VERSION,
        classifier=meta["classifier"],
        n_features=meta["n_features"],
        classification_threshold=meta["classification_threshold"],
        risk_thresholds=meta["risk_thresholds"],
        holdout_metrics=meta["holdout_metrics"],
        training_ranges=meta["training_ranges"],
        baseline_input_shares=meta["baseline_input_shares"],
        known_weaknesses=meta["known_weaknesses"],
    )


@app.get("/metrics", response_model=MetricsResponse, tags=["monitoring"])
def get_metrics() -> MetricsResponse:
    return MetricsResponse(**metrics.snapshot(predictor.metadata))


@app.post(
    "/v1/predict",
    response_model=PredictionResponse,
    responses={422: {"model": ErrorBody}, 503: {"model": ErrorBody}, 500: {"model": ErrorBody}},
    tags=["predict"],
)
def predict(body: CustomerFeatures, request: Request) -> PredictionResponse:
    if not predictor.loaded:
        raise HTTPException(status_code=503, detail="model not loaded")
    features = body.model_dump()
    customer_id = features.pop("customer_id", None) or ""
    try:
        probability = predictor.predict_proba(features)
    except Exception as exc:
        logger.exception("сбой прогноза")
        raise HTTPException(status_code=500, detail="prediction failed") from exc
    level = risk_level(probability)
    prediction = {
        "customer_id": customer_id,
        "churn_probability": round(probability, 6),
        "risk_level": level,
        "model_version": predictor.metadata.get("model_version", ""),
        "contract": features["Contract"],
        "internet_service": features["InternetService"],
        "senior_citizen": features["SeniorCitizen"],
        "payment_method": features["PaymentMethod"],
        "extrapolation": predictor.is_extrapolation(features),
    }
    request.state.prediction = prediction
    metrics.record_prediction(prediction)
    return PredictionResponse(
        customer_id=customer_id,
        churn_probability=prediction["churn_probability"],
        risk_level=level,
        model_version=prediction["model_version"],
    )
