"""Схемы запроса и ответа. Совпадают с контрактом части 1, версия API 1.1.0."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class CustomerFeatures(BaseModel):
    """Вход модели. customer_id в расчёт не входит."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "customer_id": "7590-VHVEG",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 1,
                "PhoneService": "No",
                "MultipleLines": "No phone service",
                "InternetService": "DSL",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 29.85,
                "TotalCharges": 29.85,
            }
        },
    )

    customer_id: str | None = Field(
        default=None,
        description="Необязательный ID для трассировки; в модель не передаётся",
    )
    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1] = Field(description="1 — пенсионер")
    Partner: Literal["No", "Yes"]
    Dependents: Literal["No", "Yes"]
    tenure: int = Field(ge=0, le=100, description="Месяцев обслуживания. В обучении было 0..72")
    PhoneService: Literal["No", "Yes"]
    MultipleLines: Literal["No", "No phone service", "Yes"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["No", "No internet service", "Yes"]
    OnlineBackup: Literal["No", "No internet service", "Yes"]
    DeviceProtection: Literal["No", "No internet service", "Yes"]
    TechSupport: Literal["No", "No internet service", "Yes"]
    StreamingTV: Literal["No", "No internet service", "Yes"]
    StreamingMovies: Literal["No", "No internet service", "Yes"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["No", "Yes"]
    PaymentMethod: Literal[
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ]
    MonthlyCharges: float = Field(ge=0, description="Ежемесячный платёж")
    TotalCharges: float = Field(ge=0, description="Накопленный платёж; 0 при tenure = 0")


class PredictionResponse(BaseModel):
    customer_id: str = ""
    churn_probability: float = Field(ge=0, le=1)
    risk_level: Literal["low", "medium", "high"]
    model_version: str


class ErrorBody(BaseModel):
    detail: str


class Health(BaseModel):
    status: Literal["ok"]


class Healthcheck(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str | None = None
    database: Literal["up", "down", "disabled"]


class ModelInfo(BaseModel):
    model_version: str
    api_version: str
    classifier: str
    n_features: int
    classification_threshold: float
    risk_thresholds: dict[str, float]
    holdout_metrics: dict[str, float]
    training_ranges: dict[str, dict[str, float]]
    baseline_input_shares: dict[str, dict[str, float]]
    known_weaknesses: list[str]


class MetricsResponse(BaseModel):
    total_requests: int
    total_errors: int
    error_rate: float
    avg_latency_ms: float
    p95_latency_ms: float
    predict_requests: int
    extrapolation_rate: float
    log_write_errors: int
    risk_share: dict[str, float]
    senior_high_rate: float | None
    contract_month_to_month_share: float | None
    baseline_contract_month_to_month_share: float | None
    baseline_senior_high_rate: float | None
    baseline_high_share: float | None
