"""Загрузка pipeline и один прогноз. Модель читается с диска один раз."""

import json
import os
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FEATURE_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]


def risk_level(probability: float) -> str:
    """Границы части 1: low < 0.30 <= medium < 0.60 <= high."""
    if probability < 0.30:
        return "low"
    if probability < 0.60:
        return "medium"
    return "high"


class Predictor:
    def __init__(self) -> None:
        self.pipeline = None
        self.metadata: dict = {}

    @property
    def loaded(self) -> bool:
        return self.pipeline is not None

    def load(self) -> None:
        model_path = Path(os.getenv("MODEL_PATH", ROOT / "artifacts" / "churn_pipeline.joblib"))
        meta_path = Path(os.getenv("METADATA_PATH", ROOT / "artifacts" / "model_metadata.json"))
        if not model_path.exists():
            raise FileNotFoundError(
                f"Нет файла модели {model_path}. Сначала: python scripts/train_model.py"
            )
        self.pipeline = joblib.load(model_path)
        self.metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    def predict_proba(self, features: dict) -> float:
        row = pd.DataFrame([{name: features[name] for name in FEATURE_COLUMNS}])
        return float(self.pipeline.predict_proba(row)[0, 1])

    def is_extrapolation(self, features: dict) -> bool:
        """Признак вне диапазона train. Контракт такой запрос пропускает (W7/W8)."""
        ranges = self.metadata.get("training_ranges") or {}
        for name in ("tenure", "MonthlyCharges", "TotalCharges"):
            bounds = ranges.get(name)
            if not bounds:
                continue
            value = float(features[name])
            if value < bounds["min"] or value > bounds["max"]:
                return True
        return False


predictor = Predictor()
