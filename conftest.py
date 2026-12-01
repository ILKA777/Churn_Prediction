"""Фикстуры для тестов модели Части 2 (GradientBoosting).

Модель загружается из artifacts/churn_pipeline.joblib.
Если артефакта нет, все тесты, требующие модель, скипаются с подсказкой.
"""

import os
from pathlib import Path

import joblib
import pandas as pd
import pytest
import yaml
from sklearn.model_selection import train_test_split

SEED = 42
FILE = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
ROOT = Path(__file__).parent
ARTIFACTS = ROOT / "artifacts"

FEATURE_COLUMNS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
    "PaymentMethod", "MonthlyCharges", "TotalCharges",
]

NUMERIC_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [c for c in FEATURE_COLUMNS if c not in NUMERIC_FEATURES]


def _find_data():
    for p in [FILE, f"/content/{FILE}", f"data/{FILE}", ROOT / FILE]:
        if os.path.exists(p):
            return p
    return None


@pytest.fixture(scope="session")
def raw_df():
    p = _find_data()
    if p is None:
        pytest.skip(f"{FILE} не найден")
    return pd.read_csv(p)


@pytest.fixture(scope="session")
def prepared(raw_df):
    df = raw_df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    # Правило ноутбука Части 2: fillna(0) только при tenure=0
    df.loc[df["TotalCharges"].isna() & df["tenure"].eq(0), "TotalCharges"] = 0.0
    X = df[FEATURE_COLUMNS].copy()
    y = df["Churn"].map({"No": 0, "Yes": 1}).astype(int)
    return df, X, y


@pytest.fixture(scope="session")
def splits(prepared):
    """Разбиение 60/20/20 как в ноутбуке Части 2 (SEED=42)."""
    _, X, y = prepared
    dev_idx, holdout_idx = train_test_split(
        X.index.to_numpy(), test_size=0.20, stratify=y, random_state=SEED,
    )
    train_idx, val_idx = train_test_split(
        dev_idx, test_size=0.25, stratify=y.loc[dev_idx], random_state=SEED,
    )
    return {
        "train": X.loc[train_idx], "val": X.loc[val_idx], "holdout": X.loc[holdout_idx],
        "y_train": y.loc[train_idx], "y_val": y.loc[val_idx], "y_holdout": y.loc[holdout_idx],
    }


@pytest.fixture(scope="session")
def model():
    p = ARTIFACTS / "churn_pipeline.joblib"
    if not p.exists():
        pytest.skip("artifacts/churn_pipeline.joblib отсутствует — запустите scripts/train_and_save.py")
    return joblib.load(p)


@pytest.fixture(scope="session")
def proba(model, splits):
    return model.predict_proba(splits["holdout"])[:, 1]


@pytest.fixture(scope="session")
def schema():
    p = ROOT / "feature_schema.csv"
    if not p.exists():
        pytest.skip("feature_schema.csv не найден")
    return pd.read_csv(p)


@pytest.fixture(scope="session")
def spec():
    p = ROOT / "openapi.yaml"
    if not p.exists():
        pytest.skip("openapi.yaml не найден")
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


@pytest.fixture
def report_dir():
    d = ROOT / "reports"
    d.mkdir(exist_ok=True)
    return d