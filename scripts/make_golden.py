"""Генерирует golden set: 50 строк из holdout + вероятности текущей модели."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
FILE = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"
FIXTURES = ROOT / "tests" / "fixtures"

FEATURE_COLUMNS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
    "PaymentMethod", "MonthlyCharges", "TotalCharges",
]


def main():
    p = ARTIFACTS / "churn_pipeline.joblib"
    if not p.exists():
        raise SystemExit("Сначала запустите scripts/train_and_save.py")

    model = joblib.load(p)
    df = pd.read_csv(ROOT / FILE)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df.loc[df["TotalCharges"].isna() & df["tenure"].eq(0), "TotalCharges"] = 0.0

    X = df[FEATURE_COLUMNS].copy()
    y = df["Churn"].map({"No": 0, "Yes": 1}).astype(int)

    _, holdout_idx = train_test_split(
        X.index.to_numpy(), test_size=0.20, stratify=y, random_state=SEED,
    )
    X_holdout = X.loc[holdout_idx].reset_index(drop=True)

    sample = X_holdout.sample(50, random_state=SEED)
    probs = model.predict_proba(sample)[:, 1]

    items = [
        {"row_index": int(i), "probability": float(p)}
        for i, p in zip(sample.index.tolist(), probs)
    ]

    FIXTURES.mkdir(parents=True, exist_ok=True)
    (FIXTURES / "golden.json").write_text(
        json.dumps(
            {"n": 50, "model_version": "churn-gb-1.0.0", "items": items},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"wrote {FIXTURES / 'golden.json'} ({len(items)} items)")


if __name__ == "__main__":
    main()