"""Обучает GradientBoosting на train (60%), сохраняет pipeline и метаданные.

Воспроизводит часть 2 ноутбука. Запускать один раз:
    python scripts/train_and_save.py
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
FILE = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_VERSION = "churn-gb-1.0.0"
ROOT = Path(__file__).resolve().parent.parent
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


def main():
    df = pd.read_csv(ROOT / FILE)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df.loc[df["TotalCharges"].isna() & df["tenure"].eq(0), "TotalCharges"] = 0.0

    X = df[FEATURE_COLUMNS].copy()
    y = df["Churn"].map({"No": 0, "Yes": 1}).astype(int)

    dev_idx, holdout_idx = train_test_split(
        X.index.to_numpy(), test_size=0.20, stratify=y, random_state=SEED,
    )
    train_idx, val_idx = train_test_split(
        dev_idx, test_size=0.25, stratify=y.loc[dev_idx], random_state=SEED,
    )

    pipeline = Pipeline([
        ("preprocessing", ColumnTransformer([
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ])),
        ("classifier", GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=2, random_state=SEED,
        )),
    ])
    pipeline.fit(X.loc[train_idx], y.loc[train_idx])

    ARTIFACTS.mkdir(exist_ok=True)
    joblib.dump(pipeline, ARTIFACTS / "churn_pipeline.joblib")

    metadata = {
        "model_version": MODEL_VERSION,
        "classifier": "GradientBoostingClassifier",
        "classifier_parameters": pipeline.named_steps["classifier"].get_params(deep=False),
        "features": FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "target_mapping": {"No": 0, "Yes": 1},
        "positive_class": 1,
        "classification_threshold": 0.50,
        "risk_thresholds": {"medium_min": 0.30, "high_min": 0.60},
        "risk_thresholds_optimized": False,
        "probability_calibration_performed": False,
        "trained_on": "train_only",
        "split_seed": SEED,
        "split_sizes": {
            "train": len(train_idx),
            "validation": len(val_idx),
            "holdout": len(holdout_idx),
        },
    }
    (ARTIFACTS / "model_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    manifest = pd.concat([
        pd.DataFrame({"row_index": idx, "customerID": df.loc[idx, "customerID"].to_numpy(), "split": name})
        for name, idx in [("train", train_idx), ("validation", val_idx), ("holdout", holdout_idx)]
    ], ignore_index=True)
    manifest.to_csv(ARTIFACTS / "split_manifest.csv", index=False, encoding="utf-8-sig")

    print(f"saved {ARTIFACTS / 'churn_pipeline.joblib'}")
    print(f"saved {ARTIFACTS / 'model_metadata.json'}")
    print(f"saved {ARTIFACTS / 'split_manifest.csv'}")
    print(f"splits: train={len(train_idx)}, val={len(val_idx)}, holdout={len(holdout_idx)}")


if __name__ == "__main__":
    main()