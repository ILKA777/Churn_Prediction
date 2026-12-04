"""Обучает GradientBoosting так же, как часть 2, и сохраняет артефакт сервиса.

Запуск из папки deploy:
    python scripts/train_model.py
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
MODEL_VERSION = "churn-gb-1.0.0"
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
ARTIFACTS = ROOT / "artifacts"

FEATURE_COLUMNS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
    "PaymentMethod", "MonthlyCharges", "TotalCharges",
]
NUMERIC_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [column for column in FEATURE_COLUMNS if column not in NUMERIC_FEATURES]


def _share(series: pd.Series) -> dict[str, float]:
    counts = series.astype(str).value_counts(normalize=True)
    return {str(key): round(float(value), 6) for key, value in counts.items()}


def _at_threshold(y_true, probabilities, threshold: float) -> dict[str, float]:
    labels = (probabilities >= threshold).astype(int)
    return {
        "precision": float(precision_score(y_true, labels, zero_division=0)),
        "recall": float(recall_score(y_true, labels, zero_division=0)),
        "f1": float(f1_score(y_true, labels, zero_division=0)),
    }


def main() -> None:
    df = pd.read_csv(DATA)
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

    def probabilities(index) -> np.ndarray:
        return pipeline.predict_proba(X.loc[index])[:, 1]

    val_p = probabilities(val_idx)
    holdout_p = probabilities(holdout_idx)
    y_val = y.loc[val_idx]
    y_holdout = y.loc[holdout_idx]
    holdout_at_050 = _at_threshold(y_holdout, holdout_p, 0.50)
    holdout_at_030 = _at_threshold(y_holdout, holdout_p, 0.30)
    holdout_at_060 = _at_threshold(y_holdout, holdout_p, 0.60)

    train_frame = X.loc[train_idx]
    senior_holdout = X.loc[holdout_idx, "SeniorCitizen"].eq(1)
    senior_high = float((holdout_p[senior_holdout.to_numpy()] >= 0.60).mean()) if senior_holdout.any() else 0.0

    metadata = {
        "model_version": MODEL_VERSION,
        "api_version": "1.1.0",
        "classifier": "GradientBoostingClassifier",
        "classifier_parameters": {
            "n_estimators": 200,
            "learning_rate": 0.05,
            "max_depth": 2,
            "random_state": SEED,
        },
        "n_features": len(FEATURE_COLUMNS),
        "features": FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "target_mapping": {"No": 0, "Yes": 1},
        "positive_class": 1,
        "classification_threshold": 0.50,
        "risk_thresholds": {"medium_min": 0.30, "high_min": 0.60},
        "selection_metric": "average_precision",
        "sklearn_version": sklearn_version,
        "trained_on": "train_only",
        "split_seed": SEED,
        "split_sizes": {
            "train": int(len(train_idx)),
            "validation": int(len(val_idx)),
            "holdout": int(len(holdout_idx)),
        },
        "validation_metrics": {
            "AP": float(average_precision_score(y_val, val_p)),
            "ROC_AUC": float(roc_auc_score(y_val, val_p)),
            **{f"{key}_at_0_50": value for key, value in _at_threshold(y_val, val_p, 0.50).items()},
        },
        "holdout_metrics": {
            "clients": int(len(holdout_idx)),
            "AP": float(average_precision_score(y_holdout, holdout_p)),
            "ROC_AUC": float(roc_auc_score(y_holdout, holdout_p)),
            "precision_at_0_50": holdout_at_050["precision"],
            "recall_at_0_50": holdout_at_050["recall"],
            "f1_at_0_50": holdout_at_050["f1"],
            "recall_at_0_30": holdout_at_030["recall"],
            "precision_at_0_30": holdout_at_030["precision"],
            "precision_at_0_60": holdout_at_060["precision"],
            "recall_at_0_60": holdout_at_060["recall"],
            "share_low": float((holdout_p < 0.30).mean()),
            "share_medium": float(((holdout_p >= 0.30) & (holdout_p < 0.60)).mean()),
            "share_high": float((holdout_p >= 0.60).mean()),
        },
        "training_ranges": {
            "tenure": {"min": float(train_frame["tenure"].min()), "max": float(train_frame["tenure"].max())},
            "MonthlyCharges": {
                "min": float(train_frame["MonthlyCharges"].min()),
                "max": float(train_frame["MonthlyCharges"].max()),
            },
            "TotalCharges": {
                "min": float(train_frame["TotalCharges"].min()),
                "max": float(train_frame["TotalCharges"].max()),
            },
        },
        "baseline_input_shares": {
            "Contract": _share(train_frame["Contract"]),
            "InternetService": _share(train_frame["InternetService"]),
            "SeniorCitizen": _share(train_frame["SeniorCitizen"]),
            "PaymentMethod": _share(train_frame["PaymentMethod"]),
        },
        "baseline_senior_high_rate": round(senior_high, 6),
        "known_weaknesses": [
            "Recall на Two year при пороге 0.30 близок к нулю: лояльный сегмент не попадает в обзвон.",
            "У SeniorCitizen ниже ROC-AUC и выше доля high: пенсионерам чаще назначают звонок.",
            "Контракт API пускает tenure до 100 и платежи без верхней границы, а scaler видел tenure 0..72.",
            "Метки оттока приходят с задержкой до месяца, на canary recall в ту же минуту не виден.",
        ],
    }

    ARTIFACTS.mkdir(exist_ok=True)
    joblib.dump(pipeline, ARTIFACTS / "churn_pipeline.joblib")
    (ARTIFACTS / "model_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        "saved": str(ARTIFACTS / "churn_pipeline.joblib"),
        "holdout_metrics": metadata["holdout_metrics"],
        "baseline_input_shares": metadata["baseline_input_shares"],
        "baseline_senior_high_rate": metadata["baseline_senior_high_rate"],
        "training_ranges": metadata["training_ranges"],
        "sklearn_version": sklearn_version,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
