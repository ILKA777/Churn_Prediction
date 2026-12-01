"""Проверки артефактов Части 2: metadata, split, эксперименты."""

import json
from pathlib import Path

import pandas as pd
import pytest

ARTIFACTS = Path(__file__).parent.parent / "artifacts"


def _metadata():
    p = ARTIFACTS / "model_metadata.json"
    if not p.exists():
        pytest.skip("model_metadata.json не найден — запустите scripts/train_and_save.py")
    return json.loads(p.read_text(encoding="utf-8"))


def test_model_version():
    assert _metadata()["model_version"] == "churn-gb-1.0.0"


def test_classifier_is_gradient_boosting():
    assert _metadata()["classifier"] == "GradientBoostingClassifier"


def test_trained_on_train_only():
    assert _metadata()["trained_on"] == "train_only"


def test_risk_thresholds_match_utils():
    from churn_utils import HIGH_MIN, LOW_MAX
    th = _metadata()["risk_thresholds"]
    assert th == {"medium_min": LOW_MAX, "high_min": HIGH_MIN}
    assert _metadata()["risk_thresholds_optimized"] is False


def test_no_calibration_performed():
    assert _metadata()["probability_calibration_performed"] is False


def test_split_sizes():
    sizes = _metadata()["split_sizes"]
    assert sizes["train"] == 4225
    assert sizes["validation"] == 1409
    assert sizes["holdout"] == 1409
    assert sum(sizes.values()) == 7043


def test_split_manifest_no_overlap():
    p = ARTIFACTS / "split_manifest.csv"
    if not p.exists():
        pytest.skip("split_manifest.csv не найден")
    manifest = pd.read_csv(p)
    by_split = manifest.groupby("split")["row_index"].apply(set).to_dict()
    assert by_split["train"].isdisjoint(by_split["validation"])
    assert by_split["train"].isdisjoint(by_split["holdout"])
    assert by_split["validation"].isdisjoint(by_split["holdout"])
    assert sum(len(s) for s in by_split.values()) == 7043


def test_pipeline_loadable():
    import joblib
    p = ARTIFACTS / "churn_pipeline.joblib"
    if not p.exists():
        pytest.skip("churn_pipeline.joblib не найден")
    model = joblib.load(p)
    assert hasattr(model, "predict_proba")
    assert type(model.named_steps["classifier"]).__name__ == "GradientBoostingClassifier"


def test_metadata_features_match_schema(schema):
    meta = _metadata()
    assert set(meta["features"]) == set(schema["feature"])