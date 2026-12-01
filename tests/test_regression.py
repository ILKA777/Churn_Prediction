"""L7 — golden set и целостность артефактов."""

import json
from pathlib import Path

import pytest

from churn_utils import MODEL_VERSION

GOLDEN = Path(__file__).parent / "fixtures" / "golden.json"


@pytest.mark.skipif(not GOLDEN.exists(), reason="golden.json отсутствует — запустите scripts/make_golden.py")
def test_golden_predictions(model, splits):
    data = json.loads(GOLDEN.read_text(encoding="utf-8"))
    X_holdout = splits["holdout"].reset_index(drop=True)
    for item in data["items"]:
        p = float(model.predict_proba(X_holdout.iloc[[item["row_index"]]])[0, 1])
        assert abs(p - item["probability"]) < 1e-6, \
            f"row {item['row_index']}: got {p}, expected {item['probability']}"


@pytest.mark.skipif(not GOLDEN.exists(), reason="golden.json отсутствует")
def test_golden_metadata_version():
    data = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert data["model_version"] == MODEL_VERSION
    assert data["n"] == 50
    assert len(data["items"]) == 50


def test_openapi_validates(spec):
    from openapi_spec_validator import validate
    validate(spec)


def test_schema_features_match(schema):
    from conftest import FEATURE_COLUMNS
    assert set(schema["feature"]) == set(FEATURE_COLUMNS)