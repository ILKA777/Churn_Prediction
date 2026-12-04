"""Проверка трёх обязательных эндпоинтов, контракта и метрик."""

import json

import pytest
from fastapi.testclient import TestClient

from app.main import app

SAMPLE = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.0,
    "TotalCharges": 1020.0,
}

@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_healthcheck_reports_model(client):
    body = client.get("/healthcheck").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"] == "churn-gb-1.0.0"
    assert body["database"] == "disabled"


def test_model_info(client):
    body = client.get("/v1/model/info").json()
    assert body["classifier"] == "GradientBoostingClassifier"
    assert body["n_features"] == 19
    assert body["api_version"] == "1.1.0"
    assert body["holdout_metrics"]["ROC_AUC"] > 0.80
    assert body["risk_thresholds"] == {"medium_min": 0.30, "high_min": 0.60}


def test_predict_matches_contract(client):
    response = client.post("/v1/predict", json=SAMPLE)
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == {"customer_id", "churn_probability", "risk_level", "model_version"}
    assert 0 <= body["churn_probability"] <= 1
    assert body["risk_level"] in {"low", "medium", "high"}
    assert body["model_version"] == "churn-gb-1.0.0"


def test_customer_id_does_not_change_score(client):
    first = client.post("/v1/predict", json={**SAMPLE, "customer_id": "a"}).json()
    second = client.post("/v1/predict", json={**SAMPLE, "customer_id": "b"}).json()
    assert first["churn_probability"] == second["churn_probability"]
    assert first["customer_id"] == "a"
    assert second["customer_id"] == "b"


def test_invalid_enum_is_422(client):
    response = client.post("/v1/predict", json={**SAMPLE, "Contract": "Weekly"})
    assert response.status_code == 422
    assert isinstance(response.json()["detail"], str)


def test_extra_field_is_422(client):
    response = client.post("/v1/predict", json={**SAMPLE, "foo": 1})
    assert response.status_code == 422


def test_metrics_count_errors(client):
    before = client.get("/metrics").json()
    client.post("/v1/predict", json={"tenure": 1})
    after = client.get("/metrics").json()
    assert after["total_requests"] > before["total_requests"]
    assert after["total_errors"] == before["total_errors"] + 1
    assert after["predict_requests"] == before["predict_requests"]
    assert 0 <= after["error_rate"] <= 1


def test_swagger_lists_required_paths(client):
    docs = client.get("/docs")
    assert docs.status_code == 200
    assert "swagger" in docs.text.lower()
    spec = client.get("/openapi.json").json()
    for path in ("/v1/predict", "/healthcheck", "/v1/model/info", "/health", "/metrics"):
        assert path in spec["paths"]
    assert spec["info"]["version"] == "1.1.0"


def test_two_year_not_riskier_than_month_to_month(client):
    month = client.post("/v1/predict", json=SAMPLE).json()["churn_probability"]
    two_year = client.post(
        "/v1/predict",
        json={**SAMPLE, "Contract": "Two year"},
    ).json()["churn_probability"]
    assert month >= two_year


def test_log_line_is_json(client, caplog):
    with caplog.at_level("INFO", logger="churn-service"):
        client.get("/health")
    payloads = []
    for message in caplog.messages:
        try:
            payloads.append(json.loads(message))
        except json.JSONDecodeError:
            continue
    assert any(item.get("path") == "/health" and item.get("status_code") == 200 for item in payloads)
