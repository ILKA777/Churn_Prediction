"""L3 — API-уровень"""

import jsonschema
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client():
    try:
        from app import app
    except Exception as e:
        pytest.skip(f"app.py не импортируется: {e}")
    return TestClient(app)


@pytest.fixture
def sample_request(splits):
    row = splits["holdout"].iloc[[0]].to_dict(orient="records")[0]
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}


class TestHealth:
    def test_health_200(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json() == {"status": "ok"}


class TestPredict:
    def test_happy_path(self, client, sample_request, spec):
        r = client.post("/v1/predict", json=sample_request)
        assert r.status_code == 200, r.text
        jsonschema.validate(r.json(), spec["components"]["schemas"]["PredictionResponse"])

    def test_missing_field_422(self, client, sample_request):
        req = dict(sample_request); req.pop("tenure")
        assert client.post("/v1/predict", json=req).status_code == 422

    def test_bad_enum_422(self, client, sample_request):
        assert client.post("/v1/predict", json={**sample_request, "Contract": "Weekly"}).status_code == 422

    def test_negative_charge_422(self, client, sample_request):
        assert client.post("/v1/predict", json={**sample_request, "TotalCharges": -1}).status_code == 422

    def test_extra_field_422(self, client, sample_request):
        assert client.post("/v1/predict", json={**sample_request, "foo": 1}).status_code == 422

    def test_empty_body_422(self, client):
        assert client.post("/v1/predict", json={}).status_code == 422

    def test_customer_id_optional(self, client, sample_request):
        assert client.post("/v1/predict", json=sample_request).status_code == 200

    def test_customer_id_does_not_change_prediction(self, client, sample_request):
        r1 = client.post("/v1/predict", json={**sample_request, "customer_id": "a"}).json()
        r2 = client.post("/v1/predict", json={**sample_request, "customer_id": "b"}).json()
        assert r1["churn_probability"] == r2["churn_probability"]

    def test_model_version_present(self, client, sample_request):
        r = client.post("/v1/predict", json=sample_request).json()
        assert isinstance(r["model_version"], str) and r["model_version"]