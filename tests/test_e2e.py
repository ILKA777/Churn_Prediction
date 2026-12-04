"""L4 — сквозные."""

import json

import jsonschema

from churn_utils import risk_level


def test_full_row_through_pipeline(model, spec, splits):
    p = float(model.predict_proba(splits["holdout"].iloc[[0]])[0, 1])
    resp = {
        "churn_probability": p,
        "risk_level": risk_level(p),
        "model_version": "churn-gb-1.0.0",
    }
    jsonschema.validate(resp, spec["components"]["schemas"]["PredictionResponse"])


def test_field_order_independent(model, splits):
    row = splits["holdout"].iloc[[0]]
    p1 = model.predict_proba(row)[0, 1]
    p2 = model.predict_proba(row[list(reversed(row.columns))])[0, 1]
    assert abs(p1 - p2) < 1e-9


def test_cyrillic_customer_id_json_roundtrip(splits):
    row = splits["holdout"].iloc[[0]].to_dict(orient="records")[0]
    req = {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}
    req["customer_id"] = "клиент-001"
    assert json.loads(json.dumps(req, ensure_ascii=False))["customer_id"] == "клиент-001"