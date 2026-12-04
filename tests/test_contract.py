"""L3 — контракт OpenAPI."""

import jsonschema
import pytest
from openapi_spec_validator import validate as validate_spec

from churn_utils import risk_level


class TestOpenAPISpec:
    def test_spec_valid(self, spec):
        validate_spec(spec)

    def test_all_features_required(self, spec):
        from conftest import FEATURE_COLUMNS
        required = spec["components"]["schemas"]["CustomerFeatures"]["required"]
        assert set(required) == set(FEATURE_COLUMNS)

    def test_additional_properties_false(self, spec):
        assert spec["components"]["schemas"]["CustomerFeatures"]["additionalProperties"] is False

    def test_prediction_response_fields(self, spec):
        req = spec["components"]["schemas"]["PredictionResponse"]["required"]
        assert set(req) == {"churn_probability", "risk_level", "model_version"}


class TestSchemaVsSpec:
    def test_enum_values_match(self, schema, spec):
        props = spec["components"]["schemas"]["CustomerFeatures"]["properties"]
        for _, row in schema.iterrows():
            if row["type"] == "string (enum)":
                schema_vals = set(row["allowed"].split(" | "))
                spec_vals = set(props[row["feature"]]["enum"])
                assert schema_vals == spec_vals

    @pytest.mark.xfail(strict=False, reason="W7/W8: openapi.yaml мягче feature_schema.csv")
    def test_spec_range_within_schema(self, schema, spec):
        props = spec["components"]["schemas"]["CustomerFeatures"]["properties"]
        for _, row in schema.iterrows():
            f = row["feature"]
            if row["type"] not in ("integer", "number"):
                continue
            parts = row["allowed"].split("…")
            if len(parts) != 2:
                continue
            lo, hi = [p.strip() for p in parts]
            p = props.get(f, {})
            if "minimum" in p:
                assert p["minimum"] >= float(lo) - 1e-9
            if "maximum" in p:
                assert p["maximum"] <= float(hi) + 1e-9


class TestRequestValidation:
    def _sample_request(self, splits):
        row = splits["holdout"].iloc[[0]].to_dict(orient="records")[0]
        return {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}

    def test_valid_request(self, spec, splits):
        jsonschema.validate(self._sample_request(splits), spec["components"]["schemas"]["CustomerFeatures"])

    @pytest.mark.parametrize("field, bad_value", [
        ("Contract", "Weekly"), ("tenure", "ten"), ("tenure", -1),
        ("TotalCharges", -1), ("MonthlyCharges", -5),
    ])
    def test_bad_values_rejected(self, spec, splits, field, bad_value):
        req = self._sample_request(splits)
        req[field] = bad_value
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(req, spec["components"]["schemas"]["CustomerFeatures"])

    def test_missing_field_rejected(self, spec, splits):
        req = self._sample_request(splits)
        req.pop("tenure")
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(req, spec["components"]["schemas"]["CustomerFeatures"])

    def test_extra_field_rejected(self, spec, splits):
        req = {**self._sample_request(splits), "foo": 1}
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(req, spec["components"]["schemas"]["CustomerFeatures"])

    def test_response_schema(self, spec, proba):
        p = float(proba[0])
        resp = {"churn_probability": p, "risk_level": risk_level(p), "model_version": "churn-gb-1.0.0"}
        jsonschema.validate(resp, spec["components"]["schemas"]["PredictionResponse"])