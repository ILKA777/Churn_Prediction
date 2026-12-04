"""Reference FastAPI поверх artifacts/churn_pipeline.joblib."""

from pathlib import Path

import joblib
import jsonschema
import pandas as pd
import yaml
from fastapi import Body, FastAPI, HTTPException

from churn_utils import MODEL_VERSION, risk_level

ROOT = Path(__file__).parent
app = FastAPI(title="Churn Prediction API", version="1.0.0")

_spec = yaml.safe_load((ROOT / "openapi.yaml").read_text(encoding="utf-8"))
_schema = _spec["components"]["schemas"]["CustomerFeatures"]
_feature_names = list(pd.read_csv(ROOT / "feature_schema.csv")["feature"])

_model = None


def _get_model():
    global _model
    if _model is None:
        p = ROOT / "artifacts" / "churn_pipeline.joblib"
        if not p.exists():
            raise HTTPException(status_code=503, detail="model not loaded")
        _model = joblib.load(p)
    return _model


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/v1/predict")
async def predict(body: dict = Body(...)):
    try:
        jsonschema.validate(body, _schema)
    except jsonschema.ValidationError as e:
        raise HTTPException(status_code=422, detail=e.message)

    row = pd.DataFrame([{k: body[k] for k in _feature_names}])
    prob = float(_get_model().predict_proba(row)[0, 1])
    return {
        "customer_id": body.get("customer_id", ""),
        "churn_probability": round(prob, 6),
        "risk_level": risk_level(prob),
        "model_version": MODEL_VERSION,
    }