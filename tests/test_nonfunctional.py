"""L6 — нефункциональные"""

import time

import numpy as np
import pytest


def test_pipeline_p95_under_300ms(model, splits):
    row = splits["holdout"].iloc[[0]]
    model.predict_proba(row)  # warmup
    times = []
    for _ in range(50):
        t0 = time.perf_counter()
        model.predict_proba(row)
        times.append((time.perf_counter() - t0) * 1000)
    p95 = float(np.percentile(times, 95))
    assert p95 < 300, f"p95 = {p95:.1f} ms > 300 ms"


@pytest.mark.slow
def test_fit_under_30s(splits):
    """Медленный тест: обучение GB ~5-15 с. Запускать: pytest -m slow."""
    from sklearn.base import clone
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from conftest import CATEGORICAL_FEATURES, NUMERIC_FEATURES

    pipeline = Pipeline([
        ("preprocessing", ColumnTransformer([
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ])),
        ("classifier", GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=2, random_state=42,
        )),
    ])
    t0 = time.perf_counter()
    pipeline.fit(splits["train"], splits["y_train"])
    elapsed = time.perf_counter() - t0
    assert elapsed < 30.0, f"fit took {elapsed:.2f} s"