"""L5 — fairness по подгруппам на holdout."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, recall_score, roc_auc_score

from churn_utils import LOW_MAX


def _report(y_true, proba, groups, min_n=30, thr=LOW_MAX):
    rows = []
    for g in pd.unique(groups):
        mask = (groups == g).values
        n = int(mask.sum())
        if n < min_n:
            rows.append({"group": g, "n": n, "note": "мало данных"})
            continue
        yt = y_true.values[mask]
        yp = proba[mask]
        pred = (yp >= thr).astype(int)
        rows.append({
            "group": g, "n": n, "churn_rate": float(yt.mean()),
            "roc_auc": float(roc_auc_score(yt, yp)) if len(np.unique(yt)) > 1 else np.nan,
            "pr_auc": float(average_precision_score(yt, yp)) if len(np.unique(yt)) > 1 else np.nan,
            "recall": float(recall_score(yt, pred, zero_division=0)),
        })
    return pd.DataFrame(rows)


@pytest.fixture(params=[
    "gender", "Contract",
    "SeniorCitizen", "PaymentMethod", "InternetService",
])
def subgroup_report(request, splits, proba, report_dir):
    col = request.param
    df = _report(splits["y_holdout"], proba, splits["holdout"][col])
    df.to_csv(report_dir / f"subgroup_{col}.csv", index=False)
    return col, df


def test_report_generates(subgroup_report):
    _, df = subgroup_report
    assert len(df) > 0 and "n" in df.columns


def test_subgroup_sizes(subgroup_report, splits):
    col, df = subgroup_report
    for _, row in df.iterrows():
        assert row["n"] == int((splits["holdout"][col] == row["group"]).sum())


def test_auc_gap_loose(subgroup_report):
    col, df = subgroup_report
    valid = df.dropna(subset=["roc_auc"])
    if len(valid) < 2:
        pytest.skip(f"{col}: <2 подгрупп")
    gap = valid["roc_auc"].max() - valid["roc_auc"].min()
    assert gap <= 0.15, f"{col}: AUC gap {gap:.3f}"


@pytest.mark.xfail(strict=False, reason="Fairness-граница — тюнить после калибровки/rebalance")
def test_auc_gap_strict(subgroup_report):
    col, df = subgroup_report
    valid = df.dropna(subset=["roc_auc"])
    if len(valid) < 2:
        pytest.skip(f"{col}: <2 подгрупп")
    gap = valid["roc_auc"].max() - valid["roc_auc"].min()
    assert gap <= 0.05, f"{col}: AUC gap {gap:.3f}"


def _disparate_impact(splits, proba):
    pred = (proba >= LOW_MAX).astype(int)
    groups = splits["holdout"]["SeniorCitizen"].values
    rates = {g: float(pred[groups == g].mean())
             for g in np.unique(groups) if (groups == g).sum() >= 30}
    if len(rates) < 2 or max(rates.values()) == 0:
        pytest.skip("недостаточно положительных для DI")
    return min(rates.values()) / max(rates.values())


def test_disparate_impact_loose(splits, proba):
    assert _disparate_impact(splits, proba) >= 0.5


@pytest.mark.xfail(strict=False, reason="4/5 rule — вероятно упадёт до калибровки/rebalance")
def test_disparate_impact_strict(splits, proba):
    assert _disparate_impact(splits, proba) >= 0.8