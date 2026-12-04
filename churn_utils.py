LOW_MAX = 0.30    # medium_min
HIGH_MIN = 0.60   # high_min
MODEL_VERSION = "churn-gb-1.0.0"


def risk_level(p: float) -> str:
    if p < LOW_MAX:
        return "low"
    if p < HIGH_MIN:
        return "medium"
    return "high"