"""
scoring.py: turn measurements into a score range. Used by the app and step 5.

RESEARCH PROTOTYPE, NOT A DIAGNOSIS.

Two models, both logistic regression by default, trained on the same 81 speakers:
  full    18 features (models/voice_models.joblib, made by step 2)
  small    5 features (models/small_model.joblib, made by step 6)
"""

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

MODEL_FILES = {"full": Path("models/voice_models.joblib"), "small": Path("models/small_model.joblib")}
MODEL_LABELS = {"full": "18 features", "small": "5 features"}
CLIPS_PER_AVERAGE = 3


@lru_cache(maxsize=None)
def load_bundle(which: str = "full") -> dict:
    return joblib.load(MODEL_FILES[which])


def score_range(feats: dict, model_name: str = "logreg", which: str = "full"):
    """(central, 5th pct, 95th pct): model on all speakers, and its bootstrap copies.

    None if any measurement is missing."""
    b = load_bundle(which)
    x = np.array([[feats[c] for c in b["feature_columns"]]], dtype=float)
    if np.isnan(x).any():
        return None
    m = b["models"][model_name]
    boot = np.array([k.predict_proba(x)[0, 1] for k in m["bootstrap"]])
    return (float(m["full"].predict_proba(x)[0, 1]),
            float(np.percentile(boot, 5)), float(np.percentile(boot, 95)))


def spread(scores) -> dict:
    """Mean, sample standard deviation (needs 2+), lowest, highest and range."""
    s = np.asarray(scores, float)
    return {"n": int(len(s)), "mean": float(s.mean()) if len(s) else None,
            "sd": float(s.std(ddof=1)) if len(s) > 1 else None,
            "min": float(s.min()) if len(s) else None, "max": float(s.max()) if len(s) else None,
            "range": float(s.max() - s.min()) if len(s) else None}


def group_averages(scores, k: int = CLIPS_PER_AVERAGE) -> list[float]:
    """Average clips 1-3, 4-6, 7-9... Leftover clips are not used, so no clip counts twice."""
    s = list(scores)
    return [float(np.mean(s[i:i + k])) for i in range(0, len(s) - k + 1, k)]
