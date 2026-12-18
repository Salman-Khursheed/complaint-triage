"""route(): the one function the app, tests and any later API call.

route(text) -> predicted team, confidence, auto-routed or not, second choice, top terms.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

from triage import config, explain
from triage.data import clean_one

MODEL_VERSION = "v1.0 (TF-IDF + logistic regression, trained on January 1-24, 2025)"


class EmptyComplaint(ValueError):
    """Raised when there is no text left to read after removing redaction marks."""


@lru_cache(maxsize=2)
def load_model(path: Path = config.MODEL_FILE):
    return joblib.load(path)


@lru_cache(maxsize=2)
def threshold(path: Path = config.TRIAGE_JSON) -> float:
    """The auto-route threshold, chosen on validation data in notebook 05."""
    return float(json.loads(path.read_text(encoding="utf-8"))["threshold"])


def route(text: str, model=None, t: float | None = None, n_terms: int = 8) -> dict:
    """Route one complaint narrative.

    Auto-route when the top probability is at or above the threshold; otherwise the
    complaint goes to a person.
    """
    model = model if model is not None else load_model()
    t = threshold() if t is None else t
    clean = clean_one(text or "")
    if not clean:
        raise EmptyComplaint("There is no complaint text to read. Paste a complaint narrative.")

    proba = model.predict_proba([clean])[0]
    order = np.argsort(proba)[::-1]
    first, second = int(order[0]), int(order[1])
    team = str(model.classes_[first])
    second_team = str(model.classes_[second])
    confidence = float(proba[first])
    return {
        "text": clean,
        "team": team,
        "team_short": config.SHORT.get(team, team),
        "confidence": confidence,
        "auto_routed": confidence >= t,
        "threshold": t,
        "second_team": second_team,
        "second_short": config.SHORT.get(second_team, second_team),
        "second_confidence": float(proba[second]),
        "top_terms": explain.top_terms(model, clean, first, n=n_terms),
        "probabilities": {str(c): float(p) for c, p in zip(model.classes_, proba, strict=True)},
    }
