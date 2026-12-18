"""Confidence-based routing: the coverage vs accuracy curve and the threshold (notebook 05)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from triage import config

THRESHOLDS = np.arange(0.10, 1.00, 0.01)


def confidence_and_pred(model, texts) -> tuple[np.ndarray, np.ndarray]:
    proba = model.predict_proba(texts)
    return proba.max(axis=1), model.classes_[proba.argmax(axis=1)]


def triage_curve(conf: np.ndarray, correct: np.ndarray, thresholds=THRESHOLDS) -> pd.DataFrame:
    rows = []
    for t in thresholds:
        auto = conf >= t
        rows.append(
            {
                "t": round(float(t), 2),
                "coverage": auto.mean(),
                "auto_accuracy": correct[auto].mean() if auto.any() else np.nan,
                "n_auto": int(auto.sum()),
            }
        )
    return pd.DataFrame(rows)


def pick_threshold(
    curve: pd.DataFrame,
    target: float = config.TARGET_AUTO_ACCURACY,
    min_auto: int = config.MIN_AUTO_ROUTED,
) -> pd.Series:
    """Lowest threshold whose auto-routed accuracy reaches the target (validation data only)."""
    ok = curve[(curve["auto_accuracy"] >= target) & (curve["n_auto"] >= min_auto)]
    if ok.empty:
        raise ValueError(f"No threshold reaches {target:.0%} auto-routed accuracy.")
    return ok.iloc[0]


def routing_scores(y: np.ndarray, pred: np.ndarray, conf: np.ndarray, t: float) -> dict:
    correct = pred == y
    auto = conf >= t
    return {
        "threshold": t,
        "rows": int(len(y)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "accuracy_all": float(correct.mean()),
        "coverage": float(auto.mean()),
        "auto_accuracy": float(correct[auto].mean()),
        "n_auto": int(auto.sum()),
        "n_to_human": int((~auto).sum()),
        "human_queue_accuracy_if_auto": float(correct[~auto].mean()),
    }
