"""TF-IDF + logistic regression, the V1 model (notebook 03)."""

from __future__ import annotations

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from triage import config


def make_pipeline(class_weight: str | None = None) -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=5, sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=1000, C=1.0, class_weight=class_weight)),
        ]
    )


def fit(df: pd.DataFrame) -> Pipeline:
    """Fit on the training split only (January 1-24)."""
    train = df[df["split"] == "train"]
    model = make_pipeline()
    model.fit(train["text"], train[config.TARGET])
    return model
