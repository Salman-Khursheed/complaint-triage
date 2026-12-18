"""Which words pushed the model towards its answer, and where they sit in the text.

For a linear model the score of class k is the sum over terms of
tf-idf value x coefficient(k, term), plus an intercept, so each term's share is exact.
"""

from __future__ import annotations

import re
from html import escape

import numpy as np
import pandas as pd

# The tokenizer TfidfVectorizer uses by default (words of two or more letters or digits)
TOKEN = re.compile(r"(?u)\b\w\w+\b")


def contributions(model, text: str, class_index: int) -> pd.DataFrame:
    """tf-idf x coefficient for every term of `text`, for one class, largest first."""
    tfidf = model.named_steps["tfidf"]
    clf = model.named_steps["clf"]
    x = tfidf.transform([text])
    cols = x.indices
    weights = x.data * clf.coef_[class_index, cols]
    terms = tfidf.get_feature_names_out()[cols]
    out = pd.DataFrame({"term": terms, "weight": weights})
    return out.sort_values("weight", ascending=False, ignore_index=True)


def top_terms(model, text: str, class_index: int, n: int = 8) -> list[dict]:
    """The n terms that push hardest towards the class (positive weights only)."""
    c = contributions(model, text, class_index)
    c = c[c["weight"] > 0].head(n)
    return [{"term": t, "weight": float(w)} for t, w in zip(c["term"], c["weight"], strict=True)]


def highlight_html(text: str, terms: set[str] | list[str]) -> str:
    """The text as HTML with every word that belongs to one of `terms` wrapped in <mark>.

    Terms are lower case unigrams or bigrams, as the vectorizer builds them.
    """
    terms = set(terms)
    matches = list(TOKEN.finditer(text))
    words = [m.group(0).lower() for m in matches]
    marked = np.zeros(len(words), dtype=bool)
    for i, w in enumerate(words):
        if w in terms:
            marked[i] = True
        if i + 1 < len(words) and f"{w} {words[i + 1]}" in terms:
            marked[i] = marked[i + 1] = True

    parts, pos = [], 0
    for m, is_marked in zip(matches, marked, strict=True):
        if not is_marked:
            continue
        parts.append(escape(text[pos : m.start()]))
        parts.append(f"<mark>{escape(m.group(0))}</mark>")
        pos = m.end()
    parts.append(escape(text[pos:]))
    return "".join(parts)
