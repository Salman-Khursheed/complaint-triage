import pytest

from triage import config, explain
from triage.predict import EmptyComplaint, load_model, route, threshold

CREDIT = (
    "Experian and Equifax keep reporting a collection account that is not mine on my credit "
    "report. I disputed it twice and they did not remove it."
)


def test_threshold_is_read_from_the_results_file():
    assert threshold() == pytest.approx(0.73)


def test_route_returns_a_team_and_reasons():
    r = route(CREDIT)
    assert r["team"] in config.SHORT
    assert r["second_team"] != r["team"]
    assert 0 < r["second_confidence"] <= r["confidence"] <= 1
    assert sum(r["probabilities"].values()) == pytest.approx(1)
    assert r["top_terms"] and all(t["weight"] > 0 for t in r["top_terms"])


@pytest.mark.parametrize("text", ["", "   ", "XXXX XXXX", None])
def test_empty_text_gives_a_clear_message(text):
    with pytest.raises(EmptyComplaint, match="no complaint text"):
        route(text)


def test_very_long_complaint():
    r = route(" ".join([CREDIT] * 200))  # about 5,000 words
    assert r["team"] in config.SHORT


def test_non_ascii_text():
    r = route("Mi préstamo estudiantil 🙁 — Nelnet a cobré deux fois ¥500 € ")
    assert r["team"] in config.SHORT


def test_auto_route_exactly_at_or_above_threshold():
    c = route(CREDIT)["confidence"]
    assert route(CREDIT, t=c)["auto_routed"] is True
    assert route(CREDIT, t=c + 1e-9)["auto_routed"] is False
    assert route(CREDIT)["auto_routed"] == (c >= threshold())


def test_contributions_add_up_to_the_score():
    model = load_model()
    text = route(CREDIT)["text"]
    k = 0
    c = explain.contributions(model, text, k)
    x = model.named_steps["tfidf"].transform([text])
    clf = model.named_steps["clf"]
    score = (x @ clf.coef_[k])[0] + clf.intercept_[k]
    assert c["weight"].sum() + clf.intercept_[k] == pytest.approx(score)


def test_highlight_marks_words_and_pairs_and_escapes_html():
    html = explain.highlight_html("My Credit report <b>is</b> wrong", ["credit report", "wrong"])
    assert "<mark>Credit</mark> <mark>report</mark>" in html
    assert "<mark>wrong</mark>" in html
    assert "&lt;b&gt;" in html
