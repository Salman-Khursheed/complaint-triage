"""Shared pieces for the app pages: data loaders, theme, chart settings, formatting."""

from __future__ import annotations

import sys
from html import escape
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

APP = Path(__file__).resolve().parent
ROOT = APP.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from triage import config  # noqa: E402
from triage import predict as _predict  # noqa: E402

# Almanac tokens as hex, for Altair (Vega cannot read oklch). Source values in style.css.
INK = "#060e15"
INK_2 = "#182027"
MUTED = "#3b434b"
RULE = "#a1a9af"
SHEET = "#e5eaef"
ACCENT = "#00686a"  # sea teal, oklch(45% .12 195)
NEUTRAL_MARK = "#7b838a"  # context marks; checked against ACCENT for colour-blind separation
SEQ_LOW = "#d9ecec"  # sequential teal ramp, light to dark, for the confusion matrix
SEQ_HIGH = "#005153"


def setup(title: str) -> None:
    """Call first on every page."""
    css = (APP / "style.css").read_text(encoding="utf-8")
    st.html(f"<style>{css}</style>")
    st.title(title)


@st.cache_resource
def model():
    return _predict.load_model()


def threshold() -> float:
    return _predict.threshold()


def route(text: str) -> dict:
    return _predict.route(text, model=model())


def _asset(name: str) -> pd.DataFrame:
    return pd.read_csv(config.ASSETS / name, dtype={"complaint_id": str}, keep_default_na=False)


@st.cache_data
def samples() -> pd.DataFrame:
    return _asset("sample_complaints.csv")


@st.cache_data
def curve() -> pd.DataFrame:
    return pd.read_csv(config.ASSETS / "triage_curve_valid.csv")


@st.cache_data
def by_team() -> pd.DataFrame:
    return pd.read_csv(config.ASSETS / "test_by_team.csv")


@st.cache_data
def confusion() -> pd.DataFrame:
    return pd.read_csv(config.ASSETS / "confusion_test.csv")


@st.cache_data
def error_review() -> pd.DataFrame:
    return pd.read_csv(config.ASSETS / "error_review.csv", dtype=str, keep_default_na=False)


@st.cache_data
def test_result() -> dict:
    import json

    return json.loads(config.TRIAGE_JSON.read_text(encoding="utf-8"))


def short(team: str) -> str:
    return config.SHORT.get(team, team)


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def ledger(rows: list[dict], columns: list[tuple[str, str, bool]], point=None, small=None) -> str:
    """A printed table. columns: (key, heading, is_number). `point`/`small`: row predicates."""
    head = "".join(
        f'<th class="num">{escape(h)}</th>' if num else f"<th>{escape(h)}</th>"
        for _, h, num in columns
    )
    body = []
    for r in rows:
        cls = "point" if point and point(r) else "small" if small and small(r) else ""
        cells = "".join(
            f'<td class="num">{escape(str(r[k]))}</td>' if num else f"<td>{escape(str(r[k]))}</td>"
            for k, _, num in columns
        )
        body.append(f'<tr class="{cls}">{cells}</tr>')
    rows_html = "".join(body)
    return f'<table class="ledger"><thead><tr>{head}</tr></thead><tbody>{rows_html}</tbody></table>'


def chart_title(text: str, subtitle: str) -> alt.TitleParams:
    return alt.TitleParams(
        text,
        subtitle=subtitle,
        anchor="start",
        font="Hanken Grotesk",
        fontSize=17,
        fontWeight=600,
        color=INK,
        subtitleFont="Newsreader",
        subtitleFontSize=14,
        subtitleColor=MUTED,
        offset=14,
    )


def chart_config(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure(background=SHEET, font="IBM Plex Mono")
        .configure_view(stroke=None)
        .configure_axis(
            labelFont="IBM Plex Mono",
            labelColor=MUTED,
            titleFont="Newsreader",
            titleFontWeight=500,
            titleColor=MUTED,
            titleFontSize=13,
            gridColor=RULE,
            gridOpacity=0.5,
            domainColor=MUTED,
            tickColor=MUTED,
        )
        .configure_legend(labelFont="Newsreader", titleFont="Newsreader", labelColor=INK_2)
    )
