import altair as alt
import pandas as pd
import streamlit as st
import ui

ui.setup("Trade-off")
st.markdown(
    "A higher threshold sends fewer complaints straight to a team, and the ones it sends are "
    "more often right. Move it and read the result on the validation week (January 25-31, 2025)."
)

curve = ui.curve().dropna()
res = ui.test_result()
t_default = ui.threshold()

left, right = st.columns([4, 8], gap="large")
with left:
    t = st.slider("Auto-route threshold", 0.10, 0.99, t_default, 0.01, format="%.2f")
    row = curve.loc[(curve["t"] - t).abs().idxmin()]
    rows = [
        {"m": "Threshold", "v": f"{row['t']:.2f}"},
        {"m": "Complaints auto-routed", "v": ui.pct(row["coverage"])},
        {"m": "Auto-routed that land on the right team", "v": ui.pct(row["auto_accuracy"])},
        {"m": "Sent to a person, per 1,000", "v": f"{1000 * (1 - row['coverage']):,.0f}"},
    ]
    st.html(
        '<div class="sheet"><h3>Validation week</h3>'
        + ui.ledger(rows, [("m", "Measure", False), ("v", "Value", True)])
        + "</div>"
    )
    st.html(
        f"""<div class="sheet"><h3>February test, at {res["threshold"]:.2f}</h3>
<p class="note">Chosen on validation, then applied once to {res["test_rows"]:,} February
complaints: <span class="num">{ui.pct(res["coverage"])}</span> auto-routed, and
<span class="num">{ui.pct(res["auto_accuracy"])}</span> of those were right. That is below the
95% target, because February's mix of products differs from January's.</p></div>"""
    )

with right:
    XS = alt.Scale(domain=[0, 1], zero=False)
    YS = alt.Scale(domain=[0.85, 1], zero=False)
    line = (
        alt.Chart(curve)
        .mark_line(color=ui.ACCENT, strokeWidth=2)
        .encode(
            x=alt.X("coverage:Q", title="Share auto-routed", scale=XS,
                    axis=alt.Axis(format=".0%")),
            y=alt.Y("auto_accuracy:Q", title="Accuracy of auto-routed complaints",
                    scale=YS, axis=alt.Axis(format=".0%")),
        )
    )  # fmt: skip
    hover = (
        alt.Chart(curve)
        .mark_point(size=80, opacity=0)
        .encode(
            x=alt.X("coverage:Q", scale=XS),
            y=alt.Y("auto_accuracy:Q", scale=YS),
            tooltip=[
                alt.Tooltip("t:Q", title="Threshold", format=".2f"),
                alt.Tooltip("coverage:Q", title="Auto-routed", format=".1%"),
                alt.Tooltip("auto_accuracy:Q", title="Accuracy", format=".1%"),
            ],
        )
    )
    target = (
        alt.Chart(pd.DataFrame({"y": [0.95]}))
        .mark_rule(color=ui.MUTED, strokeDash=[4, 3])
        .encode(y=alt.Y("y:Q", scale=YS))
    )
    target_label = (
        alt.Chart(pd.DataFrame({"x": [0.02], "y": [0.95], "label": ["95% target"]}))
        .mark_text(align="left", dy=-8, font="Newsreader", fontSize=13, color=ui.MUTED)
        .encode(x=alt.X("x:Q", scale=XS), y=alt.Y("y:Q", scale=YS), text="label:N")
    )
    here = pd.DataFrame(
        {"x": [row["coverage"]], "y": [row["auto_accuracy"]], "label": [f"t = {row['t']:.2f}"]}
    )
    point = (
        alt.Chart(here)
        .mark_point(filled=True, size=80, color=ui.ACCENT, stroke=ui.SHEET, strokeWidth=2)
        .encode(x=alt.X("x:Q", scale=XS), y=alt.Y("y:Q", scale=YS))
    )
    point_label = (
        alt.Chart(here)
        .mark_text(align="left", dx=9, dy=-10, font="IBM Plex Mono", fontSize=12, color=ui.INK_2)
        .encode(x=alt.X("x:Q", scale=XS), y=alt.Y("y:Q", scale=YS), text="label:N")
    )
    test = pd.DataFrame(
        {"x": [res["coverage"]], "y": [res["auto_accuracy"]], "label": ["February test"]}
    )
    test_point = (
        alt.Chart(test)
        .mark_point(shape="diamond", filled=True, size=90, color=ui.INK, stroke=ui.SHEET,
                    strokeWidth=2)
        .encode(x=alt.X("x:Q", scale=XS), y=alt.Y("y:Q", scale=YS),
                tooltip=[alt.Tooltip("x:Q", title="Auto-routed", format=".1%"),
                         alt.Tooltip("y:Q", title="Accuracy", format=".1%")])
    )  # fmt: skip
    test_label = (
        alt.Chart(test)
        .mark_text(align="right", dx=-10, dy=12, font="Newsreader", fontSize=13, color=ui.INK)
        .encode(x=alt.X("x:Q", scale=XS), y=alt.Y("y:Q", scale=YS), text="label:N")
    )
    chart = (
        target + target_label + line + hover + point + point_label + test_point + test_label
    ).properties(
        height=420,
        title=ui.chart_title(
            "Coverage against accuracy",
            "Validation week, every threshold from 0.10 to 0.99. The diamond is February.",
        ),
    )
    st.altair_chart(ui.chart_config(chart), width="stretch")
