from html import escape

import altair as alt
import streamlit as st
import ui

from triage import config

ui.setup("Where it fails")
st.markdown(
    "On February's 42,445 complaints the big teams are easy and the small ones are not. "
    "Most confident mistakes are complaints that touch two products at once."
)

teams = ui.by_team()
rows = [
    {
        "team": r.team,
        "n": f"{r.complaints:,}",
        "f1": f"{r.f1:.2f}",
        "recall": ui.pct(r.recall, 0),
        "auto": ui.pct(r.auto_routed, 0),
        "acc": ui.pct(r.auto_accuracy, 0),
    }
    for r in teams.itertuples()
]
st.html(
    '<div class="sheet"><h3>Team by team, February test</h3>'
    + ui.ledger(
        rows,
        [("team", "Filed as", False), ("n", "Complaints", True), ("f1", "F1", True),
         ("recall", "Found (recall)", True), ("auto", "Auto-routed", True),
         ("acc", "Right when auto-routed", True)],
        small=lambda row: float(row["f1"]) < 0.5,
    )
    + '<p class="note">Muted rows: F1 below 0.5.</p></div>'
)  # fmt: skip

cm = ui.confusion()
order = list(config.SHORT.values())
cells = (
    alt.Chart(cm)
    .mark_rect(stroke=ui.SHEET, strokeWidth=2)
    .encode(
        x=alt.X("predicted:N", sort=order, title="Routed to",
                axis=alt.Axis(labelAngle=-35, labelOverlap=False, labelFont="Newsreader",
                              labelFontSize=12, labelColor=ui.INK_2, labelLimit=160)),
        y=alt.Y("true:N", sort=order, title="Filed as",
                axis=alt.Axis(labelFont="Newsreader", labelFontSize=12, labelColor=ui.INK_2,
                              labelLimit=160)),
        color=alt.Color("share_of_true:Q", title="Share of the row",
                        scale=alt.Scale(domain=[0, 1], range=[ui.SEQ_LOW, ui.SEQ_HIGH]),
                        legend=alt.Legend(format=".0%", orient="right")),
        tooltip=[alt.Tooltip("true:N", title="Filed as"),
                 alt.Tooltip("predicted:N", title="Routed to"),
                 alt.Tooltip("complaints:Q", title="Complaints", format=","),
                 alt.Tooltip("share_of_true:Q", title="Share of row", format=".1%")],
    )
)  # fmt: skip
labels = (
    alt.Chart(cm[cm["share_of_true"] >= 0.1])
    .mark_text(font="IBM Plex Mono", fontSize=11)
    .encode(
        x=alt.X("predicted:N", sort=order),
        y=alt.Y("true:N", sort=order),
        text=alt.Text("share_of_true:Q", format=".0%"),
        color=alt.condition("datum.share_of_true >= 0.5", alt.value(ui.SHEET), alt.value(ui.INK)),
    )
)
st.altair_chart(
    ui.chart_config(
        (cells + labels).properties(
            height=440,
            title=ui.chart_title(
                "Where each team's complaints went",
                "Rows add up to 100%. Shares of 10% or more are printed.",
            ),
        )
    ),
    width="stretch",
)

review = ui.error_review()
counts = review["reason"].value_counts()
st.subheader("Thirty confident mistakes, read by hand")
st.markdown(
    f"Thirty February complaints the model auto-routed to the wrong team, up to three per "
    f"product, each read and given one reason. {counts.get('multi-product', 0)} of the 30 are "
    f"about two products at once, so both answers are defensible; "
    f"{counts.get('label noise', 0)} look filed under the wrong product."
)
count_rows = [{"reason": k, "n": int(v)} for k, v in counts.items()]
c1, c2 = st.columns([4, 8], gap="large")
with c1:
    st.html(
        '<div class="sheet">'
        + ui.ledger(count_rows, [("reason", "Reason", False), ("n", "Complaints", True)])
        + "</div>"
    )
with c2:
    multi = review[review["reason"] == "multi-product"].head(6)
    for r in multi.itertuples():
        with st.expander(f"Filed as {r.true}, routed to {r.predicted}: {r.note}"):
            st.html(
                f'<p class="note">Confidence <span class="num">{float(r.conf):.2f}</span>. '
                f"Complaint {escape(r._1)}.</p>"
                f'<div class="complaint">{escape(r.text)}</div>'
            )
