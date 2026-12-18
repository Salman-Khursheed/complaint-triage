from html import escape

import altair as alt
import pandas as pd
import streamlit as st
import ui

from triage.explain import highlight_html
from triage.predict import EmptyComplaint

ui.setup("Route a complaint")
st.markdown(
    "A model trained on CFPB consumer complaints reads the text and picks the product team. "
    "When it is sure enough it routes the complaint itself; otherwise a person decides."
)

samples = ui.samples()
OWN = "Paste your own complaint"
labels = [
    f"{s}, filed as {ui.short(p)}"
    for s, p in zip(samples["sample"], samples["filed_as"], strict=True)
]
left, right = st.columns([5, 7], gap="large")

with left:
    choice = st.selectbox("Complaint", [*labels, OWN], index=0)
    if choice == OWN:
        rec = None
        text = st.text_area(
            "Complaint text",
            height=320,
            key="own_text",
            placeholder="Paste a complaint narrative, a sentence or more.",
        )
    else:
        rec = samples.iloc[labels.index(choice)]
        text = st.text_area(
            "Complaint text (edit it and press Ctrl+Enter to route again)",
            value=rec["narrative"],
            height=320,
            key=f"text_{rec['sample']}",
        )
        st.caption(
            f"CFPB complaint {rec['complaint_id']}, received {rec['date_received']}, about "
            f"{rec['company'].rstrip('.')}. The consumer filed it as {rec['filed_as']}. "
            "Published by the CFPB with the consumer's consent; XXXX marks are the CFPB's own "
            "redactions."
        )

with right:
    if choice == OWN and not (text or "").strip():
        st.info("Paste a complaint on the left to route it.")
        st.stop()
    try:
        r = ui.route(text)
    except EmptyComplaint as err:
        st.error(str(err))
        st.stop()

    st.session_state["last_route"] = {
        "sample": None if rec is None else rec["sample"],
        "team": r["team"],
        "confidence": r["confidence"],
        "auto_routed": r["auto_routed"],
    }
    t = r["threshold"]
    cls = "flagged" if r["auto_routed"] else ""
    decision = (
        f"Auto-routed to {r['team_short']}"
        if r["auto_routed"]
        else f"Sent to a person (model's guess: {r['team_short']})"
    )
    st.html(
        f"""<div class="sheet">
<p class="label">Confidence in {escape(r["team"])}</p>
<p class="figure {cls}">{ui.pct(r["confidence"])}</p>
<p class="note">Auto-route threshold: <span class="num">{ui.pct(t, 0)}</span>, chosen on
validation complaints so that 95% of auto-routed ones land on the right team.</p>
<p class="note second">Second choice: {escape(r["second_short"])},
<span class="num">{ui.pct(r["second_confidence"])}</span>.</p>
<p class="decision {cls}">{escape(decision)}</p>
</div>"""
    )

    probs = (
        pd.Series(r["probabilities"])
        .sort_values(ascending=False)
        .head(5)
        .rename_axis("team")
        .reset_index(name="p")
    )
    probs["team"] = probs["team"].map(ui.short)
    probs["role"] = ["Top choice"] + ["Other teams"] * (len(probs) - 1)
    order = probs["team"].tolist()
    bars = (
        alt.Chart(probs)
        .mark_bar(height=16)
        .encode(
            y=alt.Y("team:N", sort=order, title=None,
                    axis=alt.Axis(labelFont="Newsreader", labelFontSize=13, labelColor=ui.INK_2,
                                  labelLimit=220)),
            x=alt.X("p:Q", title="Probability", scale=alt.Scale(domain=[0, 1]),
                    axis=alt.Axis(format=".0%")),
            color=alt.Color("role:N", scale=alt.Scale(domain=["Top choice", "Other teams"],
                            range=[ui.ACCENT, ui.NEUTRAL_MARK]), legend=None),
            tooltip=[alt.Tooltip("team:N", title="Team"),
                     alt.Tooltip("p:Q", title="Probability", format=".1%")],
        )
    )  # fmt: skip
    rule = (
        alt.Chart(pd.DataFrame({"t": [t]}))
        .mark_rule(color=ui.INK, strokeDash=[4, 3])
        .encode(x="t:Q")
    )
    st.altair_chart(
        ui.chart_config(
            (rule + bars).properties(
                height=5 * 30 + 110,
                title=ui.chart_title(
                    "The five likeliest teams", "The dashed rule is the auto-route threshold."
                ),
            )
        ),
        width="stretch",
    )

    terms = r["top_terms"]
    marked = highlight_html(r["text"], [x["term"] for x in terms])
    rows = [{"term": x["term"], "w": f"{x['weight']:+.2f}"} for x in terms]
    table = (
        ui.ledger(rows, [("term", "Word or pair", False), ("w", "Push (tf-idf x weight)", True)])
        if rows
        else '<p class="note">No single word pushes towards this team.</p>'
    )
    st.html(
        f"""<div class="sheet"><h3>The words that pushed it towards {escape(r["team_short"])}</h3>
<p class="label">The text as the model reads it, redaction marks removed. Marked words carry
the most weight for this team.</p>
<div class="complaint">{marked}</div>
<p class="label gap">Push of each marked word or pair</p>{table}</div>"""
    )
    if rec is not None:
        filed = rec["filed_as"]
        same = "matches" if filed == r["team"] else "differs from"
        st.caption(f"The model's answer {same} the product the consumer chose: {filed}.")
