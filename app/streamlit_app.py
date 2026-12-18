"""Entry point for Streamlit Community Cloud: `streamlit run app/streamlit_app.py`."""

import streamlit as st

st.set_page_config(page_title="Complaint triage", layout="wide")

pages = [
    st.Page("pages/1_Route_a_complaint.py", title="Route a complaint", default=True),
    st.Page("pages/2_Trade_off.py", title="Trade-off"),
    st.Page("pages/3_Where_it_fails.py", title="Where it fails"),
    st.Page("pages/4_About.py", title="About the model"),
]
st.navigation(pages, position="top").run()
