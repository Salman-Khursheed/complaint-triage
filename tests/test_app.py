"""Each app page runs (streamlit.testing AppTest), and the app agrees with route()."""

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from conftest import ROOT
from triage import config
from triage.predict import route

PAGES = sorted((ROOT / "app" / "pages").glob("*.py"))
ROUTE_PAGE = str(ROOT / "app" / "pages" / "1_Route_a_complaint.py")


@pytest.mark.parametrize("page", PAGES, ids=[p.stem for p in PAGES])
def test_page_runs(page):
    at = AppTest.from_file(str(page), default_timeout=60).run()
    assert not at.exception, at.exception


def test_forty_samples_match_offline_route():
    samples = pd.read_csv(config.ASSETS / "sample_complaints.csv", dtype=str)
    assert len(samples) == 40
    assert samples["filed_as"].value_counts().eq(4).all()
    at = AppTest.from_file(ROUTE_PAGE, default_timeout=60).run()
    options = at.selectbox[0].options
    for i, rec in samples.iterrows():
        at.selectbox[0].set_value(options[i]).run()
        assert not at.exception
        shown = at.session_state["last_route"]
        offline = route(rec["narrative"])
        assert shown["sample"] == rec["sample"]
        assert shown["team"] == offline["team"]
        assert shown["confidence"] == pytest.approx(offline["confidence"], abs=1e-12)


def test_own_text_and_empty_text():
    at = AppTest.from_file(ROUTE_PAGE, default_timeout=60).run()
    at.selectbox[0].set_value("Paste your own complaint").run()
    assert not at.exception and at.info  # asks for text
    at.text_area(key="own_text").set_value("XXXX XXXX").run()
    assert at.error and "no complaint text" in at.error[0].value
    at.text_area(key="own_text").set_value("My mortgage servicer lost my escrow payment.").run()
    assert not at.exception
    assert (
        at.session_state["last_route"]["team"]
        == route("My mortgage servicer lost my escrow payment.")["team"]
    )
