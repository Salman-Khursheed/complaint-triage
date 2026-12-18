import pandas as pd

from triage import config, data


def raw_frame(rows):
    df = pd.DataFrame(
        rows, columns=["Date received", "Product", config.TEXT, config.ID_COLUMN]
    ).assign(**{"Sub-product": "", "Issue": "", "Company": ""})
    df["Date received"] = pd.to_datetime(df["Date received"])
    return df


def test_redaction_is_removed():
    raw = pd.Series(
        ["On XX/XX/XXXX I paid {$500.00} to XXXX XXXX. Card XXXXXXXX1234, XX/XX/year>."]
    )
    out = data.clean_text(raw).iloc[0]
    assert "XX" not in out and "year>" not in out and "{" not in out
    assert out == "On / / I paid $500.00 to . Card 1234, / / ."


def test_clean_one_matches_clean_text():
    text = "Called  XXXX   about my XXXX loan"
    assert data.clean_one(text) == data.clean_text(pd.Series([text])).iloc[0]


def test_build_clean_drops_conflicts_dupes_and_splits_by_time(monkeypatch):
    monkeypatch.setattr(config, "MIN_TRAIN_ROWS", 1)
    raw = raw_frame(
        [
            ("2025-01-02", "Mortgage", "My escrow went up XXXX", "1"),
            ("2025-01-03", "Mortgage", "My escrow went up", "2"),  # same text once cleaned
            ("2025-01-04", "Credit card", "Same words, two products", "3"),
            ("2025-01-05", "Debt collection", "Same words, two products", "4"),
            ("2025-01-06", "Credit card", "", "5"),  # no narrative
            ("2025-01-07", "Credit card", "XXXX XXXX", "6"),  # empty once cleaned
            ("2025-01-26", "Credit card", "A late fee on my card", "7"),
            ("2025-02-03", "Credit card", "A late fee on my card", "8"),  # duplicate of 7, later
            ("2025-02-04", "Mortgage", "Loan servicer lost my payment", "9"),
        ]
    )
    df, log = data.build_clean(raw)
    assert set(df[config.ID_COLUMN]) == {"1", "7", "9"}
    assert dict(zip(df[config.ID_COLUMN], df["split"], strict=True)) == {
        "1": "train",
        "7": "valid",
        "9": "test",
    }
    assert all(v == 0 for v in data.split_overlaps(df).values())
    assert [r["rows"] for r in log][:5] == [9, 8, 7, 5, 3]


def test_rare_products_fold_into_other(monkeypatch):
    monkeypatch.setattr(config, "MIN_TRAIN_ROWS", 2)
    raw = raw_frame(
        [
            ("2025-01-02", "Mortgage", "escrow one", "1"),
            ("2025-01-03", "Mortgage", "escrow two", "2"),
            ("2025-01-04", "Prepaid card", "gift card", "3"),
            ("2025-02-04", "Prepaid card", "gift card again", "4"),
        ]
    )
    df, _ = data.build_clean(raw)
    assert df.set_index(config.ID_COLUMN)[config.TARGET].to_dict() == {
        "1": "Mortgage",
        "2": "Mortgage",
        "3": config.OTHER,
        "4": config.OTHER,
    }


def test_assign_split_edges():
    dates = pd.to_datetime(pd.Series(["2025-01-24", "2025-01-25", "2025-01-31", "2025-02-01"]))
    assert list(data.assign_split(dates)) == ["train", "valid", "valid", "test"]


def test_manual_download_message(tmp_path):
    import pytest

    dest = tmp_path / "batch.zip"
    with pytest.raises(data.ManualDownloadNeeded, match="download"):
        data.download(dest, url="http://127.0.0.1:9/nothing.zip")
    assert not dest.exists()
