"""Load and clean the CFPB narratives batch, then split it by time (notebook 02)."""

from __future__ import annotations

import shutil
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from triage import config

COLUMNS = [
    "Date received",
    "Product",
    "Sub-product",
    "Issue",
    config.TEXT,
    "Company",
    config.ID_COLUMN,
]
SPLITS = ("train", "valid", "test")


class ManualDownloadNeeded(RuntimeError):
    """The CFPB file server refused the download; the message says what to do instead."""


def download(dest: Path = config.RAW_ZIP, url: str = config.RAW_URL) -> Path:
    """Fetch the batch zip unless it is already in data/raw/.

    The archive's server often answers scripted requests with HTTP 403. In that case
    download the file in a browser from the CFPB archive page and put it in data/raw/.
    """
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    partial = dest.with_suffix(".part")
    try:
        with urllib.request.urlopen(request, timeout=60) as response, open(partial, "wb") as out:
            shutil.copyfileobj(response, out)
    except (urllib.error.URLError, TimeoutError) as err:
        partial.unlink(missing_ok=True)
        raise ManualDownloadNeeded(
            f"Could not download {url} ({err}).\n"
            f"Open {config.ARCHIVE_PAGE}, find the 'Consumer Complaint Database Narratives "
            f"Archive', download {config.RAW_ZIP_NAME} in a browser and save it as {dest}."
        ) from err
    partial.replace(dest)
    return dest


def read_raw(path: Path = config.RAW_ZIP) -> pd.DataFrame:
    """Read the columns we use, all as text (IDs are labels, not numbers)."""
    df = pd.read_csv(path, usecols=COLUMNS, dtype=str, keep_default_na=False)
    df["Date received"] = pd.to_datetime(df["Date received"], format="%Y-%m-%d")
    return df


def clean_text(s: pd.Series) -> pd.Series:
    """Remove CFPB redaction marks (XXXX, XX/XX/year>) and money braces; tidy spaces."""
    s = s.str.replace(r"X{2,}", " ", regex=True)
    s = s.str.replace("year>", " ", regex=False)
    s = s.str.replace(r"[{}]", "", regex=True)
    return s.str.replace(r"\s+", " ", regex=True).str.strip()


def clean_one(text: str) -> str:
    return clean_text(pd.Series([text], dtype=str)).iloc[0]


def assign_split(dates: pd.Series) -> np.ndarray:
    """Train before VALID_START, valid until TEST_START, test after (a time split)."""
    return np.where(
        dates < config.VALID_START,
        "train",
        np.where(dates < config.TEST_START, "valid", "test"),
    )


def build_clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """The notebook 02 steps, in order. Returns the clean table and a row-count log."""
    log: list[dict] = []

    def record(step: str, frame: pd.DataFrame) -> None:
        log.append({"step": step, "rows": len(frame)})

    df = raw.copy()
    record("raw rows", df)

    df = df[df[config.TEXT].str.strip() != ""].copy()
    record("1. has a narrative", df)

    df["text"] = clean_text(df[config.TEXT])
    df = df[df["text"] != ""]
    record("3. not empty after cleaning", df)

    # The same text filed under two or more products: the label is unreliable, drop all copies
    n_products = df.groupby("text")[config.TARGET].nunique()
    conflicting = n_products[n_products > 1].index
    df = df[~df["text"].isin(conflicting)]
    record("4. drop conflicting labels", df)

    df = df.sort_values(["Date received", config.ID_COLUMN]).drop_duplicates(
        subset="text", keep="first"
    )
    record("5. dedupe cleaned text (keep earliest)", df)

    df["split"] = assign_split(df["Date received"])

    train_counts = df.loc[df["split"] == "train", config.TARGET].value_counts()
    rare = train_counts[train_counts < config.MIN_TRAIN_ROWS].index
    df[config.TARGET] = df[config.TARGET].where(~df[config.TARGET].isin(rare), config.OTHER)

    for s in SPLITS:
        log.append({"step": f"split: {s}", "rows": int((df["split"] == s).sum())})

    keep = [
        config.ID_COLUMN,
        "Date received",
        config.TARGET,
        "Sub-product",
        "Issue",
        "Company",
        "text",
        "split",
    ]
    return df[keep].reset_index(drop=True), log


def split_overlaps(df: pd.DataFrame) -> dict[str, int]:
    """Number of identical cleaned texts shared by each pair of splits (should all be 0)."""
    texts = {s: set(df.loc[df["split"] == s, "text"]) for s in SPLITS}
    return {
        "train & valid": len(texts["train"] & texts["valid"]),
        "train & test": len(texts["train"] & texts["test"]),
        "valid & test": len(texts["valid"] & texts["test"]),
    }


def load_clean(path: Path = config.CLEAN_CSV) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)
