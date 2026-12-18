"""Project paths and fixed settings, in one place.

Paths are built from this file's location, so they work no matter which
folder a script or the app is started from.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
ASSETS = ROOT / "app" / "assets"
FIGURES = REPORTS / "figures"

# CFPB Consumer Complaint Database, narratives archive: the January-February 2025 batch
RAW_ZIP_NAME = "CCDB_Export_9_January_2025_through_February_2025.zip"
RAW_ZIP = DATA_RAW / RAW_ZIP_NAME
CLEAN_CSV = DATA_PROCESSED / "complaints_clean.csv.gz"
MODEL_FILE = MODELS / "tfidf_logreg.joblib"
# The auto-route threshold is chosen on validation data and stored here, never typed in code
TRIAGE_JSON = REPORTS / "05_triage_test.json"

SEED = 42
TEXT = "Consumer complaint narrative"
TARGET = "Product"
ID_COLUMN = "Complaint ID"

# Time split: train before VALID_START, valid until TEST_START, test from TEST_START on
VALID_START = "2025-01-25"
TEST_START = "2025-02-01"

# Products with fewer training rows than this are folded into "Other"
MIN_TRAIN_ROWS = 500
OTHER = "Other"
