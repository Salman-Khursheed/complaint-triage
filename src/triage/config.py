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
# The model the app serves: the V1 model fitted in notebook 03 (its numbers are the published ones)
MODEL_FILE = MODELS / "tfidf_logreg.joblib"
# The pipeline's own rebuild from raw data, checked against V1 (see pipeline.evaluate)
REBUILT_MODEL = MODELS / "tfidf_logreg_rebuilt.joblib"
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

# The archive's file server refuses most scripted downloads (HTTP 403); see data.download()
RAW_URL = f"https://files.consumerfinance.gov/f/documents/{RAW_ZIP_NAME}"
ARCHIVE_PAGE = (
    "https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/"
    "cfpb-consumer-complaint-database-narratives-archive/"
)

# Pipeline outputs
METRICS_JSON = MODELS / "metrics.json"
CLEANING_LOG = REPORTS / "cleaning_log.csv"
ERROR_SAMPLE = REPORTS / "06_error_sample.csv"

# Threshold search (notebook 05): lowest t on validation with this auto-routed accuracy
TARGET_AUTO_ACCURACY = 0.95
MIN_AUTO_ROUTED = 1000

# Short names for the ten product teams, in the order used on charts
SHORT = {
    "Credit reporting or other personal consumer reports": "Credit reporting",
    "Debt collection": "Debt collection",
    "Money transfer, virtual currency, or money service": "Money transfer",
    "Checking or savings account": "Checking/savings",
    "Credit card": "Credit card",
    "Mortgage": "Mortgage",
    "Student loan": "Student loan",
    "Vehicle loan or lease": "Vehicle loan",
    "Payday loan, title loan, personal loan, or advance loan": "Payday/personal loan",
    "Other": "Other",
}
