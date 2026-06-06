from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "accepted_2007_to_2018Q4.csv"

PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

TRAIN_PATH = PROCESSED_DIR / "train.csv"
TEST_PATH = PROCESSED_DIR / "test.csv"
PREDICTIONS_PATH = PROCESSED_DIR / "ecl_predictions.csv"

PD_MODEL_PATH = MODEL_DIR / "pd_model.pkl"
LGD_MODEL_PATH = MODEL_DIR / "lgd_model.pkl"
EAD_MODEL_PATH = MODEL_DIR / "ead_model.pkl"

METRICS_PATH = REPORT_DIR / "metrics.json"
PORTFOLIO_SUMMARY_PATH = REPORT_DIR / "portfolio_summary.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.2

DEFAULT_STATUSES = [
    "Charged Off",
    "Default",
    "Late (31-120 days)",
    "Does not meet the credit policy. Status:Charged Off",
]

NON_DEFAULT_STATUSES = [
    "Fully Paid",
    "Current",
    "In Grace Period",
    "Late (16-30 days)",
    "Does not meet the credit policy. Status:Fully Paid",
]