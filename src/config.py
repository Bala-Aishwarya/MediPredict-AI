"""Central configuration, constants, and reliability/criticality rules for MediPredict AI."""

from pathlib import Path

# Project directories and file paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

HOSPITALS_CSV = DATA_DIR / "hospitals.csv"
MEDICINES_CSV = DATA_DIR / "medicines.csv"
INVENTORY_CSV = DATA_DIR / "inventory.csv"
CONSUMPTION_CSV = DATA_DIR / "consumption_history.csv"
TRANSFERS_CSV = DATA_DIR / "transfers.csv"
MODEL_ARTIFACT_PATH = MODELS_DIR / "demand_model.joblib"

# Data transparency tags (distinguish synthetic, user-entered, and ML-generated values)
DATA_SOURCE_LABELS = {
    "synthetic": "Synthetic Sample Data",
    "actual": "Actual Inventory Input",
    "predicted": "ML Forecast",
    "baseline": "Baseline Heuristic Forecast",
}

# Medicine criticality tiers (life-saving medicines receive higher priority and larger safety buffers)
CRITICALITY_TIERS = ("Life-Saving", "Essential", "Supportive")
CRITICALITY_PRIORITY_WEIGHTS = {
    "Life-Saving": 3.0,
    "Essential": 2.0,
    "Supportive": 1.0,
}
CRITICALITY_SAFETY_BUFFER_DAYS = {
    "Life-Saving": 7,
    "Essential": 5,
    "Supportive": 3,
}
LIFE_SAVING_MEDICINES = (
    "Insulin",
    "Epinephrine",
    "Oxytocin",
    "Ceftriaxone",
    "Ringer's Lactate IV",
)

# Stockout alert and inventory health thresholds
OVERSTOCK_DAYS_THRESHOLD = 30
TARGET_COVERAGE_DAYS = 21
FORECAST_HORIZON_DAYS = 14

# Redistribution safety & validation rules (prevent negative stock or unsafe donor depletion)
DONOR_MIN_SAFE_DAYS = 18
MIN_TRANSFER_UNITS = 10
MAX_TRANSFER_DISTANCE_KM = 150.0
AVG_TRANSIT_SPEED_KMH = 40.0

# Synthetic dataset & ML training settings
DEFAULT_HISTORY_DAYS = 180
TEST_SPLIT_DAYS = 28
RANDOM_STATE = 42

# Healthcare UI palette (WCAG AA contrast with white text >= 4.5:1)
STATUS_COLORS = {
    "Critical": "#B42318",
    "Warning": "#B54708",
    "Optimal": "#067647",
    "Overstock": "#175CD3",
}

CRITICALITY_COLORS = {
    "Life-Saving": "#912018",
    "Essential": "#175CD3",
    "Supportive": "#344054",
}
