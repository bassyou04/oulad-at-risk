"""Project-wide settings. Change PREDICTION_DAY to move the prediction point."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "raw"

# Prediction point: end of week 4 (day 28 after the module start).
# OULAD dates are days relative to the module start (negative = before start).
PREDICTION_DAY = 28

# Alert budget: share of enrollments the support team can contact.
ALERT_BUDGET = 0.10

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5

# Scores are only used for assessments whose deadline AND submission fall at
# least MARKING_DELAY days before the prediction point (time to mark them).
USE_SCORES = False
MARKING_DELAY = 7

KEY = ["id_student", "code_module", "code_presentation"]
