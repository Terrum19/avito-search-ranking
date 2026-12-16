"""Конфигурация путей, констант и базовых колонок проекта."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / "cache"
OOF_DIR = ROOT / "oof"
PRED_DIR = ROOT / "preds"
SUB_DIR = ROOT / "submissions"
EXP_LOG = ROOT / "EXPERIMENTS.md"

for _d in (CACHE_DIR, OOF_DIR, PRED_DIR, SUB_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 42
N_THREADS = max(1, (os.cpu_count() or 4) - 2)

TRAIN_CSV = DATA_DIR / "train.csv.gz"
TEST_CSV = DATA_DIR / "test.csv.gz"
SAMPLE_SUB_CSV = DATA_DIR / "sample_submission.csv"
PACK_SCRIPT = DATA_DIR / "pack_submission.py"

TRAIN_PARQUET = DATA_DIR / "train.parquet"
TEST_PARQUET = DATA_DIR / "test.parquet"

KEY_COLS = ["search_id", "item_id"]
CAT_COLS = ["category", "location_id"]
TEXT_COLS = ["query", "title"]

RAW_NUMERIC_COLS = [
    "pctr",
    "price",
    "item_age_days",
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_item_hours_since_view",
    "user_logcat_view_share_7d",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]

RAW_FEATURE_COLS = RAW_NUMERIC_COLS + CAT_COLS
EXPECTED_TEST_FINGERPRINT = "e67d5baccf816b64fcfcd41adbb07da8ddbd851b570cc7ddff737dcf96ea066c"
