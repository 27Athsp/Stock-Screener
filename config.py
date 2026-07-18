"""
config.py — Central configuration for News Alpha Agent
=======================================================
All tuneable parameters live here. No hardcoded values in modules.
"""

from pathlib import Path
from datetime import datetime, timedelta

# ── Project Paths ──────────────────────────────────────────────────────────
BASE_DIR       = Path(__file__).parent
DATA_DIR       = BASE_DIR / "data"
RAW_DIR        = DATA_DIR / "raw"
PROCESSED_DIR  = DATA_DIR / "processed"
FEATURES_DIR   = DATA_DIR / "features"
MODELS_DIR     = BASE_DIR / "models"
OUTPUTS_DIR    = BASE_DIR / "outputs"

# Auto-create all directories on import
for _dir in [RAW_DIR, PROCESSED_DIR, FEATURES_DIR, MODELS_DIR, OUTPUTS_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)

# ── Date Range (2 years rolling) ───────────────────────────────────────────
END_DATE   = datetime.today().strftime("%Y-%m-%d")
START_DATE = (datetime.today() - timedelta(days=365 * 2)).strftime("%Y-%m-%d")

# ── Ticker Universe (fetched dynamically from NSE) ─────────────────────────
NSE_NIFTY200_URL   = "https://archives.nseindia.com/content/indices/ind_nifty200list.csv"
NSE_MIDCAP100_URL  = "https://archives.nseindia.com/content/indices/ind_niftymidcap100list.csv"

# ── GPU / Device (FinBERT inference) ──────────────────────────────────────
# True  → uses CUDA if available, falls back to CPU automatically
# False → always use CPU
USE_GPU = True

# ── News Scraping Settings ─────────────────────────────────────────────────
REQUEST_DELAY   = 2     # seconds between requests per domain (politeness)
REQUEST_TIMEOUT = 12    # seconds before a request times out
MAX_RETRIES     = 3     # retry attempts before giving up on a URL

# Rotating user agents to reduce block probability on Moneycontrol
USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:124.0) Gecko/20100101 Firefox/124.0",
]

# Max headlines to collect per ticker per source
MAX_HEADLINES_PER_SOURCE = 50

# Max concurrent threads for news fetching
NEWS_FETCH_WORKERS = 4

# ── NSE Market Session (IST) ───────────────────────────────────────────────
MARKET_OPEN_HOUR   = 9
MARKET_OPEN_MIN    = 15
MARKET_CLOSE_HOUR  = 15
MARKET_CLOSE_MIN   = 30
TIMEZONE           = "Asia/Kolkata"

# ── Portfolio Construction ─────────────────────────────────────────────────
TOP_N_STOCKS          = 10       # stocks selected per trading day
CONFIDENCE_THRESHOLD  = 0.505   # minimum model prediction confidence
                                  # (model confidence clusters near 0.50–0.53; 0.505 keeps top half)
MIN_DAILY_VOLUME      = 100_000  # liquidity filter (shares traded)

# ── Machine Learning ───────────────────────────────────────────────────────
TRAIN_SPLIT   = 0.70
RANDOM_STATE  = 42

# ── Sentiment Ensemble Weights ─────────────────────────────────────────────
# Final score = VADER_WEIGHT * vader + FINBERT_WEIGHT * finbert
VADER_WEIGHT   = 0.35
FINBERT_WEIGHT = 0.65  # FinBERT is domain-specific so weighted higher

# ── FinBERT Model ──────────────────────────────────────────────────────────
FINBERT_MODEL_NAME = "ProsusAI/finbert"
FINBERT_BATCH_SIZE = 32  # reduce if running out of GPU/CPU memory
