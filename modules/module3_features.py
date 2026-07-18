"""
MODULE 3: FEATURE ENGINEERING
==============================
Builds the ML-ready feature matrix from the sentiment-scored data.

Strategy:
  1. Collapse to one row per (ticker, date) — daily level
  2. Compute rolling sentiment features (3d / 7d / 14d windows)
  3. Compute technical indicators per ticker (MA5, MA20, RSI-14)
  4. Compute volume features
  5. Add lagged return features
  6. Download NIFTY 50 index data and add as market regime features
  7. Drop rows with NaN features (warmup period for rolling windows)

Features produced:
  ── Sentiment ───────────────────────────────────────────────────────────
  daily_sentiment_score          mean ensemble score for the day
  daily_sentiment_positive_pct   fraction of positive headlines
  daily_sentiment_volatility     std of headline scores
  daily_headline_count           number of headlines
  rolling_sentiment_3d           3-day rolling mean sentiment
  rolling_sentiment_7d           7-day rolling mean sentiment
  rolling_sentiment_14d          14-day rolling mean sentiment
  sentiment_momentum             rolling_sentiment_3d - rolling_sentiment_7d
  sentiment_vol_7d               7-day rolling std of daily sentiment

  ── Price / Returns ─────────────────────────────────────────────────────
  prev_return                    prior day close-to-close return
  return_2d                      2-day prior return
  return_5d                      5-day cumulative return (rolling)

  ── Technical ───────────────────────────────────────────────────────────
  ma5                            5-day price moving average
  ma20                           20-day price moving average
  ma5_ma20_ratio                 ma5 / ma20  (>1 = bullish, <1 = bearish)
  rsi_14                         14-day RSI [0, 100]
  price_vs_ma20                  (price_close - ma20) / ma20

  ── Volume ──────────────────────────────────────────────────────────────
  volume_change                  % change vs 5-day avg volume
  volume_ma5                     5-day rolling average volume

  ── Market Regime (NIFTY 50) ────────────────────────────────────────────
  nifty_return                   NIFTY 50 daily return
  nifty_ma5                      5-day MA of NIFTY 50
  nifty_above_ma20               1 if NIFTY > its 20-day MA else 0

Target:
  next_day_return                already computed in Module 1

Output: data/features/features.parquet
        data/features/features_daily_stats.csv   (summary for inspection)
"""

import sys
import logging
import warnings
import numpy as np
import pandas as pd
import yfinance as yf
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import (
    PROCESSED_DIR, FEATURES_DIR, RAW_DIR,
    START_DATE, END_DATE, RANDOM_STATE,
)

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3.A — COLLAPSE TO DAILY LEVEL
# ══════════════════════════════════════════════════════════════════════════════

def collapse_to_daily(df: pd.DataFrame) -> pd.DataFrame:
    """
    Sentiment data has multiple headline rows per (ticker, date).
    Collapses to one row per (ticker, date) by taking:
      - Price columns: first value (identical across rows for same ticker+date)
      - Daily sentiment columns: already aggregated in Module 2 (first value)
    """
    price_cols = [
        "price_open", "price_high", "price_low",
        "price_close", "volume", "next_day_return",
    ]
    sentiment_daily_cols = [
        "daily_sentiment_score", "daily_sentiment_positive_pct",
        "daily_sentiment_volatility", "daily_headline_count",
    ]

    daily = (
        df.groupby(["ticker", "date"])[price_cols + sentiment_daily_cols]
        .first()
        .reset_index()
    )
    daily["date"] = pd.to_datetime(daily["date"])
    daily = daily.sort_values(["ticker", "date"]).reset_index(drop=True)

    logger.info(f"Collapsed to daily: {len(daily):,} rows "
                f"({daily['ticker'].nunique()} tickers)")
    return daily


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3.B — SENTIMENT ROLLING FEATURES
# ══════════════════════════════════════════════════════════════════════════════

def add_sentiment_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds rolling sentiment features per ticker using transform
    (avoids pandas 2.x groupby column-drop issue with apply).
    """
    df = df.copy()
    g  = df.groupby("ticker")["daily_sentiment_score"]

    df["rolling_sentiment_3d"]  = g.transform(lambda x: x.rolling(3,  min_periods=1).mean())
    df["rolling_sentiment_7d"]  = g.transform(lambda x: x.rolling(7,  min_periods=1).mean())
    df["rolling_sentiment_14d"] = g.transform(lambda x: x.rolling(14, min_periods=1).mean())
    df["sentiment_vol_7d"]      = g.transform(lambda x: x.rolling(7,  min_periods=2).std()).fillna(0)
    df["sentiment_momentum"]    = df["rolling_sentiment_3d"] - df["rolling_sentiment_7d"]

    logger.info("Sentiment rolling features added.")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3.C — RETURN / PRICE FEATURES
# ══════════════════════════════════════════════════════════════════════════════

def add_return_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds lagged return and price-derived features per ticker using transform.
    """
    df = df.copy()
    g  = df.groupby("ticker")["price_close"]

    daily_ret = g.transform(lambda x: x.pct_change())

    df["prev_return"] = df.groupby("ticker")["price_close"].transform(
        lambda x: x.pct_change().shift(1)
    )
    df["return_2d"]   = df.groupby("ticker")["price_close"].transform(
        lambda x: x.pct_change().shift(2)
    )
    df["return_5d"]   = g.transform(lambda x: x.pct_change(5))

    logger.info("Return features added.")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3.D — TECHNICAL INDICATORS
# ══════════════════════════════════════════════════════════════════════════════

def _compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's RSI — same formula used by most charting platforms."""
    delta  = series.diff()
    gain   = delta.clip(lower=0)
    loss   = (-delta).clip(lower=0)

    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    rs  = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50)   # neutral RSI when insufficient data


def add_technical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds moving averages, RSI, and volume features per ticker using transform.
    """
    df = df.copy()

    # Moving averages
    df["ma5"]  = df.groupby("ticker")["price_close"].transform(
        lambda x: x.rolling(5,  min_periods=1).mean()
    )
    df["ma20"] = df.groupby("ticker")["price_close"].transform(
        lambda x: x.rolling(20, min_periods=1).mean()
    )

    # Price vs MA ratios
    df["ma5_ma20_ratio"] = df["ma5"] / df["ma20"].replace(0, np.nan)
    df["price_vs_ma20"]  = (df["price_close"] - df["ma20"]) / df["ma20"].replace(0, np.nan)

    # RSI
    df["rsi_14"] = df.groupby("ticker")["price_close"].transform(
        lambda x: _compute_rsi(x, period=14)
    )

    # Volume features
    df["volume_ma5"] = df.groupby("ticker")["volume"].transform(
        lambda x: x.rolling(5, min_periods=1).mean()
    )
    df["volume_change"] = (
        (df["volume"] - df["volume_ma5"]) / df["volume_ma5"].replace(0, np.nan)
    )

    logger.info("Technical indicator features added.")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3.E — NIFTY 50 MARKET REGIME FEATURES
# ══════════════════════════════════════════════════════════════════════════════

def add_nifty_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Downloads NIFTY 50 index (^NSEI) data and adds market regime features.
    Every stock row gets the NIFTY return and trend signal for that date.
    Cached to data/raw/nifty_data.parquet.
    """
    cache_path = RAW_DIR / "nifty_data.parquet"

    if cache_path.exists():
        nifty = pd.read_parquet(cache_path)
        logger.info("Loaded cached NIFTY 50 data.")
    else:
        logger.info("Downloading NIFTY 50 index data...")
        raw = yf.download("^NSEI", start=START_DATE, end=END_DATE,
                          auto_adjust=True, progress=False)
        nifty = raw[["Close"]].reset_index()
        nifty.columns = ["date", "nifty_close"]
        nifty["date"] = pd.to_datetime(nifty["date"])
        nifty = nifty.dropna().sort_values("date").reset_index(drop=True)
        nifty.to_parquet(cache_path, index=False)
        logger.info(f"NIFTY 50 data saved: {len(nifty)} rows")

    # Compute NIFTY features
    nifty = nifty.copy()
    nifty["nifty_return"]    = nifty["nifty_close"].pct_change()
    nifty["nifty_ma5"]       = nifty["nifty_close"].rolling(5,  min_periods=1).mean()
    nifty["nifty_ma20"]      = nifty["nifty_close"].rolling(20, min_periods=1).mean()
    nifty["nifty_above_ma20"] = (nifty["nifty_close"] > nifty["nifty_ma20"]).astype(int)
    nifty["nifty_rsi"]       = _compute_rsi(nifty["nifty_close"], period=14)

    nifty_feat = nifty[["date", "nifty_return", "nifty_ma5",
                         "nifty_above_ma20", "nifty_rsi"]].copy()

    df["date"] = pd.to_datetime(df["date"])
    df = df.merge(nifty_feat, on="date", how="left")

    # Forward-fill for any missing trading days
    nifty_cols = ["nifty_return", "nifty_ma5", "nifty_above_ma20", "nifty_rsi"]
    df[nifty_cols] = df[nifty_cols].ffill()

    logger.info("NIFTY 50 market regime features added.")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3.F — CLEANUP & FINAL ASSEMBLY
# ══════════════════════════════════════════════════════════════════════════════

# All feature columns that go into the ML model
FEATURE_COLS = [
    # Sentiment
    "daily_sentiment_score",
    "daily_sentiment_positive_pct",
    "daily_sentiment_volatility",
    "daily_headline_count",
    "rolling_sentiment_3d",
    "rolling_sentiment_7d",
    "rolling_sentiment_14d",
    "sentiment_momentum",
    "sentiment_vol_7d",
    # Returns
    "prev_return",
    "return_2d",
    "return_5d",
    # Technical
    "ma5",
    "ma20",
    "ma5_ma20_ratio",
    "price_vs_ma20",
    "rsi_14",
    # Volume
    "volume_ma5",
    "volume_change",
    # Market regime
    "nifty_return",
    "nifty_ma5",
    "nifty_above_ma20",
    "nifty_rsi",
]

TARGET_COL = "next_day_return"

ID_COLS = ["ticker", "date", "price_open", "price_close", "volume"]


def finalize_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Final cleanup:
      - Drops rows where the target is NaN (last row of each ticker has no next-day data)
      - Drops rows where critical features are all NaN (first few rows, warmup period)
      - Clips extreme return outliers at ±30% (data quality)
      - Fills remaining NaNs with 0 (conservative; indicates missing data)
      - Saves summary stats
    """
    df = df.copy()

    before = len(df)

    # Drop rows with no target
    df = df.dropna(subset=[TARGET_COL])

    # Clip extreme return outliers (data quality guard)
    df[TARGET_COL] = df[TARGET_COL].clip(-0.30, 0.30)

    # Need at least prev_return to be a meaningful row
    df = df.dropna(subset=["prev_return"])

    # Fill any remaining NaNs in feature cols with 0
    df[FEATURE_COLS] = df[FEATURE_COLS].fillna(0)

    after = len(df)
    logger.info(f"Cleanup: {before:,} → {after:,} rows (dropped {before - after:,} warmup/NaN rows)")

    # Summary stats per feature
    stats = df[FEATURE_COLS].describe().T
    stats_path = FEATURES_DIR / "features_daily_stats.csv"
    stats.to_csv(stats_path)
    logger.info(f"Feature stats saved: {stats_path}")

    # Select only needed columns for the final feature file
    final_cols = ID_COLS + FEATURE_COLS + [TARGET_COL]
    df = df[final_cols].reset_index(drop=True)

    return df


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3.G — MAIN ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def run_feature_engineering(sentiment_df: pd.DataFrame = None) -> pd.DataFrame:
    """
    Runs the full Module 3 pipeline end-to-end.

    Steps:
      1. Load sentiment data from Module 2
      2. Collapse to daily level (one row per ticker per day)
      3. Add rolling sentiment features
      4. Add lagged return features
      5. Add technical indicators (MA5, MA20, RSI-14)
      6. Add NIFTY 50 market regime features
      7. Finalize and save

    Returns
    -------
    ML-ready DataFrame with all features + target.
    Saved to data/features/features.parquet
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        handlers=[logging.StreamHandler()],
    )

    logger.info("=" * 65)
    logger.info("MODULE 3 — FEATURE ENGINEERING")
    logger.info("=" * 65)

    # ── Step 1: Load ─────────────────────────────────────────────────────
    if sentiment_df is None:
        path = PROCESSED_DIR / "sentiment_data.parquet"
        logger.info(f"\n[1/6] Loading sentiment data from {path}...")
        sentiment_df = pd.read_parquet(path)
    else:
        logger.info("\n[1/6] Using provided sentiment DataFrame...")
    logger.info(f"      {len(sentiment_df):,} rows, {sentiment_df['ticker'].nunique()} tickers")

    # ── Step 2: Collapse to daily ─────────────────────────────────────────
    logger.info("\n[2/6] Collapsing to daily level...")
    df = collapse_to_daily(sentiment_df)

    # ── Step 3: Sentiment features ────────────────────────────────────────
    logger.info("\n[3/6] Adding rolling sentiment features...")
    df = add_sentiment_features(df)

    # ── Step 4: Return features ───────────────────────────────────────────
    logger.info("\n[4/6] Adding lagged return features...")
    df = add_return_features(df)

    # ── Step 5: Technical indicators ──────────────────────────────────────
    logger.info("\n[5/6] Adding technical indicators (MA5, MA20, RSI-14, Volume)...")
    df = add_technical_features(df)

    # ── Step 6: NIFTY 50 market regime ────────────────────────────────────
    logger.info("\n[6/6] Adding NIFTY 50 market regime features...")
    df = add_nifty_features(df)

    # ── Finalize ──────────────────────────────────────────────────────────
    logger.info("\nFinalizing feature matrix...")
    df = finalize_features(df)

    # ── Save ──────────────────────────────────────────────────────────────
    out_path = FEATURES_DIR / "features.parquet"
    df.to_parquet(out_path, index=False)

    # ── Summary ───────────────────────────────────────────────────────────
    logger.info("\n" + "=" * 65)
    logger.info("MODULE 3 COMPLETE")
    logger.info(f"  Rows              : {len(df):,}")
    logger.info(f"  Tickers           : {df['ticker'].nunique()}")
    logger.info(f"  Features          : {len(FEATURE_COLS)}")
    logger.info(f"  Date range        : {df['date'].min().date()} -> {df['date'].max().date()}")
    logger.info(f"  Target mean       : {df[TARGET_COL].mean():.6f}")
    logger.info(f"  Target std        : {df[TARGET_COL].std():.6f}")
    logger.info(f"  Output            : {out_path}")
    logger.info("=" * 65)

    return df


if __name__ == "__main__":
    df = run_feature_engineering()
    print("\nFeature matrix sample:")
    print(df[["ticker", "date", "daily_sentiment_score",
              "rsi_14", "ma5_ma20_ratio", "nifty_above_ma20",
              "next_day_return"]].head(10).to_string(index=False))
    print(f"\nShape: {df.shape}")
    print(f"Features: {FEATURE_COLS}")
