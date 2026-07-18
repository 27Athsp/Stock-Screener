"""
MODULE 5: PORTFOLIO CONSTRUCTION ENGINE
=========================================
Each trading day selects the top-N stocks to trade based on model predictions,
applies filters, and assigns equal capital weights.

Selection logic (applied in order):
  1. Liquidity filter    — volume >= MIN_DAILY_VOLUME
  2. Sentiment filter    — daily_sentiment_score > 0  (positive news only)
  3. Confidence filter   — prediction_confidence >= CONFIDENCE_THRESHOLD
  4. Direction filter    — predicted_direction == 1   (model predicts up)
  5. Rank by predicted_return descending
  6. Select top TOP_N_STOCKS

Capital allocation:
  Equal weight across all selected stocks for that day.
  If fewer than TOP_N_STOCKS pass filters, equal-weight those that do.
  If zero stocks pass filters, that day is skipped (cash position).

Output columns added:
  selected          bool — True if this stock was selected that day
  weight            portfolio weight (1/N for selected, 0 otherwise)
  portfolio_return  weight × next_day_return for each row
"""

import sys
import logging
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import (
    FEATURES_DIR, TOP_N_STOCKS,
    CONFIDENCE_THRESHOLD, MIN_DAILY_VOLUME,
)

logger = logging.getLogger(__name__)


def build_daily_portfolio(day_df: pd.DataFrame) -> pd.DataFrame:
    """
    Selects stocks for a single trading day.
    Applies all filters then picks top-N by predicted_return.
    Returns the day_df with 'selected' and 'weight' columns added.
    """
    day_df = day_df.copy()
    day_df["selected"] = False
    day_df["weight"]   = 0.0

    # ── Apply filters ──────────────────────────────────────────────────────
    mask = (
        (day_df["volume"]                >= MIN_DAILY_VOLUME)    &
        (day_df["daily_sentiment_score"] >  0)                   &
        (day_df["prediction_confidence"] >= CONFIDENCE_THRESHOLD) &
        (day_df["predicted_direction"]   == 1)
    )
    candidates = day_df[mask]

    if candidates.empty:
        return day_df   # no stocks pass — cash day

    # ── Rank and select top N ──────────────────────────────────────────────
    top = candidates.nlargest(TOP_N_STOCKS, "predicted_return")
    n   = len(top)
    w   = 1.0 / n

    day_df.loc[top.index, "selected"] = True
    day_df.loc[top.index, "weight"]   = w

    return day_df


def run_portfolio_construction(predictions_df: pd.DataFrame = None,
                               features_df: pd.DataFrame = None) -> pd.DataFrame:
    """
    Runs portfolio construction for every trading day in the test set.

    Parameters
    ----------
    predictions_df : from Module 4 (data/features/predictions.parquet)
    features_df    : from Module 3 (data/features/features.parquet)
                     used to pull daily_sentiment_score and volume filters

    Returns
    -------
    DataFrame with all predictions + selection + weight columns.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    )
    logger.info("=" * 65)
    logger.info("MODULE 5 — PORTFOLIO CONSTRUCTION")
    logger.info("=" * 65)

    # ── Load data ─────────────────────────────────────────────────────────
    if predictions_df is None:
        predictions_df = pd.read_parquet(FEATURES_DIR / "predictions.parquet")
    if features_df is None:
        features_df = pd.read_parquet(FEATURES_DIR / "features.parquet")

    # Merge sentiment + volume filter columns from feature matrix
    filter_cols = ["ticker", "date", "daily_sentiment_score",
                   "volume", "daily_headline_count"]
    df = predictions_df.merge(
        features_df[filter_cols], on=["ticker", "date"], how="left"
    )

    logger.info(f"Trading days in test set : {df['date'].nunique()}")
    logger.info(f"Stocks per day (avg)     : {len(df) / df['date'].nunique():.1f}")
    logger.info(f"\nFilter thresholds:")
    logger.info(f"  Min volume             : {MIN_DAILY_VOLUME:,}")
    logger.info(f"  Min confidence         : {CONFIDENCE_THRESHOLD}")
    logger.info(f"  Sentiment              : > 0 (positive only)")
    logger.info(f"  Direction              : predicted up only")
    logger.info(f"  Top N per day          : {TOP_N_STOCKS}")

    # ── Build portfolio day by day ─────────────────────────────────────────
    results = []
    daily_stats = []

    for date, day_df in df.groupby("date"):
        day_result = build_daily_portfolio(day_df)
        results.append(day_result)

        selected = day_result[day_result["selected"]]
        daily_stats.append({
            "date":          date,
            "n_candidates":  int((
                (day_df["volume"] >= MIN_DAILY_VOLUME) &
                (day_df["daily_sentiment_score"] > 0) &
                (day_df["prediction_confidence"] >= CONFIDENCE_THRESHOLD) &
                (day_df["predicted_direction"] == 1)
            ).sum()),
            "n_selected":    len(selected),
            "avg_confidence":selected["prediction_confidence"].mean() if len(selected) else 0,
            "avg_predicted_return": selected["predicted_return"].mean() if len(selected) else 0,
        })

    portfolio_df = pd.concat(results, ignore_index=True)
    portfolio_df["portfolio_return"] = (
        portfolio_df["weight"] * portfolio_df["next_day_return"]
    )

    # ── Daily portfolio summary ────────────────────────────────────────────
    stats_df = pd.DataFrame(daily_stats)
    active_days = (stats_df["n_selected"] > 0).sum()
    cash_days   = (stats_df["n_selected"] == 0).sum()

    logger.info(f"\nPortfolio construction complete:")
    logger.info(f"  Active trading days    : {active_days} / {len(stats_df)}")
    logger.info(f"  Cash days (no signal)  : {cash_days}")
    logger.info(f"  Avg stocks selected/day: {stats_df['n_selected'].mean():.1f}")
    logger.info(f"  Avg candidate pool/day : {stats_df['n_candidates'].mean():.1f}")

    return portfolio_df, stats_df
