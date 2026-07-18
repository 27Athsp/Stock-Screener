"""
MODULE 2: NLP SENTIMENT ENGINE
===============================
Scores every headline using two models and produces a single ensemble score.

Pipeline:
  1. VADER   — rule-based, instant, no download needed.
               Compound score in [-1, +1].
  2. FinBERT — ProsusAI/finbert (HuggingFace).
               Financial-domain transformer → positive / negative / neutral.
               Mapped to [-1, +1]: positive=+score, negative=-score, neutral=0.
  3. Ensemble — weighted average (config: VADER_WEIGHT=0.35, FINBERT_WEIGHT=0.65).

GPU support: auto-detects CUDA when USE_GPU=True in config.py; falls back to CPU.
Caching:    FinBERT scores are cached to data/processed/finbert_cache.parquet
            so expensive inference only runs once. Subsequent runs load from cache.

Outputs (added as columns to the merged DataFrame):
  vader_score                  per-headline VADER compound [-1, +1]
  finbert_score                per-headline FinBERT score  [-1, +1]
  headline_sentiment_score     ensemble of the two above   [-1, +1]
  daily_sentiment_score        mean ensemble score per (ticker, date)
  daily_sentiment_positive_pct fraction of positive headlines per (ticker, date)
  daily_sentiment_volatility   std of headline scores per (ticker, date)

Saved to: data/processed/sentiment_data.parquet
"""

import sys
import logging
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import (
    PROCESSED_DIR, RAW_DIR,
    USE_GPU, FINBERT_MODEL_NAME, FINBERT_BATCH_SIZE,
    VADER_WEIGHT, FINBERT_WEIGHT,
)

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2.A — DEVICE SETUP
# ══════════════════════════════════════════════════════════════════════════════

def get_device():
    """Returns torch device based on USE_GPU flag and hardware availability."""
    import torch
    if USE_GPU and torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info(f"FinBERT running on GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        if USE_GPU:
            logger.info("CUDA not available — FinBERT running on CPU.")
        else:
            logger.info("USE_GPU=False — FinBERT running on CPU.")
    return device


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2.B — VADER SCORER
# ══════════════════════════════════════════════════════════════════════════════

def score_vader(headlines: pd.Series) -> pd.Series:
    """
    Scores headlines using VADER SentimentIntensityAnalyzer.
    Returns compound score in [-1, +1] for each headline.
    Positive > 0.05, Negative < -0.05, Neutral in between.
    """
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    logger.info("Running VADER scorer...")
    sia = SentimentIntensityAnalyzer()

    scores = headlines.fillna("").apply(
        lambda text: sia.polarity_scores(str(text))["compound"]
    )
    logger.info(
        f"VADER done — mean: {scores.mean():.4f}, "
        f"positive: {(scores > 0.05).mean()*100:.1f}%, "
        f"negative: {(scores < -0.05).mean()*100:.1f}%"
    )
    return scores


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2.C — FINBERT SCORER
# ══════════════════════════════════════════════════════════════════════════════

def _load_finbert(device):
    """Loads FinBERT tokenizer and model from HuggingFace hub."""
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import torch

    logger.info(f"Loading FinBERT model: {FINBERT_MODEL_NAME} ...")
    tokenizer = AutoTokenizer.from_pretrained(FINBERT_MODEL_NAME)
    model     = AutoModelForSequenceClassification.from_pretrained(FINBERT_MODEL_NAME)
    model     = model.to(device)
    model.eval()
    logger.info("FinBERT model loaded.")
    return tokenizer, model


def _finbert_batch(texts: List[str], tokenizer, model, device) -> List[float]:
    """
    Runs FinBERT inference on a batch of texts.
    FinBERT label order: positive=0, negative=1, neutral=2
    Maps to scalar: positive → +prob, negative → -prob, neutral → 0
    """
    import torch

    inputs = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        probs   = torch.softmax(outputs.logits, dim=-1).cpu().numpy()

    # probs shape: (batch_size, 3) — [positive, negative, neutral]
    scores = []
    for p in probs:
        score = float(p[0]) - float(p[1])   # positive_prob - negative_prob
        scores.append(round(score, 6))
    return scores


def score_finbert(headlines: pd.Series) -> pd.Series:
    """
    Scores headlines using FinBERT in batches.
    Returns score in [-1, +1] for each headline.
    Results are cached to data/processed/finbert_cache.parquet.
    On re-run: only scores new/unseen headlines, merges with cache.
    """
    cache_path = PROCESSED_DIR / "finbert_cache.parquet"

    # ── Load existing cache ────────────────────────────────────────────────
    if cache_path.exists():
        cache = pd.read_parquet(cache_path)
        cached_headlines = set(cache["headline"].tolist())
        logger.info(f"FinBERT cache loaded: {len(cache):,} entries")
    else:
        cache = pd.DataFrame(columns=["headline", "finbert_score"])
        cached_headlines = set()

    # ── Find headlines not yet scored ──────────────────────────────────────
    unique_headlines  = headlines.fillna("").unique()
    to_score          = [h for h in unique_headlines if h not in cached_headlines]
    logger.info(f"FinBERT: {len(unique_headlines):,} unique headlines, "
                f"{len(to_score):,} not yet cached")

    # ── Run inference on new headlines ─────────────────────────────────────
    if to_score:
        device            = get_device()
        tokenizer, model  = _load_finbert(device)
        new_scores        = []

        total_batches = (len(to_score) + FINBERT_BATCH_SIZE - 1) // FINBERT_BATCH_SIZE
        for i in range(0, len(to_score), FINBERT_BATCH_SIZE):
            batch      = to_score[i : i + FINBERT_BATCH_SIZE]
            batch_num  = i // FINBERT_BATCH_SIZE + 1
            scores     = _finbert_batch(batch, tokenizer, model, device)
            new_scores.extend(scores)

            if batch_num % 10 == 0 or batch_num == total_batches:
                logger.info(f"  FinBERT batch {batch_num}/{total_batches} done")

        new_cache = pd.DataFrame({
            "headline":      to_score,
            "finbert_score": new_scores,
        })
        cache = pd.concat([cache, new_cache], ignore_index=True).drop_duplicates("headline")
        cache.to_parquet(cache_path, index=False)
        logger.info(f"FinBERT cache updated: {len(cache):,} entries → {cache_path}")

    # ── Map scores back to original series (preserving order) ─────────────
    score_map    = dict(zip(cache["headline"], cache["finbert_score"]))
    result       = headlines.fillna("").map(score_map).fillna(0.0)

    logger.info(
        f"FinBERT done — mean: {result.mean():.4f}, "
        f"positive: {(result > 0.05).mean()*100:.1f}%, "
        f"negative: {(result < -0.05).mean()*100:.1f}%"
    )
    return result


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2.D — ENSEMBLE
# ══════════════════════════════════════════════════════════════════════════════

def ensemble_scores(vader: pd.Series, finbert: pd.Series) -> pd.Series:
    """
    Weighted ensemble: VADER_WEIGHT * vader + FINBERT_WEIGHT * finbert.
    Both inputs are in [-1, +1]; output is also in [-1, +1].
    FinBERT is weighted higher (0.65) as it is trained on financial text.
    """
    ensemble = VADER_WEIGHT * vader + FINBERT_WEIGHT * finbert
    # Clip to [-1, +1] in case of floating point drift
    ensemble = ensemble.clip(-1.0, 1.0)
    logger.info(
        f"Ensemble done — mean: {ensemble.mean():.4f}, "
        f"positive: {(ensemble > 0.05).mean()*100:.1f}%, "
        f"negative: {(ensemble < -0.05).mean()*100:.1f}%"
    )
    return ensemble


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2.E — DAILY AGGREGATION
# ══════════════════════════════════════════════════════════════════════════════

def aggregate_daily_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregates headline-level scores to one row per (ticker, date).

    New columns:
      daily_sentiment_score        mean ensemble score for the day
      daily_sentiment_positive_pct fraction of headlines with score > 0.05
      daily_sentiment_volatility   std of headline scores (signal uncertainty)
      daily_headline_count         number of headlines that day
    """
    agg = (
        df.groupby(["ticker", "date"])
        .agg(
            daily_sentiment_score       =("headline_sentiment_score", "mean"),
            daily_sentiment_positive_pct=("headline_sentiment_score",
                                          lambda x: (x > 0.05).mean()),
            daily_sentiment_volatility  =("headline_sentiment_score", "std"),
            daily_headline_count        =("headline_sentiment_score", "count"),
        )
        .reset_index()
    )
    # std is NaN when only 1 headline → fill with 0 (no uncertainty)
    agg["daily_sentiment_volatility"] = agg["daily_sentiment_volatility"].fillna(0.0)

    logger.info(
        f"Daily aggregation: {len(agg):,} (ticker, date) pairs — "
        f"avg {agg['daily_headline_count'].mean():.1f} headlines/day/ticker"
    )
    return agg


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2.F — MAIN ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def run_sentiment_engine(merged_df: pd.DataFrame = None) -> pd.DataFrame:
    """
    Runs the full Module 2 pipeline end-to-end.

    Steps:
      1. Load merged data from Phase 1 (or accept as argument)
      2. Score all headlines with VADER
      3. Score all headlines with FinBERT (cached)
      4. Compute ensemble score
      5. Aggregate to daily scores per ticker
      6. Merge daily scores back onto headline-level data
      7. Save to data/processed/sentiment_data.parquet

    Returns
    -------
    DataFrame with all original columns plus sentiment columns.
    Ready for Module 3 (Feature Engineering).
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        handlers=[logging.StreamHandler()],
    )

    logger.info("=" * 65)
    logger.info("MODULE 2 — NLP SENTIMENT ENGINE")
    logger.info("=" * 65)

    # ── Step 1: Load data ─────────────────────────────────────────────────
    if merged_df is None:
        merged_path = RAW_DIR / "merged_data.parquet"
        logger.info(f"\n[1/5] Loading merged data from {merged_path}...")
        merged_df = pd.read_parquet(merged_path)
    else:
        logger.info("\n[1/5] Using provided merged DataFrame...")

    logger.info(f"      {len(merged_df):,} rows, {merged_df['ticker'].nunique()} tickers")

    # ── Step 2: VADER ─────────────────────────────────────────────────────
    logger.info("\n[2/5] Scoring with VADER...")
    merged_df["vader_score"] = score_vader(merged_df["headline"])

    # ── Step 3: FinBERT ───────────────────────────────────────────────────
    logger.info("\n[3/5] Scoring with FinBERT (cached)...")
    merged_df["finbert_score"] = score_finbert(merged_df["headline"])

    # ── Step 4: Ensemble ──────────────────────────────────────────────────
    logger.info("\n[4/5] Computing ensemble score...")
    merged_df["headline_sentiment_score"] = ensemble_scores(
        merged_df["vader_score"],
        merged_df["finbert_score"],
    )

    # ── Step 5: Daily aggregation + merge back ────────────────────────────
    logger.info("\n[5/5] Aggregating to daily sentiment per ticker...")
    daily_df  = aggregate_daily_sentiment(merged_df)
    result_df = merged_df.merge(daily_df, on=["ticker", "date"], how="left")

    # ── Save ──────────────────────────────────────────────────────────────
    out_path = PROCESSED_DIR / "sentiment_data.parquet"
    result_df.to_parquet(out_path, index=False)

    # ── Summary ───────────────────────────────────────────────────────────
    logger.info("\n" + "=" * 65)
    logger.info("MODULE 2 COMPLETE")
    logger.info(f"  Rows                : {len(result_df):,}")
    logger.info(f"  Tickers             : {result_df['ticker'].nunique()}")
    logger.info(f"  VADER mean score    : {result_df['vader_score'].mean():.4f}")
    logger.info(f"  FinBERT mean score  : {result_df['finbert_score'].mean():.4f}")
    logger.info(f"  Ensemble mean score : {result_df['headline_sentiment_score'].mean():.4f}")
    logger.info(f"  % Positive headlines: {(result_df['headline_sentiment_score'] > 0.05).mean()*100:.1f}%")
    logger.info(f"  % Negative headlines: {(result_df['headline_sentiment_score'] < -0.05).mean()*100:.1f}%")
    logger.info(f"  Output saved to     : {out_path}")
    logger.info("=" * 65)

    return result_df


# ── Run directly ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = run_sentiment_engine()
    print("\nSample output:")
    cols = ["date", "ticker", "vader_score",
            "finbert_score", "headline_sentiment_score", "daily_sentiment_score"]
    print(df[cols].head(10).to_string(index=False))
