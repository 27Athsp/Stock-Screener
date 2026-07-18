"""
MODULE: SWING TRADE SCANNER
============================
Identifies stocks suitable for a 15–30 day holding period
using technical analysis + multi-day sentiment signals.

Swing scoring framework:
  - Trend alignment    (30%): price above key MAs, MA slope positive
  - Entry quality      (25%): RSI in sweet spot, near support
  - Sentiment          (25%): multi-day positive news sentiment
  - Volume quality     (20%): consistent above-average volume

Setup categories:
  BULLISH PULLBACK     — Uptrend, price dipped, RSI recovering
  BREAKOUT SETUP       — Price near resistance, high volume, bullish news
  ACCUMULATION PHASE   — Tight range, rising volume, positive sentiment
  OVERSOLD RECOVERY    — RSI oversold, sentiment turning positive
  MOMENTUM CONTINUATION— Strong trend, RSI 50-65, consistent news
"""

import sys
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import RAW_DIR

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION A — TECHNICAL INDICATORS FOR SWING
# ══════════════════════════════════════════════════════════════════════════════

def _wilder_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain  = delta.clip(lower=0)
    loss  = (-delta).clip(lower=0)
    avg_g = gain.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    avg_l = loss.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    rs = avg_g / avg_l.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _atr(high, low, close, period=14):
    """Average True Range."""
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low  - prev_close).abs()
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1/period, min_periods=period, adjust=False).mean()


def compute_swing_indicators(grp: pd.DataFrame) -> pd.DataFrame:
    """
    Computes all swing-specific indicators for a single ticker's price history.
    """
    g = grp.sort_values("date").copy()
    c = g["price_close"]
    h = g["price_high"]   if "price_high"  in g.columns else c
    l = g["price_low"]    if "price_low"   in g.columns else c
    v = g["volume"]

    # Moving averages
    g["ma10"]  = c.rolling(10,  min_periods=7).mean()
    g["ma20"]  = c.rolling(20,  min_periods=12).mean()
    g["ma50"]  = c.rolling(50,  min_periods=30).mean()
    g["ema9"]  = c.ewm(span=9,  min_periods=5, adjust=False).mean()

    # RSI
    g["rsi_14"] = _wilder_rsi(c, 14)

    # ATR (volatility measure)
    g["atr_14"] = _atr(h, l, c, 14)
    g["atr_pct"] = g["atr_14"] / c.replace(0, np.nan)    # ATR as % of price

    # Trend indicators
    g["price_vs_ma20"] = c / g["ma20"].replace(0, np.nan)
    g["price_vs_ma50"] = c / g["ma50"].replace(0, np.nan)
    g["ma20_slope"]    = (g["ma20"] - g["ma20"].shift(5)) / g["ma20"].shift(5).replace(0, np.nan)
    g["ma10_above_ma20"] = (g["ma10"] > g["ma20"]).astype(float)

    # Price momentum
    g["return_5d"]  = c.pct_change(5)
    g["return_10d"] = c.pct_change(10)
    g["return_20d"] = c.pct_change(20)

    # Volume
    g["vol_ma20"]      = v.rolling(20, min_periods=10).mean()
    g["vol_ratio"]     = v / g["vol_ma20"].replace(0, np.nan)
    g["vol_consistency"]= v.rolling(5, min_periods=3).std() / g["vol_ma20"].replace(0, np.nan)

    # 52-week range position (needs full history)
    w52_high = c.rolling(252, min_periods=60).max()
    w52_low  = c.rolling(252, min_periods=60).min()
    rng = (w52_high - w52_low).replace(0, np.nan)
    g["pct_from_52w_high"] = (c - w52_high) / rng         # 0=at high, negative=below
    g["pct_of_52w_range"]  = (c - w52_low)  / rng         # 0=at low, 1=at high

    # Bollinger bands (20,2)
    g["bb_mid"]  = g["ma20"]
    g["bb_std"]  = c.rolling(20, min_periods=10).std()
    g["bb_upper"]= g["bb_mid"] + 2 * g["bb_std"]
    g["bb_lower"]= g["bb_mid"] - 2 * g["bb_std"]
    g["bb_pos"]  = (c - g["bb_lower"]) / (g["bb_upper"] - g["bb_lower"]).replace(0, np.nan)

    return g


# ══════════════════════════════════════════════════════════════════════════════
# SECTION B — SWING SCORE COMPUTATION
# ══════════════════════════════════════════════════════════════════════════════

def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def compute_swing_score(row: pd.Series, sentiment_row: pd.Series = None) -> dict:
    """
    Scores a single stock row for swing-trade suitability.
    Returns score (0–100) and component breakdown.
    """
    rsi       = float(row.get("rsi_14",    50) or 50)
    ma20_sl   = float(row.get("ma20_slope", 0) or 0)
    p_vs_ma20 = float(row.get("price_vs_ma20", 1) or 1)
    p_vs_ma50 = float(row.get("price_vs_ma50", 1) or 1)
    ma_cross  = float(row.get("ma10_above_ma20", 0) or 0)
    ret5d     = float(row.get("return_5d",  0) or 0)
    ret20d    = float(row.get("return_20d", 0) or 0)
    vol_ratio = float(row.get("vol_ratio",  1) or 1)
    vol_cons  = float(row.get("vol_consistency", 0.5) or 0.5)
    pct_52w   = float(row.get("pct_of_52w_range", 0.5) or 0.5)
    bb_pos    = float(row.get("bb_pos", 0.5) or 0.5)
    atr_pct   = float(row.get("atr_pct", 0.02) or 0.02)

    # ── Trend score (0–1) ─────────────────────────────────────────────
    # Positive MA slope, price above MA20, MA10 > MA20
    trend = (
        0.4 * _sigmoid(ma20_sl * 100)        # MA20 sloping up
        + 0.3 * min(max((p_vs_ma20 - 0.97) / 0.1, 0), 1)  # price above MA20
        + 0.2 * ma_cross                      # MA10 above MA20
        + 0.1 * min(max((p_vs_ma50 - 0.97) / 0.1, 0), 1)  # above MA50
    )

    # ── Entry quality score (0–1) ─────────────────────────────────────
    # Sweet spot: RSI 35–60, not overbought, not at BB top
    # RSI sweet spot: 40-60 = ideal for swing entry
    if 35 <= rsi <= 55:
        rsi_score = 1.0
    elif 30 <= rsi < 35 or 55 < rsi <= 65:
        rsi_score = 0.7
    elif 25 <= rsi < 30 or 65 < rsi <= 70:
        rsi_score = 0.4
    else:
        rsi_score = 0.1   # severely oversold or overbought

    # BB position: avoid tops (> 0.85), favour midzone (0.3-0.7)
    if 0.25 <= bb_pos <= 0.65:
        bb_score = 1.0
    elif bb_pos < 0.25:
        bb_score = 0.7     # near lower band — potential support
    elif 0.65 < bb_pos <= 0.85:
        bb_score = 0.5
    else:
        bb_score = 0.2     # near or above upper band — extended

    # 52-week range position: avoid > 90% of range (near 52w high)
    if pct_52w <= 0.5:
        range_score = 0.9
    elif pct_52w <= 0.75:
        range_score = 0.7
    elif pct_52w <= 0.88:
        range_score = 0.5
    else:
        range_score = 0.2  # too close to 52w high

    entry = 0.5 * rsi_score + 0.3 * bb_score + 0.2 * range_score

    # ── Volume quality score (0–1) ────────────────────────────────────
    # Above-average volume but consistent (not just single spike)
    vol_above = min(max((vol_ratio - 0.8) / 0.7, 0), 1.0)
    vol_stable = max(1 - vol_cons, 0)   # lower volatility = more consistent
    volume = 0.6 * vol_above + 0.4 * vol_stable

    # ── Sentiment score (0–1) ─────────────────────────────────────────
    sent_score = 0.0
    if sentiment_row is not None:
        sent_3d  = float(sentiment_row.get("rolling_sentiment_3d",  0) or 0)
        sent_7d  = float(sentiment_row.get("rolling_sentiment_7d",  0) or 0)
        sent_mom = float(sentiment_row.get("sentiment_momentum",    0) or 0)
        n_news   = float(sentiment_row.get("daily_headline_count",  0) or 0)

        # Normalize to 0-1
        sent_level = _sigmoid(sent_3d * 3)      # 0.5 at neutral
        sent_trend = _sigmoid(sent_mom * 5)
        news_bonus = min(n_news / 5, 1.0)       # more articles = more signal

        sent_score = 0.5 * sent_level + 0.3 * sent_trend + 0.2 * news_bonus

    # ── Volatility penalty ────────────────────────────────────────────
    # Penalize extremely high volatility (not suitable for swing)
    if atr_pct > 0.05:
        vol_penalty = 0.7
    elif atr_pct > 0.035:
        vol_penalty = 0.85
    else:
        vol_penalty = 1.0

    # ── Composite score ───────────────────────────────────────────────
    composite = (
        0.30 * trend
        + 0.25 * entry
        + 0.25 * sent_score
        + 0.20 * volume
    ) * vol_penalty * 100   # scale to 0-100

    return {
        "swing_score":  round(composite, 1),
        "trend_score":  round(trend * 100, 1),
        "entry_score":  round(entry * 100, 1),
        "sentiment_sc": round(sent_score * 100, 1),
        "volume_sc":    round(volume * 100, 1),
    }


# ══════════════════════════════════════════════════════════════════════════════
# SECTION C — SETUP CLASSIFICATION
# ══════════════════════════════════════════════════════════════════════════════

def classify_setup(row: pd.Series) -> tuple:
    """Returns (setup_name, setup_description) for a stock."""
    rsi      = float(row.get("rsi_14",    50) or 50)
    ret5d    = float(row.get("return_5d",  0) or 0)
    ret20d   = float(row.get("return_20d", 0) or 0)
    bb_pos   = float(row.get("bb_pos",   0.5) or 0.5)
    ma_cross = float(row.get("ma10_above_ma20", 0) or 0)
    vol_ratio= float(row.get("vol_ratio",  1) or 1)

    # Classify based on pattern
    if rsi < 35 and ret5d < -0.03:
        return ("OVERSOLD RECOVERY",
                "RSI deeply oversold with recent price weakness — potential snap-back",
                "recovery")

    if ma_cross == 1 and ret20d > 0.05 and ret5d < 0.01:
        return ("BULLISH PULLBACK",
                "Uptrend intact (MA10>MA20), recent 5d dip creates entry opportunity",
                "pullback")

    if vol_ratio > 1.8 and bb_pos > 0.6 and rsi > 50:
        return ("BREAKOUT SETUP",
                "Volume surge with price approaching upper range — breakout watch",
                "breakout")

    if 40 <= rsi <= 60 and ret20d > 0.03 and vol_ratio >= 1.1:
        return ("MOMENTUM CONTINUATION",
                "Steady uptrend with RSI in healthy zone — trend likely to continue",
                "momentum")

    if bb_pos < 0.35 and vol_ratio > 1.2:
        return ("ACCUMULATION PHASE",
                "Price near lower Bollinger band with rising volume — institutional buying",
                "accumulation")

    return ("NEUTRAL SETUP",
            "No dominant pattern — wait for clearer signal",
            "neutral")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION D — MAIN SCANNER
# ══════════════════════════════════════════════════════════════════════════════

def run_swing_scan(price_df: pd.DataFrame = None,
                   features_df: pd.DataFrame = None,
                   top_n: int = 20) -> list:
    """
    Runs the swing trade scanner.

    Parameters
    ----------
    price_df    : recent OHLCV data (if None, loads from raw/price_data.parquet)
    features_df : sentiment + features (if None, loads from features/features.parquet)
    top_n       : how many candidates to return

    Returns
    -------
    list of dicts, sorted by swing_score descending
    """
    # ── Load data ────────────────────────────────────────────────────────
    if price_df is None:
        raw_path = RAW_DIR / "price_data.parquet"
        if not raw_path.exists():
            logger.error("price_data.parquet not found")
            return []
        price_df = pd.read_parquet(raw_path)
        price_df["date"] = pd.to_datetime(price_df["date"])

    if features_df is None:
        feat_path = Path(__file__).parent.parent / "data" / "features" / "features.parquet"
        if feat_path.exists():
            features_df = pd.read_parquet(feat_path)
            features_df["date"] = pd.to_datetime(features_df["date"])
        else:
            features_df = pd.DataFrame()

    # ── Compute swing indicators per ticker ──────────────────────────────
    price_df = price_df.sort_values(["ticker","date"])
    # Only use last 260 days (1 year) for speed
    cutoff = price_df["date"].max() - pd.Timedelta(days=260)
    price_df = price_df[price_df["date"] >= cutoff]

    logger.info(f"Computing swing indicators for {price_df['ticker'].nunique()} tickers...")

    # pandas 2.x compatible: process each group, then concat
    chunks = []
    for ticker_val, grp in price_df.groupby("ticker"):
        try:
            result = compute_swing_indicators(grp)
            if "ticker" not in result.columns:
                result["ticker"] = ticker_val
            chunks.append(result)
        except Exception:
            continue
    if not chunks:
        return []
    enriched = pd.concat(chunks, ignore_index=True)

    # Get latest row per ticker
    enriched = enriched.sort_values("date")
    latest   = enriched.groupby("ticker").last().reset_index()

    # ── Get latest sentiment per ticker ──────────────────────────────────
    sentiment_latest = {}
    if not features_df.empty:
        sent_cols = ["ticker","date","daily_sentiment_score","rolling_sentiment_3d",
                     "rolling_sentiment_7d","sentiment_momentum","daily_headline_count",
                     "daily_sentiment_positive_pct"]
        avail = [c for c in sent_cols if c in features_df.columns]
        sent_recent = (
            features_df[avail].sort_values("date")
            .groupby("ticker", as_index=False)
            .last()
        )
        for _, r in sent_recent.iterrows():
            sentiment_latest[r["ticker"]] = r

    # ── Score + classify each stock ──────────────────────────────────────
    results = []
    for _, row in latest.iterrows():
        ticker = row["ticker"]
        sent_row = sentiment_latest.get(ticker)

        scores = compute_swing_score(row, sent_row)
        setup_name, setup_desc, setup_type = classify_setup(row)

        # Skip neutral with low score
        if setup_type == "neutral" and scores["swing_score"] < 45:
            continue

        # Build reason tags for swing
        reasons = []
        rsi = float(row.get("rsi_14", 50) or 50)
        ret5d = float(row.get("return_5d", 0) or 0)
        vol_r = float(row.get("vol_ratio", 1) or 1)
        ma_cross = float(row.get("ma10_above_ma20", 0) or 0)
        p_vs_ma20 = float(row.get("price_vs_ma20", 1) or 1)

        if rsi < 40:
            reasons.append({"label": f"RSI {rsi:.0f} oversold", "type": "technical"})
        elif rsi < 55:
            reasons.append({"label": f"RSI {rsi:.0f} good entry", "type": "technical"})
        if ma_cross:
            reasons.append({"label": "MA10 > MA20 uptrend", "type": "trend"})
        if ret5d > 0.02:
            reasons.append({"label": f"5d momentum +{ret5d:.1%}", "type": "momentum"})
        elif ret5d < -0.02:
            reasons.append({"label": f"5d dip {ret5d:.1%} — entry opp", "type": "entry"})
        if vol_r > 1.4:
            reasons.append({"label": f"Volume {vol_r:.1f}x avg", "type": "volume"})
        if sent_row is not None:
            s3d = float(sent_row.get("rolling_sentiment_3d", 0) or 0)
            if s3d > 0.3:
                reasons.append({"label": f"3d sentiment {s3d:.2f}", "type": "sentiment"})

        result = {
            "ticker":        ticker,
            "swing_score":   scores["swing_score"],
            "setup":         setup_name,
            "setup_desc":    setup_desc,
            "setup_type":    setup_type,
            "score_breakdown": {
                "trend":     scores["trend_score"],
                "entry":     scores["entry_score"],
                "sentiment": scores["sentiment_sc"],
                "volume":    scores["volume_sc"],
            },
            "technicals": {
                "rsi_14":         round(float(row.get("rsi_14",    50) or 50), 1),
                "return_5d":      round(float(row.get("return_5d",  0) or 0) * 100, 2),
                "return_20d":     round(float(row.get("return_20d", 0) or 0) * 100, 2),
                "price_vs_ma20":  round(float(row.get("price_vs_ma20", 1) or 1) * 100 - 100, 2),
                "vol_ratio":      round(float(row.get("vol_ratio",  1) or 1), 2),
                "atr_pct":        round(float(row.get("atr_pct",  0.02) or 0.02) * 100, 2),
                "bb_pos":         round(float(row.get("bb_pos",  0.5) or 0.5) * 100, 1),
                "price_close":    round(float(row.get("price_close", 0) or 0), 2),
                "pct_52w_range":  round(float(row.get("pct_of_52w_range", 0.5) or 0.5) * 100, 1),
            },
            "sentiment": {
                "score_3d": round(float(sent_row.get("rolling_sentiment_3d", 0) or 0), 3) if sent_row is not None else None,
                "score_7d": round(float(sent_row.get("rolling_sentiment_7d", 0) or 0), 3) if sent_row is not None else None,
                "momentum": round(float(sent_row.get("sentiment_momentum", 0) or 0), 3) if sent_row is not None else None,
                "n_articles": int(sent_row.get("daily_headline_count", 0) or 0) if sent_row is not None else 0,
            },
            "reason_tags": reasons[:4],
            "holding_period": "15–30 days",
        }
        results.append(result)

    # Sort by swing score
    results.sort(key=lambda x: x["swing_score"], reverse=True)
    logger.info(f"Swing scan complete: {len(results)} candidates, top={top_n}")
    return results[:top_n]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] — %(message)s")
    results = run_swing_scan(top_n=15)
    print(f"\nTop {len(results)} Swing Trade Candidates:\n")
    for r in results:
        print(f"  {r['ticker']:12s}  Score={r['swing_score']:5.1f}  "
              f"RSI={r['technicals']['rsi_14']:5.1f}  "
              f"5d={r['technicals']['return_5d']:+.2f}%  "
              f"Setup: {r['setup']}")
