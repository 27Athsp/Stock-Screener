"""
MODULE: LIVE SCAN (rewritten for correctness)
==============================================
Fetches today's data, generates predictions for TOMORROW.
Uses saved ML models — no retraining needed (~5 min end-to-end).

Call:  python -m modules.module_live_scan
Or:    python run_daily_update.py
Or:    click "Run Scan" in the dashboard
"""

import sys, json, logging, pickle, warnings, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytz
import yfinance as yf

warnings.filterwarnings("ignore")
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from config import (
    MODELS_DIR, OUTPUTS_DIR, RAW_DIR, PROCESSED_DIR, FEATURES_DIR,
    VADER_WEIGHT, FINBERT_WEIGHT, TOP_N_STOCKS, MIN_DAILY_VOLUME,
    CONFIDENCE_THRESHOLD,
)

INITIAL_CAPITAL = 100_000
LIVE_DIR = ROOT / "data" / "live"
LIVE_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger(__name__)
IST    = pytz.timezone("Asia/Kolkata")


# ══════════════════════════════════════════════════════════════════════════════
# REASON TAGS
# ══════════════════════════════════════════════════════════════════════════════

_RULES = [
    ("daily_sentiment_score",        ">",  0.60, "Very bullish news",          "sentiment"),
    ("daily_sentiment_score",        ">",  0.30, "Positive sentiment",          "sentiment"),
    ("daily_sentiment_score",        "<", -0.10, "Negative news risk",          "warning"),
    ("daily_sentiment_positive_pct", ">",  0.80, "Mostly bullish articles",     "sentiment"),
    ("daily_headline_count",         ">",  5,    "{:.0f} articles today",       "news"),
    ("daily_headline_count",         ">",  2,    "{:.0f} articles today",       "news"),
    ("rsi_14",                       "<",  30,   "RSI oversold ({:.0f})",       "technical"),
    ("rsi_14",                       "<",  45,   "RSI recovering ({:.0f})",     "technical"),
    ("rsi_14",                       ">",  65,   "RSI overbought ({:.0f})",     "warning"),
    ("return_5d",                    ">",  0.05, "+{:.1%} over 5 days",         "momentum"),
    ("return_5d",                    ">",  0.02, "+{:.1%} over 5 days",         "momentum"),
    ("return_5d",                    "<", -0.04, "{:.1%} over 5 days",          "weakness"),
    ("volume_change",                ">",  1.80, "Volume surge {:.1f}x avg",    "volume"),
    ("volume_change",                ">",  1.30, "Volume {:.1f}x avg",          "volume"),
    ("ma5_ma20_ratio",               ">",  1.02, "MA5 > MA20 uptrend",          "trend"),
    ("price_vs_ma20",                ">",  1.05, "{:.1%} above MA20",           "momentum"),
    ("price_vs_ma20",                "<",  0.97, "{:.1%} below MA20",           "weakness"),
    ("nifty_above_ma20",             ">",  0,    "Market in uptrend",           "market"),
    ("rolling_sentiment_3d",         ">",  0.40, "3-day bullish trend",         "sentiment"),
    ("sentiment_momentum",           ">",  0.20, "Sentiment accelerating",      "sentiment"),
    ("prediction_confidence",        ">",  0.53, "High confidence {:.1%}",      "model"),
]

def generate_reason_tags(row: pd.Series, max_tags: int = 5) -> list:
    tags, seen = [], set()
    for feat, op, thresh, tmpl, typ in _RULES:
        val = row.get(feat) if hasattr(row, "get") else row[feat] if feat in row.index else None
        if val is None or (isinstance(val, float) and np.isnan(val)):
            continue
        val = float(val)
        if (val > thresh if op == ">" else val < thresh):
            if feat in seen:
                continue
            seen.add(feat)
            if sum(1 for t in tags if t["type"] == typ) >= 2 and typ != "model":
                continue
            try:
                label = tmpl.format(val)
            except Exception:
                label = tmpl
            tags.append({"label": label, "type": typ})
        if len(tags) >= max_tags:
            break
    if not any(t["type"] == "model" for t in tags):
        conf = row.get("prediction_confidence") if hasattr(row, "get") else None
        if conf is not None and not np.isnan(float(conf)):
            tags.append({"label": f"Confidence {float(conf):.1%}", "type": "model"})
    return tags[:max_tags]

def generate_reason_text(row: pd.Series) -> str:
    return " · ".join(t["label"] for t in generate_reason_tags(row, 3)) or "ML ensemble signal"


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — FRESH OHLCV
# ══════════════════════════════════════════════════════════════════════════════

def download_fresh_prices(tickers_df: pd.DataFrame, days: int = 90) -> pd.DataFrame:
    end   = datetime.now(IST)
    start = end - timedelta(days=days)
    yf_tickers = tickers_df["ticker_yf"].tolist()
    nse_map    = dict(zip(tickers_df["ticker_yf"], tickers_df["ticker_nse"]))

    logger.info(f"Downloading {len(yf_tickers)} tickers from yfinance ({days}d)...")
    raw = yf.download(
        yf_tickers,
        start=start.strftime("%Y-%m-%d"),
        end=end.strftime("%Y-%m-%d"),
        auto_adjust=True, progress=False, threads=True
    )
    if raw.empty:
        return pd.DataFrame()

    records = []
    for yf_tick in yf_tickers:
        try:
            if isinstance(raw.columns, pd.MultiIndex):
                sub = raw.xs(yf_tick, axis=1, level=1) if yf_tick in raw.columns.get_level_values(1) else None
            else:
                sub = raw
            if sub is None or sub.empty:
                continue
            sub = sub.reset_index()
            sub = sub.dropna(subset=["Close"])
            sub["ticker"] = f"{nse_map.get(yf_tick, yf_tick)}.NS"
            dates = pd.to_datetime(sub["Date"])
            sub["date"] = (dates.dt.tz_convert(None) if dates.dt.tz is not None else dates).dt.normalize()
            sub.rename(columns={"Open":"price_open","High":"price_high",
                                 "Low":"price_low","Close":"price_close","Volume":"volume"}, inplace=True)
            records.append(sub[["ticker","date","price_open","price_high",
                                 "price_low","price_close","volume"]])
        except Exception:
            continue

    if not records:
        return pd.DataFrame()
    df = pd.concat(records, ignore_index=True).sort_values(["ticker","date"]).reset_index(drop=True)
    logger.info(f"Got {len(df):,} price rows, latest date: {df['date'].max().date()}")
    return df


def download_nifty(days: int = 90) -> pd.DataFrame:
    end   = datetime.now(IST)
    start = end - timedelta(days=days)
    raw   = yf.download("^NSEI", start=start.strftime("%Y-%m-%d"),
                         end=end.strftime("%Y-%m-%d"), auto_adjust=True, progress=False)
    if raw.empty:
        return pd.DataFrame()
    # Newer yfinance (0.2.50+) returns MultiIndex columns even for single ticker —
    # flatten to price-type names (Close, Open, …) before any column access.
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw = raw.reset_index()
    # yfinance may return tz-aware DatetimeTZDtype; strip timezone safely.
    dates = pd.to_datetime(raw["Date"])
    raw["date"] = (dates.dt.tz_convert(None) if dates.dt.tz is not None else dates).dt.normalize()
    raw["nifty_close"] = raw["Close"].squeeze()   # ensure Series, not 1-col DataFrame
    return raw[["date","nifty_close"]].dropna().sort_values("date").reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — LIVE NEWS (Google News RSS — fastest & most reliable)
# ══════════════════════════════════════════════════════════════════════════════

def fetch_live_news(tickers_df: pd.DataFrame, workers: int = 6) -> pd.DataFrame:
    from modules.module1_data_ingestion import fetch_google_news_rss

    today = datetime.now(IST).date()
    rows  = []

    def _fetch(row):
        try:
            items = fetch_google_news_rss(row["ticker_nse"], row["company_name"])
            for it in items:
                it["ticker"] = f"{row['ticker_nse']}.NS"
            return items
        except Exception:
            return []

    logger.info(f"Fetching news for {len(tickers_df)} tickers (workers={workers})...")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(_fetch, row): row["ticker_nse"]
                   for _, row in tickers_df.iterrows()}
        for fut in as_completed(futures):
            try:
                rows.extend(fut.result())
            except Exception:
                pass

    if not rows:
        logger.warning("No news fetched")
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    # Parse pub_date and keep only today + yesterday
    import email.utils
    def parse_date(s):
        try:
            return email.utils.parsedate_to_datetime(str(s)).astimezone(IST)
        except Exception:
            return None

    df["parsed_date"] = df["pub_date"].apply(parse_date)
    df = df.dropna(subset=["parsed_date"])
    # Keep last 2 days of news (most recent for sentiment signal)
    cutoff = datetime.now(IST) - timedelta(days=2)
    df = df[df["parsed_date"] >= cutoff]

    # Trading session alignment: after 15:30 IST → count as next day
    cutoff_time = pd.Timestamp("15:30:00").time()
    df["trade_date"] = df["parsed_date"].apply(
        lambda dt: (dt + timedelta(days=1)).date() if dt.time() > cutoff_time else dt.date()
    )
    df["trade_date"] = pd.to_datetime(df["trade_date"])

    logger.info(f"Fetched {len(df):,} headlines for {df['ticker'].nunique()} tickers")
    return df[["ticker","headline","pub_date","parsed_date","trade_date","source"]]


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — SENTIMENT SCORING
# ══════════════════════════════════════════════════════════════════════════════

def score_live_sentiment(news_df: pd.DataFrame) -> pd.DataFrame:
    """Scores headlines and aggregates to daily ticker-level sentiment."""
    if news_df.empty:
        return pd.DataFrame()

    from modules.module2_sentiment import score_vader, score_finbert

    headlines = news_df["headline"].fillna("").astype(str)

    logger.info(f"Scoring {len(headlines)} headlines with VADER...")
    news_df = news_df.copy()
    news_df["vader_score"]   = score_vader(headlines).values

    logger.info("Scoring with FinBERT (cache speeds this up)...")
    try:
        news_df["finbert_score"] = score_finbert(headlines).values
    except Exception as e:
        logger.warning(f"FinBERT failed ({e}), using VADER only")
        news_df["finbert_score"] = news_df["vader_score"]

    news_df["ensemble"] = (VADER_WEIGHT * news_df["vader_score"] +
                           FINBERT_WEIGHT * news_df["finbert_score"])

    # Aggregate to (ticker, date)
    agg = (
        news_df.groupby(["ticker","trade_date"])
        .agg(
            daily_sentiment_score         = ("ensemble", "mean"),
            daily_sentiment_positive_pct  = ("ensemble", lambda x: (x > 0).mean()),
            daily_sentiment_volatility    = ("ensemble", "std"),
            daily_headline_count          = ("headline", "count"),
        )
        .reset_index()
        .rename(columns={"trade_date": "date"})
    )
    agg["daily_sentiment_volatility"] = agg["daily_sentiment_volatility"].fillna(0)
    return agg


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 — FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════

def _wilder_rsi(s: pd.Series, p: int = 14) -> pd.Series:
    d = s.diff()
    g = d.clip(lower=0).ewm(alpha=1/p, min_periods=p, adjust=False).mean()
    l = (-d).clip(lower=0).ewm(alpha=1/p, min_periods=p, adjust=False).mean()
    return 100 - 100 / (1 + g / l.replace(0, np.nan))


def build_features_latest(price_df: pd.DataFrame,
                           sentiment_df: pd.DataFrame,
                           nifty_df: pd.DataFrame) -> pd.DataFrame:
    """
    Builds all features for the LATEST available date per ticker.
    Returns one row per ticker (the most recent trading day).
    """
    if price_df.empty:
        return pd.DataFrame()

    price_df  = price_df.copy().sort_values(["ticker","date"])
    nifty_df  = nifty_df.copy().sort_values("date")

    # ── Price indicators ────────────────────────────────────────────────
    def _price_features(g):
        g = g.sort_values("date").copy()
        c = g["price_close"]
        g["prev_return"]    = c.pct_change()
        g["return_2d"]      = c.pct_change(2)
        g["return_5d"]      = c.pct_change(5)
        g["ma5"]            = c.rolling(5,  min_periods=3).mean()
        g["ma20"]           = c.rolling(20, min_periods=10).mean()
        g["ma5_ma20_ratio"] = g["ma5"] / g["ma20"].replace(0, np.nan)
        g["price_vs_ma20"]  = c / g["ma20"].replace(0, np.nan)
        g["rsi_14"]         = _wilder_rsi(c)
        g["volume_ma5"]     = g["volume"].rolling(5, min_periods=3).mean()
        g["volume_change"]  = g["volume"] / g["volume_ma5"].replace(0, np.nan)
        return g

    enriched = []
    for ticker_val, grp in price_df.groupby("ticker"):
        try:
            enriched.append(_price_features(grp))
        except Exception:
            pass
    if not enriched:
        return pd.DataFrame()
    price_df = pd.concat(enriched, ignore_index=True)

    # ── NIFTY features ──────────────────────────────────────────────────
    nifty_df["nifty_return"]     = nifty_df["nifty_close"].pct_change()
    nifty_df["nifty_ma5"]        = nifty_df["nifty_close"].rolling(5,  min_periods=3).mean()
    nifty_df["nifty_ma20"]       = nifty_df["nifty_close"].rolling(20, min_periods=10).mean()
    nifty_df["nifty_above_ma20"] = (nifty_df["nifty_close"] > nifty_df["nifty_ma20"]).astype(float)
    nifty_df["nifty_rsi"]        = _wilder_rsi(nifty_df["nifty_close"])

    price_df = price_df.merge(
        nifty_df[["date","nifty_return","nifty_ma5","nifty_above_ma20","nifty_rsi"]],
        on="date", how="left"
    )

    # ── Merge sentiment ─────────────────────────────────────────────────
    sent_cols = ["daily_sentiment_score","daily_sentiment_positive_pct",
                 "daily_sentiment_volatility","daily_headline_count"]

    if not sentiment_df.empty:
        sentiment_df = sentiment_df.copy()
        sentiment_df["date"] = pd.to_datetime(sentiment_df["date"])
        price_df = price_df.merge(sentiment_df, on=["ticker","date"], how="left")
    for col in sent_cols:
        if col not in price_df.columns:
            price_df[col] = 0.0

    price_df = price_df.sort_values(["ticker","date"])

    for col in sent_cols:
        price_df[col] = (
            price_df.groupby("ticker")[col]
            .transform(lambda x: x.ffill().fillna(0))
        )

    price_df["rolling_sentiment_3d"]  = price_df.groupby("ticker")["daily_sentiment_score"].transform(lambda x: x.rolling(3,  min_periods=1).mean())
    price_df["rolling_sentiment_7d"]  = price_df.groupby("ticker")["daily_sentiment_score"].transform(lambda x: x.rolling(7,  min_periods=1).mean())
    price_df["rolling_sentiment_14d"] = price_df.groupby("ticker")["daily_sentiment_score"].transform(lambda x: x.rolling(14, min_periods=1).mean())
    price_df["sentiment_momentum"]    = price_df["rolling_sentiment_3d"] - price_df["rolling_sentiment_7d"]
    price_df["sentiment_vol_7d"]      = price_df.groupby("ticker")["daily_sentiment_score"].transform(lambda x: x.rolling(7, min_periods=1).std().fillna(0))

    # ── Return latest row per ticker ────────────────────────────────────
    latest = price_df.groupby("ticker").last().reset_index()
    logger.info(f"Built features for {len(latest)} tickers, latest date: {price_df['date'].max().date()}")
    return latest


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 — MODEL INFERENCE
# ══════════════════════════════════════════════════════════════════════════════

def run_inference(features_df: pd.DataFrame) -> pd.DataFrame:
    for p in [MODELS_DIR / f"{m}.pkl" for m in ["rf_model","xgb_model","lr_model","scaler","feature_cols"]]:
        if not p.exists():
            raise FileNotFoundError(f"Missing: {p}. Run Module 4 first.")

    with open(MODELS_DIR/"rf_model.pkl",    "rb") as f: rf  = pickle.load(f)
    with open(MODELS_DIR/"xgb_model.pkl",   "rb") as f: xgb = pickle.load(f)
    with open(MODELS_DIR/"lr_model.pkl",    "rb") as f: lr  = pickle.load(f)
    with open(MODELS_DIR/"scaler.pkl",      "rb") as f: sc  = pickle.load(f)
    with open(MODELS_DIR/"feature_cols.pkl","rb") as f: fc  = pickle.load(f)

    df = features_df.copy()
    for col in fc:
        if col not in df.columns:
            df[col] = 0.0

    X    = sc.transform(df[fc].fillna(0))
    pred = (rf.predict(X) + xgb.predict(X)) / 2.0
    prob = lr.predict_proba(X)[:, 1]

    df["predicted_return"]     = pred
    df["direction_prob"]       = prob
    df["predicted_direction"]  = (prob > 0.5).astype(int)
    df["prediction_confidence"]= np.maximum(prob, 1 - prob)
    return df


# ══════════════════════════════════════════════════════════════════════════════
# STEP 6 — PORTFOLIO SELECTION
# ══════════════════════════════════════════════════════════════════════════════

def select_portfolio(df: pd.DataFrame) -> pd.DataFrame:
    mask = (
        (df["volume"].fillna(0)                  >= MIN_DAILY_VOLUME)  &
        (df["daily_sentiment_score"].fillna(-1)  >  0)                 &
        (df["prediction_confidence"].fillna(0)   >= CONFIDENCE_THRESHOLD) &
        (df["predicted_direction"].fillna(0)     == 1)
    )
    candidates = df[mask]
    if candidates.empty:
        logger.warning("No candidates passed all filters — relaxing confidence threshold")
        candidates = df[
            (df["volume"].fillna(0)             >= MIN_DAILY_VOLUME) &
            (df["predicted_direction"].fillna(0) == 1)
        ]
    top = candidates.nlargest(TOP_N_STOCKS, "predicted_return").copy()
    if not top.empty:
        top["weight"]           = 1.0 / len(top)
        top["capital_per_stock"] = INITIAL_CAPITAL * top["weight"]
    return top.reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 7 — UPDATE YESTERDAY'S ACTUALS
# ══════════════════════════════════════════════════════════════════════════════

def update_yesterday_actuals(price_df: pd.DataFrame) -> None:
    path = LIVE_DIR / "pick_history.parquet"
    if not path.exists():
        return
    history = pd.read_parquet(path)
    history["date"] = pd.to_datetime(history["date"])
    pending  = history[history["actual_return"].isna()].copy()
    if pending.empty:
        return

    price_df = price_df.copy()
    price_df["date"] = pd.to_datetime(price_df["date"])

    updated = 0
    for idx, row in pending.iterrows():
        tp = price_df[(price_df["ticker"] == row["ticker"]) &
                      (price_df["date"]   >  row["date"])].sort_values("date")
        if tp.empty:
            continue
        entry = tp.iloc[0]
        o, c  = entry["price_open"], entry["price_close"]
        if pd.notna(o) and pd.notna(c) and o > 0:
            history.at[idx, "actual_return"] = (c - o) / o
            history.at[idx, "entry_price"]   = o
            history.at[idx, "exit_price"]    = c
            history.at[idx, "result"]        = "WIN" if c > o else "LOSS"
            updated += 1

    history.to_parquet(path, index=False)
    if updated:
        logger.info(f"Updated {updated} pending actuals")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def run_live_scan(tickers_df: pd.DataFrame = None) -> dict:
    """
    Full daily scan.  Returns result dict + writes to data/live/.
    The 'picks' are predictions for TOMORROW based on TODAY's data.
    """
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s")

    scan_time = datetime.now(IST)
    scan_date = scan_time.strftime("%Y-%m-%d")
    logger.info(f"=== LIVE SCAN  {scan_date}  {scan_time.strftime('%H:%M IST')} ===")

    if tickers_df is None:
        from modules.module1_data_ingestion import get_ticker_universe
        tickers_df = get_ticker_universe()

    # ── 1. Fresh prices ──────────────────────────────────────────────────
    logger.info("[1/6] Downloading fresh prices...")
    price_df = download_fresh_prices(tickers_df, days=90)
    nifty_df = download_nifty(days=90)
    if price_df.empty:
        return {"error": "Price download failed", "date": scan_date}

    # ── 2. Update yesterday's actuals ────────────────────────────────────
    logger.info("[2/6] Updating previous-day actual returns...")
    update_yesterday_actuals(price_df)

    # ── 3. Today's news ──────────────────────────────────────────────────
    logger.info("[3/6] Fetching live news...")
    news_df = fetch_live_news(tickers_df, workers=6)

    # ── 4. Sentiment scoring ─────────────────────────────────────────────
    logger.info("[4/6] Scoring sentiment...")
    sentiment_df = score_live_sentiment(news_df) if not news_df.empty else pd.DataFrame()

    # ── 5. Build features ────────────────────────────────────────────────
    logger.info("[5/6] Building features...")
    features_df = build_features_latest(price_df, sentiment_df, nifty_df)
    if features_df.empty:
        return {"error": "Feature building failed", "date": scan_date}

    # ── 6. Inference + portfolio ─────────────────────────────────────────
    logger.info("[6/6] Running inference + portfolio selection...")
    try:
        preds_df = run_inference(features_df)
    except FileNotFoundError as e:
        return {"error": str(e), "date": scan_date}

    picks_df = select_portfolio(preds_df)

    # ── Build picks list ─────────────────────────────────────────────────
    picks = []
    for _, row in picks_df.iterrows():
        picks.append({
            "ticker":             str(row["ticker"]).replace(".NS", ""),
            "ticker_raw":         str(row["ticker"]),
            "predicted_return":   round(float(row["predicted_return"]), 6),
            "confidence":         round(float(row["prediction_confidence"]), 4),
            "direction_prob":     round(float(row["direction_prob"]), 4),
            "sentiment_score":    round(float(row.get("daily_sentiment_score", 0) or 0), 4),
            "headline_count":     int(row.get("daily_headline_count", 0) or 0),
            "rsi_14":             round(float(row.get("rsi_14", 50) or 50), 1),
            "return_5d":          round(float(row.get("return_5d", 0) or 0), 4),
            "volume_change":      round(float(row.get("volume_change", 1) or 1), 2),
            "price_close":        round(float(row.get("price_close", 0) or 0), 2),
            "volume":             int(row.get("volume", 0) or 0),
            "weight":             round(float(row.get("weight", 0.1)), 4),
            "capital_per_stock":  round(float(row.get("capital_per_stock", 10000)), 2),
            "reason_tags":        generate_reason_tags(row),
            "reason_text":        generate_reason_text(row),
            "actual_return":      None,
            "result":             "PENDING",
        })

    # ── Determine next trading day ───────────────────────────────────────
    latest_price_date = pd.to_datetime(price_df["date"].max()).date()
    from pandas.tseries.offsets import BDay
    next_trading_day  = (pd.Timestamp(latest_price_date) + BDay(1)).strftime("%Y-%m-%d")

    result = {
        "date":             scan_date,
        "scan_time":        scan_time.isoformat(),
        "scan_time_ist":    scan_time.strftime("%d %b %Y  %H:%M IST"),
        "for_date":         next_trading_day,   # predictions are FOR this date
        "latest_data_date": str(latest_price_date),
        "n_candidates":     len(preds_df),
        "n_picks":          len(picks),
        "picks":            picks,
        "avg_confidence":   round(float(picks_df["prediction_confidence"].mean()), 4) if not picks_df.empty else 0,
        "avg_predicted_return": round(float(picks_df["predicted_return"].mean()), 6) if not picks_df.empty else 0,
        "source":           "live",
    }

    # ── Persist ──────────────────────────────────────────────────────────
    with open(LIVE_DIR / "daily_picks.json", "w") as f:
        json.dump(result, f, indent=2, default=str)

    # Append to history
    if picks:
        hist_path = LIVE_DIR / "pick_history.parquet"
        new_rows  = pd.DataFrame([{
            "date": scan_date, "ticker": p["ticker_raw"],
            "predicted_return": p["predicted_return"],
            "confidence": p["confidence"], "sentiment_score": p["sentiment_score"],
            "reason_text": p["reason_text"],
            "actual_return": None, "entry_price": None, "exit_price": None, "result": "PENDING",
        } for p in picks])
        if hist_path.exists():
            existing = pd.read_parquet(hist_path)
            existing  = existing[existing["date"] != scan_date]
            combined  = pd.concat([existing, new_rows], ignore_index=True)
        else:
            combined = new_rows
        combined.to_parquet(hist_path, index=False)

    with open(LIVE_DIR / "last_update.json", "w") as f:
        json.dump({"timestamp": scan_time.isoformat(), "date": scan_date,
                   "for_date": next_trading_day}, f)

    logger.info(f"Scan complete: {len(picks)} picks for {next_trading_day}")
    for p in picks:
        logger.info(f"  {p['ticker']:12s}  pred={p['predicted_return']:+.3%}  conf={p['confidence']:.1%}  {p['reason_text']}")

    return result


if __name__ == "__main__":
    from modules.module1_data_ingestion import get_ticker_universe
    run_live_scan(get_ticker_universe())
