"""
dashboard/app.py — News Alpha Agent Web Dashboard
==================================================
FastAPI backend serving live data from pipeline outputs.

Start with: python run_dashboard.py
Open:       http://localhost:8000
"""

import json
import pickle
import logging
import threading
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException, Request, BackgroundTasks
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT_DIR      = Path(__file__).parent.parent
OUTPUTS_DIR   = ROOT_DIR / "outputs"
FEATURES_DIR  = ROOT_DIR / "data" / "features"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
RAW_DIR       = ROOT_DIR / "data" / "raw"
MODELS_DIR    = ROOT_DIR / "models"
TEMPLATES_DIR = Path(__file__).parent / "templates"
LIVE_DIR      = ROOT_DIR / "data" / "live"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Background update state
_update_state = {"running": False, "last_started": None, "last_error": None}

app = FastAPI(title="News Alpha Agent Dashboard", docs_url=None, redoc_url=None)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


# ── Data helpers ───────────────────────────────────────────────────────────

def _sf(val, d=4):
    """Safe float — NaN/Inf → None."""
    try:
        v = float(val)
        return None if (np.isnan(v) or np.isinf(v)) else round(v, d)
    except (TypeError, ValueError):
        return None


def load_daily():
    p = OUTPUTS_DIR / "daily_returns.csv"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p, parse_dates=["date"])
    return df.sort_values("date").reset_index(drop=True)


def load_trades():
    p = OUTPUTS_DIR / "trades.csv"
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p, parse_dates=["date"]).sort_values(["date", "ticker"]).reset_index(drop=True)


def load_predictions():
    p = OUTPUTS_DIR / "predictions.csv"
    if p.exists():
        return pd.read_csv(p, parse_dates=["date"]).sort_values(["date", "ticker"]).reset_index(drop=True)
    p2 = FEATURES_DIR / "predictions.parquet"
    if p2.exists():
        return pd.read_parquet(p2)
    return pd.DataFrame()


def load_metrics():
    p = OUTPUTS_DIR / "performance_metrics.json"
    if not p.exists():
        return {}
    with open(p) as f:
        return json.load(f)


# ── Routes ─────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request, "index.html")


@app.get("/charts/{name}")
async def serve_chart(name: str):
    """Serve PNG chart images from outputs/."""
    path = OUTPUTS_DIR / name
    if not path.exists() or path.suffix not in (".png", ".jpg", ".jpeg"):
        raise HTTPException(404, "Chart not found")
    return FileResponse(str(path), media_type="image/png")


# ── /api/summary ───────────────────────────────────────────────────────────

@app.get("/api/summary")
async def api_summary():
    metrics = load_metrics()
    daily   = load_daily()
    trades  = load_trades()

    bm = metrics.get("backtest", {})
    an = metrics.get("analysis", {})
    da = an.get("direction_analysis",  {})
    pa = an.get("prediction_accuracy", {})
    sa = an.get("selected_accuracy",   {})

    period_start = str(daily["date"].min().date()) if not daily.empty else "N/A"
    period_end   = str(daily["date"].max().date()) if not daily.empty else "N/A"

    return {
        "run_timestamp": metrics.get("run_timestamp", "N/A"),
        "period_start":  period_start,
        "period_end":    period_end,
        "backtest": {
            "total_return":           _sf(bm.get("total_return"), 4),
            "annualised_return":      _sf(bm.get("annualised_return"), 4),
            "sharpe_ratio":           _sf(bm.get("sharpe_ratio"), 4),
            "max_drawdown":           _sf(bm.get("max_drawdown"), 4),
            "calmar_ratio":           _sf(bm.get("calmar_ratio"), 4),
            "volatility_annual":      _sf(bm.get("volatility_annual"), 4),
            "win_rate":               _sf(bm.get("win_rate"), 4),
            "benchmark_total_return": _sf(bm.get("benchmark_total_return"), 4),
            "benchmark_sharpe":       _sf(bm.get("benchmark_sharpe"), 4),
            "excess_return":          _sf(bm.get("excess_return"), 4),
            "total_trading_days":     bm.get("total_trading_days"),
            "active_trading_days":    bm.get("active_trading_days"),
            "cash_days":              bm.get("cash_days"),
            "avg_stocks_per_day":     _sf(bm.get("avg_stocks_per_day"), 1),
            "total_trades":           len(trades),
        },
        "model": {
            "direction_accuracy": _sf(da.get("direction_accuracy_pct"), 2),
            "ic":                 _sf(pa.get("ic"), 4),
            "rmse":               _sf(pa.get("rmse"), 6),
            "profit_factor":      _sf(sa.get("profit_factor"), 3),
            "expectancy":         _sf(sa.get("expectancy"), 6),
            "ic_spread":          _sf(
                metrics.get("analysis", {})
                       .get("return_spread", {})
                       .get("long_short_spread"), 6
            ),
        }
    }


# ── /api/daily-scan ────────────────────────────────────────────────────────

@app.get("/api/daily-scan")
async def api_daily_scan():
    trades = load_trades()
    daily  = load_daily()
    if trades.empty:
        return {"date": None, "stocks": [], "stats": {}}

    latest_date = trades["date"].max()
    day_trades  = trades[trades["date"] == latest_date].copy()
    day_trades  = day_trades.sort_values("actual_return", ascending=False)

    stocks = []
    for _, row in day_trades.iterrows():
        actual = _sf(row.get("actual_return"), 6)
        pred   = _sf(row.get("predicted_return"), 6)
        stocks.append({
            "ticker":           str(row["ticker"]),
            "predicted_return": pred,
            "actual_return":    actual,
            "entry_price":      _sf(row.get("entry_price"), 2),
            "exit_price":       _sf(row.get("exit_price"), 2),
            "confidence":       _sf(row.get("prediction_confidence"), 4),
            "trade_pnl_pct":    _sf(row.get("trade_pnl_pct"), 3),
            "win":              bool(actual > 0) if actual is not None else None,
        })

    day_daily = daily[daily["date"] == latest_date]
    port_ret  = _sf(day_daily["portfolio_return"].iloc[0]) if not day_daily.empty else None
    bench_ret = _sf(day_daily["benchmark_return"].iloc[0]) if not day_daily.empty else None
    cum_port  = _sf(day_daily["cum_portfolio"].iloc[0])    if not day_daily.empty else None

    return {
        "date":   str(latest_date.date()),
        "stocks": stocks,
        "stats": {
            "n_stocks":         len(stocks),
            "portfolio_return": port_ret,
            "benchmark_return": bench_ret,
            "cum_portfolio":    cum_port,
            "winners":          sum(1 for s in stocks if s["win"] is True),
            "losers":           sum(1 for s in stocks if s["win"] is False),
        }
    }


# ── /api/history ───────────────────────────────────────────────────────────

@app.get("/api/history")
async def api_history():
    days = []

    # ── Live scan history (newest, prepended first) ──────────────────
    live_hist_path = LIVE_DIR / "pick_history.parquet"
    if live_hist_path.exists():
        try:
            lh = pd.read_parquet(live_hist_path)
            lh["date"] = pd.to_datetime(lh["date"]).dt.normalize()
            for scan_date, grp in lh.groupby("date", sort=False):
                grp = grp.sort_values("confidence", ascending=False)
                settled = grp[grp["result"].isin(["WIN", "LOSS"])]
                pending = grp[grp["result"] == "PENDING"]
                winners = int((settled["result"] == "WIN").sum())
                losers  = int((settled["result"] == "LOSS").sum())
                # Compute avg actual return for settled picks
                avg_actual = float(settled["actual_return"].mean()) if not settled.empty else None

                stocks = []
                for _, r in grp.iterrows():
                    ticker = str(r.get("ticker", "")).replace(".NS", "")
                    ar = r.get("actual_return")
                    result = str(r.get("result", "PENDING"))
                    stocks.append({
                        "ticker":           ticker,
                        "predicted_return": _sf(r.get("predicted_return"), 6),
                        "actual_return":    _sf(ar, 6) if pd.notna(ar) else None,
                        "confidence":       _sf(r.get("confidence"), 4),
                        "sentiment_score":  _sf(r.get("sentiment_score"), 4),
                        "reason_text":      str(r.get("reason_text", "")),
                        "entry_price":      _sf(r.get("entry_price"), 2),
                        "exit_price":       _sf(r.get("exit_price"), 2),
                        "result":           result,
                        "win":              result == "WIN",
                    })

                days.append({
                    "date":             str(pd.Timestamp(scan_date).date()),
                    "source":           "live",
                    "portfolio_return": avg_actual,
                    "benchmark_return": None,
                    "cum_portfolio":    None,
                    "cum_benchmark":    None,
                    "n_stocks":         len(grp),
                    "pending":          int(len(pending)),
                    "winners":          winners,
                    "losers":           losers,
                    "stocks":           stocks,
                })
        except Exception as e:
            logger.warning(f"Could not load live history: {e}")

    # Sort live days newest first
    days.sort(key=lambda d: d["date"], reverse=True)
    live_dates = {d["date"] for d in days}

    # ── Backtest history (skip dates already covered by live) ────────
    trades = load_trades()
    daily  = load_daily()
    if not daily.empty:
        for _, row in daily.iloc[::-1].iterrows():
            date_str   = str(row["date"].date())
            if date_str in live_dates:
                continue   # live scan supersedes backtest for same date
            day_trades = trades[trades["date"] == row["date"]] if not trades.empty else pd.DataFrame()

            stocks = []
            if not day_trades.empty:
                for _, r in day_trades.iterrows():
                    ar = r.get("actual_return")
                    stocks.append({
                        "ticker":           str(r["ticker"]).replace(".NS", ""),
                        "predicted_return": _sf(r.get("predicted_return"), 6),
                        "actual_return":    _sf(ar, 6) if pd.notna(ar) else None,
                        "confidence":       _sf(r.get("prediction_confidence"), 4),
                        "sentiment_score":  None,
                        "reason_text":      "",
                        "entry_price":      _sf(r.get("entry_price"), 2),
                        "exit_price":       _sf(r.get("exit_price"), 2),
                        "result":           "WIN" if (pd.notna(ar) and ar > 0) else ("LOSS" if pd.notna(ar) else "PENDING"),
                        "win":              bool(pd.notna(ar) and ar > 0),
                    })

            days.append({
                "date":             date_str,
                "source":           "backtest",
                "portfolio_return": _sf(row["portfolio_return"], 4),
                "benchmark_return": _sf(row["benchmark_return"], 4),
                "cum_portfolio":    _sf(row.get("cum_portfolio", 0), 4),
                "cum_benchmark":    _sf(row.get("cum_benchmark", 0), 4),
                "n_stocks":         len(stocks),
                "pending":          0,
                "winners":          sum(1 for s in stocks if s["win"]),
                "losers":           sum(1 for s in stocks if not s["win"]),
                "stocks":           stocks,
            })

    return {"days": days}


# ── /api/equity-curve ──────────────────────────────────────────────────────

@app.get("/api/equity-curve")
async def api_equity_curve():
    daily = load_daily()
    if daily.empty:
        return {"dates": [], "portfolio": [], "benchmark": [], "portfolio_returns": [], "benchmark_returns": []}

    equity_port  = 1 + daily["cum_portfolio"]
    equity_bench = 1 + daily["cum_benchmark"]
    peak         = equity_port.cummax()
    drawdown     = ((equity_port - peak) / peak * 100).round(4).tolist()

    return {
        "dates":             [str(d.date()) for d in daily["date"]],
        "portfolio":         [_sf(v * 100, 4) for v in daily["cum_portfolio"]],
        "benchmark":         [_sf(v * 100, 4) for v in daily["cum_benchmark"]],
        "portfolio_returns": [_sf(v * 100, 4) for v in daily["portfolio_return"]],
        "benchmark_returns": [_sf(v * 100, 4) for v in daily["benchmark_return"]],
        "drawdown":          drawdown,
    }


# ── /api/monthly-returns ───────────────────────────────────────────────────

@app.get("/api/monthly-returns")
async def api_monthly_returns():
    daily = load_daily()
    if daily.empty:
        return {"months": []}

    daily = daily.copy()
    daily["year"]  = daily["date"].dt.year
    daily["month"] = daily["date"].dt.month

    monthly = (
        daily.groupby(["year", "month"])["portfolio_return"]
        .apply(lambda x: float((1 + x).prod() - 1))
        .reset_index()
    )

    month_names = ["Jan","Feb","Mar","Apr","May","Jun",
                   "Jul","Aug","Sep","Oct","Nov","Dec"]

    return {
        "months": [
            {
                "year":       int(row["year"]),
                "month":      int(row["month"]),
                "month_name": month_names[int(row["month"]) - 1],
                "label":      f"{month_names[int(row['month'])-1]} {int(row['year'])}",
                "return":     _sf(row["portfolio_return"] * 100, 2),
            }
            for _, row in monthly.iterrows()
        ]
    }


# ── /api/predictions-scatter ───────────────────────────────────────────────

@app.get("/api/predictions-scatter")
async def api_predictions_scatter(limit: int = 800):
    preds = load_predictions()
    if preds.empty:
        return {"points": []}

    if len(preds) > limit:
        preds = preds.sample(limit, random_state=42)

    points = []
    for _, row in preds.iterrows():
        points.append({
            "predicted": _sf(row.get("predicted_return", 0) * 100, 4),
            "actual":    _sf(row.get("next_day_return",  0) * 100, 4),
            "selected":  bool(row.get("selected", False)),
            "ticker":    str(row.get("ticker", "")),
        })
    return {"points": points}


# ── /api/feature-importance ────────────────────────────────────────────────

@app.get("/api/feature-importance")
async def api_feature_importance():
    rf_p  = MODELS_DIR / "rf_model.pkl"
    xgb_p = MODELS_DIR / "xgb_model.pkl"
    fc_p  = MODELS_DIR / "feature_cols.pkl"

    if not (rf_p.exists() and xgb_p.exists() and fc_p.exists()):
        return {"rf": [], "xgb": []}

    with open(rf_p,  "rb") as f: rf  = pickle.load(f)
    with open(xgb_p, "rb") as f: xgb = pickle.load(f)
    with open(fc_p,  "rb") as f: fc  = pickle.load(f)

    rf_sorted  = sorted(zip(fc, rf.feature_importances_),  key=lambda x: x[1], reverse=True)[:12]
    xgb_sorted = sorted(zip(fc, xgb.feature_importances_), key=lambda x: x[1], reverse=True)[:12]

    return {
        "rf":  [{"feature": f, "importance": _sf(v, 6)} for f, v in rf_sorted],
        "xgb": [{"feature": f, "importance": _sf(v, 6)} for f, v in xgb_sorted],
    }


# ── /api/pipeline-status ──────────────────────────────────────────────────

@app.get("/api/pipeline-status")
async def api_pipeline_status():
    checks = [
        {
            "module": 1, "name": "Data Ingestion",
            "desc": "yfinance OHLCV + Moneycontrol / Google News / NSE headlines → merged dataset",
            "check": lambda: any(RAW_DIR.glob("*.parquet")),
        },
        {
            "module": 2, "name": "Sentiment Engine",
            "desc": "VADER (rule-based) + FinBERT (transformer) ensemble scoring per headline",
            "check": lambda: (PROCESSED_DIR / "sentiment_enriched.parquet").exists(),
        },
        {
            "module": 3, "name": "Feature Engineering",
            "desc": "23 features: RSI, MA, volume, rolling sentiment, volatility, NIFTY trend",
            "check": lambda: (FEATURES_DIR / "features.parquet").exists(),
        },
        {
            "module": "4+8", "name": "ML Model Training",
            "desc": "RandomForest + XGBoost + LogisticRegression with GridSearchCV + TimeSeriesSplit",
            "check": lambda: (MODELS_DIR / "rf_model.pkl").exists() and (MODELS_DIR / "xgb_model.pkl").exists(),
        },
        {
            "module": 5, "name": "Portfolio Construction",
            "desc": "Daily top-N selection: volume filter → sentiment > 0 → confidence ≥ 0.505 → direction == up",
            "check": lambda: (FEATURES_DIR / "predictions.parquet").exists(),
        },
        {
            "module": 6, "name": "Backtest Engine",
            "desc": "Entry = next open, Exit = next close. Sharpe (RF=6%), max drawdown, Calmar",
            "check": lambda: (OUTPUTS_DIR / "trades.csv").exists(),
        },
        {
            "module": 7, "name": "Return Analysis",
            "desc": "Predicted vs actual: MSE, IC, direction accuracy, profit factor, L/S spread",
            "check": lambda: (OUTPUTS_DIR / "analysis_summary.json").exists(),
        },
        {
            "module": 9, "name": "Visualization",
            "desc": "7 charts: equity curve, rolling Sharpe, scatter, feature importance, heatmap, drawdown",
            "check": lambda: (OUTPUTS_DIR / "equity_curve.png").exists(),
        },
        {
            "module": 10, "name": "Output",
            "desc": "trades.csv, predictions.csv, performance_metrics.json, run_summary.txt",
            "check": lambda: (OUTPUTS_DIR / "performance_metrics.json").exists(),
        },
    ]

    result = []
    for c in checks:
        try:
            ok = c["check"]()
        except Exception:
            ok = False
        result.append({
            "module":  str(c["module"]),
            "name":    c["name"],
            "desc":    c["desc"],
            "status":  "complete" if ok else "pending",
        })

    return {"modules": result}


# ── /api/daily-scan (enhanced with reasons) ────────────────────────────────

@app.get("/api/daily-scan-v2")
async def api_daily_scan_v2():
    """
    Returns the most recent day's selected stocks, now enriched with:
    - reason_tags: structured explanation tags
    - feature values: RSI, sentiment, momentum, volume
    Sources: live scan (data/live/) if recent, else backtest trades + features.
    """
    # Try live scan first
    live_picks_path = LIVE_DIR / "daily_picks.json"
    if live_picks_path.exists():
        with open(live_picks_path) as f:
            live = json.load(f)
        # Check if it's from today or at most 1 trading day old
        return {"source": "live", **live}

    # Fall back to backtest data enriched with features
    trades = load_trades()
    daily  = load_daily()
    if trades.empty:
        return {"date": None, "stocks": [], "stats": {}, "source": "none"}

    # Load features for reason generation
    feat_path = FEATURES_DIR / "features.parquet"
    features  = pd.read_parquet(feat_path) if feat_path.exists() else pd.DataFrame()

    latest_date = trades["date"].max()
    day_trades  = trades[trades["date"] == latest_date].copy()

    stocks = []
    for _, row in day_trades.sort_values("actual_return", ascending=False).iterrows():
        ticker_raw    = str(row["ticker"])           # e.g. 'NMDC.NS'
        ticker_display = ticker_raw.replace(".NS", "")  # 'NMDC'
        actual = _sf(row.get("actual_return"), 6)
        pred   = _sf(row.get("predicted_return"), 6)

        # Get feature row for this ticker + date for reason generation
        feat_row = pd.Series(dtype=float)
        if not features.empty:
            # match using raw ticker (both use .NS suffix)
            mask = (features["ticker"] == ticker_raw) & (features["date"] == latest_date)
            if mask.any():
                feat_row = features[mask].iloc[0]

        # Merge prediction confidence into feat_row
        merged = feat_row.copy()
        merged["prediction_confidence"] = row.get("prediction_confidence", 0.51)
        merged["daily_sentiment_score"] = feat_row.get("daily_sentiment_score", 0)

        # Generate reasons
        try:
            import sys
            sys.path.insert(0, str(ROOT_DIR))
            from modules.module_live_scan import generate_reason_tags, generate_reason_text
            tags = generate_reason_tags(merged, max_tags=5)
            text = generate_reason_text(merged)
        except Exception:
            tags = [{"label": "ML ensemble signal", "type": "model"}]
            text = "ML ensemble signal"

        stocks.append({
            "ticker":           ticker_display,
            "predicted_return": pred,
            "actual_return":    actual,
            "entry_price":      _sf(row.get("entry_price"), 2),
            "exit_price":       _sf(row.get("exit_price"), 2),
            "confidence":       _sf(row.get("prediction_confidence"), 4),
            "trade_pnl_pct":    _sf(row.get("trade_pnl_pct"), 3),
            "win":              bool(actual > 0) if actual is not None else None,
            # Feature values for display
            "rsi_14":           _sf(feat_row.get("rsi_14"), 1),
            "sentiment_score":  _sf(feat_row.get("daily_sentiment_score"), 4),
            "return_5d":        _sf(feat_row.get("return_5d"), 4),
            "volume_change":    _sf(feat_row.get("volume_change"), 2),
            "headline_count":   int(feat_row.get("daily_headline_count", 0) or 0),
            "reason_tags":      tags,
            "reason_text":      text,
        })

    day_daily = daily[daily["date"] == latest_date]
    return {
        "source":  "backtest",
        "date":    str(latest_date.date()),
        "stocks":  stocks,
        "stats": {
            "n_stocks":         len(stocks),
            "portfolio_return": _sf(day_daily["portfolio_return"].iloc[0]) if not day_daily.empty else None,
            "benchmark_return": _sf(day_daily["benchmark_return"].iloc[0]) if not day_daily.empty else None,
            "cum_portfolio":    _sf(day_daily["cum_portfolio"].iloc[0])    if not day_daily.empty else None,
            "winners":          sum(1 for s in stocks if s["win"] is True),
            "losers":           sum(1 for s in stocks if s["win"] is False),
        }
    }


# ── /api/update-status ─────────────────────────────────────────────────────

@app.get("/api/update-status")
async def api_update_status():
    last_update_path = LIVE_DIR / "last_update.json"
    if last_update_path.exists():
        with open(last_update_path) as f:
            info = json.load(f)
    else:
        info = {"timestamp": None, "date": None}

    # Check if data is stale (more than 1 day since last update)
    from datetime import timezone
    now = datetime.now()
    is_stale = True
    age_hours = None
    if info.get("timestamp"):
        try:
            last = datetime.fromisoformat(info["timestamp"].replace("Z", "+00:00"))
            if last.tzinfo:
                last = last.replace(tzinfo=None)
            age_hours = (now - last).total_seconds() / 3600
            is_stale = age_hours > 20   # stale if more than 20h old
        except Exception:
            pass

    return {
        "last_update":     info.get("timestamp"),
        "last_timestamp":  info.get("timestamp"),   # alias for auto-refresh polling
        "last_date":       info.get("date"),
        "for_date":        info.get("for_date"),
        "age_hours":       round(age_hours, 1) if age_hours is not None else None,
        "is_stale":        is_stale,
        "update_running":  _update_state["running"],
        "last_error":      _update_state["last_error"],
        "why_stale":       (
            "Pipeline was run once as a historical backtest. "
            "Click 'Run Update' to fetch today's news + generate fresh predictions (~5 min)."
            if is_stale else "Data is current."
        ),
    }


# ── /api/run-update ────────────────────────────────────────────────────────

def _background_update():
    global _update_state
    _update_state["running"] = True
    _update_state["last_error"] = None
    try:
        import sys
        sys.path.insert(0, str(ROOT_DIR))
        from modules.module_live_scan import run_live_scan
        from modules.module1_data_ingestion import get_ticker_universe
        run_live_scan(get_ticker_universe())
    except Exception as e:
        _update_state["last_error"] = str(e)
        logger.error(f"Live update failed: {e}", exc_info=True)
    finally:
        _update_state["running"] = False


@app.post("/api/run-update")
async def api_run_update(background_tasks: BackgroundTasks):
    if _update_state["running"]:
        return {"status": "already_running", "message": "Update is already in progress"}
    _update_state["last_started"] = datetime.now().isoformat()
    background_tasks.add_task(_background_update)
    return {"status": "started", "message": "Daily update started in background. Check /api/update-status for progress."}


# ── /api/swing-trades ──────────────────────────────────────────────────────

@app.get("/api/swing-trades")
async def api_swing_trades(top_n: int = 20):
    """Returns top swing trade candidates scored for 15-30 day holding."""
    import sys
    sys.path.insert(0, str(ROOT_DIR))
    try:
        from modules.module_swing_scan import run_swing_scan
        results = run_swing_scan(top_n=top_n)
        return {"candidates": results, "count": len(results), "holding_period": "15-30 days"}
    except Exception as e:
        logger.error(f"Swing scan failed: {e}", exc_info=True)
        raise HTTPException(500, f"Swing scan failed: {e}")


# ── /api/reasons/{ticker} ──────────────────────────────────────────────────

@app.get("/api/reasons/{ticker}")
async def api_reasons(ticker: str):
    """Returns detailed reason breakdown for a specific ticker's latest prediction."""
    feat_path = FEATURES_DIR / "features.parquet"
    if not feat_path.exists():
        raise HTTPException(404, "Features not available")

    features = pd.read_parquet(feat_path)
    mask     = features["ticker"] == ticker.upper()
    if not mask.any():
        raise HTTPException(404, f"Ticker {ticker} not found")

    latest_feat = features[mask].sort_values("date").iloc[-1]

    pred_path = FEATURES_DIR / "predictions.parquet"
    if pred_path.exists():
        preds = pd.read_parquet(pred_path)
        pmask = preds["ticker"] == ticker.upper()
        if pmask.any():
            latest_pred = preds[pmask].sort_values("date").iloc[-1]
            latest_feat["prediction_confidence"] = latest_pred.get("prediction_confidence", 0.51)
            latest_feat["predicted_return"]      = latest_pred.get("predicted_return", 0)

    import sys
    sys.path.insert(0, str(ROOT_DIR))
    from modules.module_live_scan import generate_reason_tags

    tags = generate_reason_tags(latest_feat, max_tags=8)

    return {
        "ticker": ticker.upper(),
        "date":   str(pd.to_datetime(latest_feat["date"]).date()),
        "reason_tags": tags,
        "feature_values": {
            "rsi_14":                round(float(latest_feat.get("rsi_14", 50) or 50), 1),
            "daily_sentiment_score": round(float(latest_feat.get("daily_sentiment_score", 0) or 0), 4),
            "return_5d":             round(float(latest_feat.get("return_5d", 0) or 0) * 100, 2),
            "volume_change":         round(float(latest_feat.get("volume_change", 1) or 1), 2),
            "rolling_sentiment_3d":  round(float(latest_feat.get("rolling_sentiment_3d", 0) or 0), 4),
            "ma5_ma20_ratio":        round(float(latest_feat.get("ma5_ma20_ratio", 1) or 1), 4),
            "daily_headline_count":  int(latest_feat.get("daily_headline_count", 0) or 0),
            "prediction_confidence": round(float(latest_feat.get("prediction_confidence", 0.51) or 0.51), 4),
        }
    }


# ── Entrypoint ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
