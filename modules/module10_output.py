"""
MODULE 10: OUTPUT
==================
Finalises and saves all output artefacts for the News Alpha Agent run.

Artefacts:
  outputs/trades.csv             per-trade log (from Module 6)
  outputs/predictions.csv        all test-set predictions (from Module 7)
  outputs/daily_returns.csv      daily portfolio + benchmark returns (from Module 6)
  outputs/performance_metrics.json   full metrics dict (from Module 6 + 7)
  outputs/run_summary.txt        human-readable plain-text summary

This module acts as the final gate — it reads the outputs that earlier modules
produced, enriches them, and writes the consolidated run summary.
"""

import sys
import json
import logging
import warnings
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import OUTPUTS_DIR, FEATURES_DIR

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 10.A — PERFORMANCE METRICS JSON
# ══════════════════════════════════════════════════════════════════════════════

def save_performance_metrics(backtest_metrics: dict, analysis: dict = None) -> dict:
    """
    Merges backtest metrics (Module 6) with analysis metrics (Module 7)
    and writes outputs/performance_metrics.json.
    """
    combined = {
        "run_timestamp":   datetime.now().isoformat(timespec="seconds"),
        "backtest":        backtest_metrics,
    }
    if analysis:
        combined["analysis"] = analysis

    out_path = OUTPUTS_DIR / "performance_metrics.json"
    with open(out_path, "w") as f:
        json.dump(combined, f, indent=2, default=str)
    logger.info(f"Saved: outputs/performance_metrics.json")
    return combined


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 10.B — RUN SUMMARY TEXT
# ══════════════════════════════════════════════════════════════════════════════

def write_run_summary(backtest_metrics: dict,
                      analysis: dict,
                      daily: pd.DataFrame,
                      trade_log: pd.DataFrame) -> str:
    """
    Writes a clean plain-text run summary to outputs/run_summary.txt.
    Also returns it as a string for logging.
    """
    bm  = backtest_metrics
    da  = analysis.get("direction_analysis",  {}) if analysis else {}
    pa  = analysis.get("prediction_accuracy", {}) if analysis else {}
    sa  = analysis.get("selected_accuracy",   {}) if analysis else {}
    sp  = analysis.get("return_spread",        {}) if analysis else {}

    start_capital = 100_000

    # Portfolio value at end
    final_cum = float(daily["cum_portfolio"].iloc[-1])
    final_val = start_capital * (1 + final_cum)

    bench_cum = float(daily["cum_benchmark"].iloc[-1])
    bench_val = start_capital * (1 + bench_cum)

    period_start = str(pd.to_datetime(daily["date"]).min().date())
    period_end   = str(pd.to_datetime(daily["date"]).max().date())

    # Best / worst days
    daily["date_dt"] = pd.to_datetime(daily["date"])
    best_day_idx  = daily["portfolio_return"].idxmax()
    worst_day_idx = daily["portfolio_return"].idxmin()
    best_day_dt   = daily.loc[best_day_idx,  "date_dt"].strftime("%d %b %Y")
    worst_day_dt  = daily.loc[worst_day_idx, "date_dt"].strftime("%d %b %Y")
    best_day_r    = daily.loc[best_day_idx,  "portfolio_return"] * 100
    worst_day_r   = daily.loc[worst_day_idx, "portfolio_return"] * 100

    summary_lines = [
        "=" * 65,
        "  NEWS ALPHA AGENT — RUN SUMMARY",
        "=" * 65,
        f"  Run date       : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"  Period         : {period_start}  →  {period_end}",
        "",
        "  ── PORTFOLIO PERFORMANCE ─────────────────────────────────",
        f"  Starting capital       : Rs {start_capital:>10,.0f}",
        f"  Final value            : Rs {final_val:>10,.0f}",
        f"  Net profit / loss      : Rs {final_val - start_capital:>+10,.0f}",
        f"  Total return           : {bm.get('total_return', 0)*100:>+8.2f}%",
        f"  Annualised return      : {bm.get('annualised_return', 0)*100:>+8.2f}%",
        "",
        f"  Sharpe ratio           : {bm.get('sharpe_ratio', 0):>8.4f}",
        f"  Max drawdown           : {bm.get('max_drawdown', 0)*100:>8.2f}%",
        f"  Calmar ratio           : {bm.get('calmar_ratio', 0):>8.4f}",
        f"  Volatility (ann.)      : {bm.get('volatility_annual', 0)*100:>8.2f}%",
        f"  Win rate               : {bm.get('win_rate', 0)*100:>8.1f}%",
        "",
        f"  Best day  ({best_day_dt})  : {best_day_r:>+8.3f}%",
        f"  Worst day ({worst_day_dt})  : {worst_day_r:>+8.3f}%",
        "",
        "  ── BENCHMARK (EQUAL-WEIGHT ALL STOCKS) ───────────────────",
        f"  Benchmark value        : Rs {bench_val:>10,.0f}",
        f"  Benchmark total return : {bm.get('benchmark_total_return', 0)*100:>+8.2f}%",
        f"  Benchmark Sharpe       : {bm.get('benchmark_sharpe', 0):>8.4f}",
        f"  Excess return (alpha)  : {bm.get('excess_return', 0)*100:>+8.2f}%",
        f"  Alpha (Rs)             : Rs {(final_val - bench_val):>+10,.0f}",
        "",
        "  ── TRADING ACTIVITY ──────────────────────────────────────",
        f"  Total trading days     : {bm.get('total_trading_days', 0):>8}",
        f"  Active days            : {bm.get('active_trading_days', 0):>8}",
        f"  Cash days              : {bm.get('cash_days', 0):>8}",
        f"  Avg stocks/day         : {bm.get('avg_stocks_per_day', 0):>8.1f}",
        f"  Total trades           : {len(trade_log):>8,}",
    ]

    if sa:
        summary_lines += [
            f"  Trade winners          : {int(sa.get('selected_trades', 0) * sa.get('selected_direction_acc', 0)):>8,}",
            f"  Trade losers           : {sa.get('selected_trades', 0) - int(sa.get('selected_trades', 0) * sa.get('selected_direction_acc', 0)):>8,}",
            f"  Profit factor          : {sa.get('profit_factor', 0):>8.3f}",
            f"  Expectancy/trade       : {sa.get('expectancy', 0)*100:>+8.4f}%",
        ]

    summary_lines += [""]

    if pa:
        summary_lines += [
            "  ── MODEL PERFORMANCE ─────────────────────────────────────",
            f"  RMSE                   : {pa.get('rmse', 0):.6f}",
            f"  MAE                    : {pa.get('mae', 0):.6f}",
            f"  Pearson r              : {pa.get('pearson_r', 0):.4f}",
            f"  Information Coeff (IC) : {pa.get('ic', 0):.4f}",
            f"  Prediction bias        : {pa.get('bias', 0):+.6f}",
            "",
        ]

    if da:
        summary_lines += [
            "  ── DIRECTION ACCURACY ────────────────────────────────────",
            f"  Overall direction acc  : {da.get('direction_accuracy_pct', 0):.2f}%",
            f"  High-conf (>0.52) acc  : {da.get('high_confidence_accuracy', 0)*100:.2f}%",
            "",
        ]

    if sp:
        summary_lines += [
            "  ── IC / LONG-SHORT SPREAD ────────────────────────────────",
            f"  Top quintile avg ret   : {sp.get('top_quintile_avg_return', 0)*100:>+.4f}%",
            f"  Bot quintile avg ret   : {sp.get('bottom_quintile_avg_return', 0)*100:>+.4f}%",
            f"  Long-short spread      : {sp.get('long_short_spread', 0)*100:>+.4f}%",
            f"  Annualised spread      : {sp.get('spread_annualised', 0)*100:>+.2f}%",
            "",
        ]

    summary_lines += [
        "  ── OUTPUT FILES ──────────────────────────────────────────",
        "  outputs/trades.csv",
        "  outputs/predictions.csv",
        "  outputs/daily_returns.csv",
        "  outputs/performance_metrics.json",
        "  outputs/equity_curve.png",
        "  outputs/rolling_sharpe.png",
        "  outputs/prediction_scatter.png",
        "  outputs/feature_importance.png",
        "  outputs/return_distribution.png",
        "  outputs/drawdown.png",
        "  outputs/monthly_heatmap.png",
        "=" * 65,
    ]

    summary_text = "\n".join(summary_lines)
    out_path = OUTPUTS_DIR / "run_summary.txt"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(summary_text)
    logger.info("Saved: outputs/run_summary.txt")

    return summary_text


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 10.C — MAIN ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def run_output(backtest_metrics: dict,
               analysis: dict,
               daily: pd.DataFrame,
               trade_log: pd.DataFrame) -> None:
    """
    Finalises all outputs.

    Parameters
    ----------
    backtest_metrics : from Module 6 compute_metrics()
    analysis         : from Module 7 run_analysis()
    daily            : daily returns DataFrame from Module 6
    trade_log        : trade log DataFrame from Module 6
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        handlers=[logging.StreamHandler()],
    )

    logger.info("=" * 65)
    logger.info("MODULE 10 — OUTPUT")
    logger.info("=" * 65)

    # ── Save performance_metrics.json ─────────────────────────────────────
    logger.info("[1/2] Saving performance_metrics.json...")
    save_performance_metrics(backtest_metrics, analysis)

    # ── Write run summary ─────────────────────────────────────────────────
    logger.info("[2/2] Writing run_summary.txt...")
    summary = write_run_summary(backtest_metrics, analysis, daily, trade_log)

    logger.info("\n" + "=" * 65)
    logger.info("MODULE 10 COMPLETE")
    logger.info("=" * 65)
    logger.info("\n" + summary)
