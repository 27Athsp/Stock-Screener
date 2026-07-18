"""
MODULE 6: BACKTEST ENGINE
==========================
Simulates trades using the portfolio constructed by Module 5 and computes
all standard performance metrics.

Trade mechanics:
  Entry  = next day's open price  (price_open, already in the data)
  Exit   = next day's close price (price_close)
  Return = (exit - entry) / entry  ≈ next_day_return (pre-computed in Module 1)

  We use the pre-computed next_day_return directly since price_open and
  price_close in our dataset correspond to the entry/exit day's prices.

Metrics computed:
  daily_return          sum of weighted returns across selected stocks
  cumulative_return     compounded growth of the portfolio
  benchmark_return      equal-weight all-stock daily return (NIFTY proxy)
  sharpe_ratio          annualised Sharpe (risk-free rate = 6% for India)
  max_drawdown          peak-to-trough maximum drawdown
  win_rate              fraction of trading days with positive portfolio return
  avg_daily_return      mean daily portfolio return
  volatility            annualised std of daily returns
  calmar_ratio          annualised return / |max drawdown|
  total_return          total compounded return over test period

Saved:
  outputs/trades.csv          all selected trades with entry/exit info
  outputs/daily_returns.csv   daily portfolio return series
"""

import sys
import logging
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import FEATURES_DIR, OUTPUTS_DIR
from modules.module5_portfolio import run_portfolio_construction

logger = logging.getLogger(__name__)

# India risk-free rate (RBI repo rate proxy, annualised)
RISK_FREE_RATE_ANNUAL = 0.06
TRADING_DAYS_PER_YEAR = 252


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6.A — DAILY RETURN SERIES
# ══════════════════════════════════════════════════════════════════════════════

def compute_daily_returns(portfolio_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregates stock-level portfolio returns to a single daily portfolio return.
    Days with no selected stocks contribute 0 (cash).
    Also computes an equal-weight benchmark (avg return of all stocks that day).
    """
    # Portfolio: sum of weighted returns for selected stocks
    portfolio_daily = (
        portfolio_df.groupby("date")
        .agg(
            portfolio_return    =("portfolio_return", "sum"),
            n_stocks_held       =("selected", "sum"),
            avg_confidence      =("prediction_confidence",
                                  lambda x: x[portfolio_df.loc[x.index, "selected"]].mean()),
        )
        .reset_index()
    )

    # Benchmark: simple equal-weight all-stock return each day
    benchmark = (
        portfolio_df.groupby("date")["next_day_return"]
        .mean()
        .reset_index()
        .rename(columns={"next_day_return": "benchmark_return"})
    )

    daily = portfolio_daily.merge(benchmark, on="date", how="left")
    daily = daily.sort_values("date").reset_index(drop=True)
    daily["portfolio_return"]  = daily["portfolio_return"].fillna(0)
    daily["benchmark_return"]  = daily["benchmark_return"].fillna(0)

    return daily


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6.B — CUMULATIVE RETURNS
# ══════════════════════════════════════════════════════════════════════════════

def compute_cumulative(daily: pd.DataFrame) -> pd.DataFrame:
    """Computes compounded cumulative returns for portfolio and benchmark."""
    daily = daily.copy()
    daily["cum_portfolio"]  = (1 + daily["portfolio_return"]).cumprod() - 1
    daily["cum_benchmark"]  = (1 + daily["benchmark_return"]).cumprod() - 1
    return daily


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6.C — PERFORMANCE METRICS
# ══════════════════════════════════════════════════════════════════════════════

def compute_sharpe(returns: pd.Series) -> float:
    """Annualised Sharpe ratio using Indian risk-free rate (6%)."""
    rf_daily  = RISK_FREE_RATE_ANNUAL / TRADING_DAYS_PER_YEAR
    excess    = returns - rf_daily
    if excess.std() == 0:
        return 0.0
    return float((excess.mean() / excess.std()) * np.sqrt(TRADING_DAYS_PER_YEAR))


def compute_max_drawdown(cum_returns: pd.Series) -> float:
    """Maximum peak-to-trough drawdown on the cumulative return series."""
    equity   = 1 + cum_returns
    peak     = equity.cummax()
    drawdown = (equity - peak) / peak
    return float(drawdown.min())


def compute_metrics(daily: pd.DataFrame) -> dict:
    """Computes full set of performance metrics for portfolio and benchmark."""
    p = daily["portfolio_return"]
    b = daily["benchmark_return"]
    active_days = daily[daily["n_stocks_held"] > 0]

    total_return  = float((1 + p).prod() - 1)
    annual_return = float((1 + total_return) ** (TRADING_DAYS_PER_YEAR / len(daily)) - 1)
    max_dd        = compute_max_drawdown(daily["cum_portfolio"])

    metrics = {
        # Portfolio
        "total_return":          round(total_return, 6),
        "annualised_return":     round(annual_return, 6),
        "sharpe_ratio":          round(compute_sharpe(p), 4),
        "max_drawdown":          round(max_dd, 6),
        "calmar_ratio":          round(annual_return / abs(max_dd), 4) if max_dd != 0 else 0,
        "volatility_annual":     round(float(p.std() * np.sqrt(TRADING_DAYS_PER_YEAR)), 6),
        "avg_daily_return":      round(float(p.mean()), 6),
        "win_rate":              round(float((active_days["portfolio_return"] > 0).mean()), 4),
        "total_trading_days":    len(daily),
        "active_trading_days":   len(active_days),
        "cash_days":             len(daily) - len(active_days),
        "avg_stocks_per_day":    round(float(daily["n_stocks_held"].mean()), 2),

        # Benchmark (equal-weight all stocks)
        "benchmark_total_return":   round(float((1 + b).prod() - 1), 6),
        "benchmark_sharpe":         round(compute_sharpe(b), 4),
        "benchmark_max_drawdown":   round(compute_max_drawdown(daily["cum_benchmark"]), 6),

        # Alpha vs benchmark
        "excess_return":         round(total_return - float((1 + b).prod() - 1), 6),
    }
    return metrics


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6.D — TRADE LOG
# ══════════════════════════════════════════════════════════════════════════════

def build_trade_log(portfolio_df: pd.DataFrame) -> pd.DataFrame:
    """
    Extracts the selected trades into a clean trade log.
    Each row is one stock held for one day.
    """
    trades = portfolio_df[portfolio_df["selected"]].copy()
    trades = trades[[
        "date", "ticker", "price_open", "price_close",
        "next_day_return", "predicted_return",
        "prediction_confidence", "weight", "portfolio_return",
    ]].rename(columns={
        "next_day_return":  "actual_return",
        "portfolio_return": "weighted_return",
        "price_open":       "entry_price",
        "price_close":      "exit_price",
    })
    trades["trade_pnl_pct"] = trades["actual_return"] * 100
    trades = trades.sort_values(["date", "ticker"]).reset_index(drop=True)
    return trades


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6.E — MAIN ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def run_backtest(predictions_df: pd.DataFrame = None,
                 features_df: pd.DataFrame = None) -> tuple:
    """
    Runs the full Module 5 + 6 pipeline:
      1. Portfolio construction (Module 5)
      2. Daily return aggregation
      3. Cumulative return computation
      4. Performance metrics
      5. Trade log

    Returns
    -------
    (daily_df, trade_log, metrics)
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        handlers=[logging.StreamHandler()],
    )

    logger.info("=" * 65)
    logger.info("MODULE 6 — BACKTEST ENGINE")
    logger.info("=" * 65)

    # ── Module 5: Portfolio construction ─────────────────────────────────
    portfolio_df, port_stats = run_portfolio_construction(
        predictions_df, features_df
    )

    # ── Daily returns ─────────────────────────────────────────────────────
    logger.info("\n[1/3] Computing daily return series...")
    daily = compute_daily_returns(portfolio_df)
    daily = compute_cumulative(daily)

    # ── Metrics ───────────────────────────────────────────────────────────
    logger.info("[2/3] Computing performance metrics...")
    metrics = compute_metrics(daily)

    # ── Trade log ─────────────────────────────────────────────────────────
    logger.info("[3/3] Building trade log...")
    trade_log = build_trade_log(portfolio_df)

    # ── Save outputs ──────────────────────────────────────────────────────
    trade_log.to_csv(OUTPUTS_DIR / "trades.csv", index=False)
    daily.to_csv(OUTPUTS_DIR / "daily_returns.csv", index=False)
    logger.info(f"Saved: outputs/trades.csv ({len(trade_log)} trades)")
    logger.info(f"Saved: outputs/daily_returns.csv ({len(daily)} days)")

    # ── Summary ───────────────────────────────────────────────────────────
    logger.info("\n" + "=" * 65)
    logger.info("MODULE 6 COMPLETE — BACKTEST RESULTS")
    logger.info("─" * 65)
    logger.info(f"  Period               : {daily['date'].min().date()} → {daily['date'].max().date()}")
    logger.info(f"  Total trading days   : {metrics['total_trading_days']}")
    logger.info(f"  Active days          : {metrics['active_trading_days']}  |  Cash days: {metrics['cash_days']}")
    logger.info(f"  Avg stocks/day       : {metrics['avg_stocks_per_day']}")
    logger.info("─" * 65)
    logger.info(f"  Total Return         : {metrics['total_return']*100:+.2f}%")
    logger.info(f"  Annualised Return    : {metrics['annualised_return']*100:+.2f}%")
    logger.info(f"  Sharpe Ratio         : {metrics['sharpe_ratio']:.4f}")
    logger.info(f"  Max Drawdown         : {metrics['max_drawdown']*100:.2f}%")
    logger.info(f"  Calmar Ratio         : {metrics['calmar_ratio']:.4f}")
    logger.info(f"  Volatility (ann.)    : {metrics['volatility_annual']*100:.2f}%")
    logger.info(f"  Win Rate             : {metrics['win_rate']*100:.1f}%")
    logger.info("─" * 65)
    logger.info(f"  Benchmark Return     : {metrics['benchmark_total_return']*100:+.2f}%")
    logger.info(f"  Benchmark Sharpe     : {metrics['benchmark_sharpe']:.4f}")
    logger.info(f"  Excess Return        : {metrics['excess_return']*100:+.2f}%")
    logger.info("=" * 65)

    return daily, trade_log, metrics


if __name__ == "__main__":
    daily, trade_log, metrics = run_backtest()
    print("\nTop 10 trades by actual return:")
    print(trade_log.nlargest(10, "actual_return")[
        ["date","ticker","actual_return","predicted_return","prediction_confidence"]
    ].to_string(index=False))
    print("\nDaily returns tail:")
    print(daily[["date","portfolio_return","benchmark_return",
                 "cum_portfolio","cum_benchmark"]].tail(10).to_string(index=False))
