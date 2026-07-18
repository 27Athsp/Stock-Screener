"""
MODULE 9: VISUALIZATION
========================
Generates all diagnostic charts for the News Alpha Agent pipeline.

Charts produced (saved to outputs/):
  1. equity_curve.png           Portfolio vs benchmark cumulative return
  2. rolling_sharpe.png         30-day rolling Sharpe ratio over time
  3. prediction_scatter.png     Predicted return vs actual return (scatter)
  4. feature_importance.png     RF + XGB feature importance bar charts
  5. return_distribution.png    Daily return distributions: portfolio vs benchmark
  6. drawdown.png               Underwater (drawdown) chart
  7. monthly_heatmap.png        Monthly return heatmap (calendar view)

All charts use a consistent dark professional theme.
"""

import sys
import logging
import warnings
import pickle
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.gridspec as gridspec
import matplotlib.dates as mdates
import seaborn as sns
from pathlib import Path

matplotlib.use("Agg")   # non-interactive backend (no display required)
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import OUTPUTS_DIR, MODELS_DIR, FEATURES_DIR

logger = logging.getLogger(__name__)

# ── Style constants ────────────────────────────────────────────────────────
DARK_BG    = "#0d1117"
PANEL_BG   = "#161b22"
GRID_COLOR = "#21262d"
TEXT_COLOR = "#c9d1d9"
ACCENT1    = "#58a6ff"   # portfolio blue
ACCENT2    = "#f78166"   # benchmark orange/red
ACCENT3    = "#3fb950"   # green (positive)
ACCENT4    = "#f85149"   # red (negative)
ACCENT5    = "#d2a8ff"   # purple

DPI = 150


def _apply_dark_style():
    """Applies consistent dark theme to all matplotlib plots."""
    plt.rcParams.update({
        "figure.facecolor":    DARK_BG,
        "axes.facecolor":      PANEL_BG,
        "axes.edgecolor":      GRID_COLOR,
        "axes.labelcolor":     TEXT_COLOR,
        "axes.titlecolor":     TEXT_COLOR,
        "xtick.color":         TEXT_COLOR,
        "ytick.color":         TEXT_COLOR,
        "grid.color":          GRID_COLOR,
        "grid.linewidth":      0.6,
        "text.color":          TEXT_COLOR,
        "legend.facecolor":    PANEL_BG,
        "legend.edgecolor":    GRID_COLOR,
        "legend.labelcolor":   TEXT_COLOR,
        "font.family":         "monospace",
        "font.size":           9,
        "axes.titlesize":      11,
        "axes.labelsize":      9,
    })


def _save(fig, name: str):
    path = OUTPUTS_DIR / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor=DARK_BG)
    plt.close(fig)
    logger.info(f"  Saved: outputs/{name}")


# ══════════════════════════════════════════════════════════════════════════════
# CHART 1 — EQUITY CURVE
# ══════════════════════════════════════════════════════════════════════════════

def plot_equity_curve(daily: pd.DataFrame):
    """Plots cumulative portfolio vs benchmark return over time."""
    fig, ax = plt.subplots(figsize=(12, 5))
    fig.patch.set_facecolor(DARK_BG)

    dates = pd.to_datetime(daily["date"])
    port  = daily["cum_portfolio"] * 100
    bench = daily["cum_benchmark"] * 100

    ax.plot(dates, port,  color=ACCENT1, linewidth=1.8, label="Portfolio",  zorder=3)
    ax.plot(dates, bench, color=ACCENT2, linewidth=1.4, label="Benchmark (Equal-Weight)", zorder=2, alpha=0.85)
    ax.fill_between(dates, port, bench,
                    where=(port >= bench), alpha=0.12, color=ACCENT3, label="Outperformance")
    ax.fill_between(dates, port, bench,
                    where=(port <  bench), alpha=0.12, color=ACCENT4, label="Underperformance")

    ax.axhline(0, color=GRID_COLOR, linewidth=0.8, linestyle="--")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:+.1f}%"))

    final_port  = port.iloc[-1]
    final_bench = bench.iloc[-1]
    ax.annotate(f"{final_port:+.2f}%",  xy=(dates.iloc[-1], port.iloc[-1]),
                xytext=(8, 0), textcoords="offset points",
                color=ACCENT1, fontsize=9, fontweight="bold")
    ax.annotate(f"{final_bench:+.2f}%", xy=(dates.iloc[-1], bench.iloc[-1]),
                xytext=(8, 0), textcoords="offset points",
                color=ACCENT2, fontsize=9)

    ax.set_title("Equity Curve — Portfolio vs Equal-Weight Benchmark", pad=12)
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Return (%)")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.4)
    plt.tight_layout()
    _save(fig, "equity_curve.png")


# ══════════════════════════════════════════════════════════════════════════════
# CHART 2 — ROLLING SHARPE
# ══════════════════════════════════════════════════════════════════════════════

def plot_rolling_sharpe(daily: pd.DataFrame, window: int = 30):
    """Plots 30-day rolling Sharpe ratio for portfolio vs benchmark."""
    rf_daily = 0.06 / 252
    p = daily["portfolio_return"]
    b = daily["benchmark_return"]

    def rolling_sharpe(ret, w):
        excess = ret - rf_daily
        return (
            excess.rolling(w).mean() / excess.rolling(w).std()
        ) * np.sqrt(252)

    dates    = pd.to_datetime(daily["date"])
    rs_port  = rolling_sharpe(p, window)
    rs_bench = rolling_sharpe(b, window)

    fig, ax = plt.subplots(figsize=(12, 4))
    fig.patch.set_facecolor(DARK_BG)

    ax.plot(dates, rs_port,  color=ACCENT1, linewidth=1.6, label=f"Portfolio ({window}d Rolling)")
    ax.plot(dates, rs_bench, color=ACCENT2, linewidth=1.2, label=f"Benchmark ({window}d Rolling)", alpha=0.7)
    ax.axhline(0,   color=GRID_COLOR, linewidth=0.8, linestyle="--")
    ax.axhline(1.0, color=ACCENT3,    linewidth=0.8, linestyle=":",  alpha=0.6, label="Sharpe = 1")
    ax.axhline(-1.0,color=ACCENT4,    linewidth=0.8, linestyle=":",  alpha=0.6)

    ax.fill_between(dates, rs_port, 0,
                    where=(rs_port >= 0), alpha=0.10, color=ACCENT3)
    ax.fill_between(dates, rs_port, 0,
                    where=(rs_port <  0), alpha=0.10, color=ACCENT4)

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.set_title(f"Rolling {window}-Day Sharpe Ratio", pad=12)
    ax.set_xlabel("Date")
    ax.set_ylabel("Sharpe Ratio (Annualised)")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.4)
    plt.tight_layout()
    _save(fig, "rolling_sharpe.png")


# ══════════════════════════════════════════════════════════════════════════════
# CHART 3 — PREDICTION SCATTER
# ══════════════════════════════════════════════════════════════════════════════

def plot_prediction_scatter(predictions_df: pd.DataFrame):
    """Scatter plot of predicted vs actual returns with regression line."""
    pred   = predictions_df["predicted_return"].clip(-0.05, 0.05)
    actual = predictions_df["next_day_return"].clip(-0.10, 0.10)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor(DARK_BG)

    # ── All predictions ──────────────────────────────────────────────────
    ax = axes[0]
    ax.scatter(pred * 100, actual * 100,
               alpha=0.08, s=4, color=ACCENT1, rasterized=True)

    # Regression line
    m, b = np.polyfit(pred, actual, 1)
    x_fit = np.linspace(pred.min(), pred.max(), 200)
    ax.plot(x_fit * 100, (m * x_fit + b) * 100,
            color=ACCENT3, linewidth=1.5, label=f"Fit (slope={m:.2f})")
    ax.axhline(0, color=GRID_COLOR, linewidth=0.7, linestyle="--")
    ax.axvline(0, color=GRID_COLOR, linewidth=0.7, linestyle="--")

    from scipy.stats import pearsonr, spearmanr
    r, _  = pearsonr(pred, actual)
    ic, _ = spearmanr(pred, actual)
    ax.set_title(f"All Predictions  |  r={r:.4f}  IC={ic:.4f}", pad=10)
    ax.set_xlabel("Predicted Return (%)")
    ax.set_ylabel("Actual Return (%)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.4)

    # ── Selected trades only ─────────────────────────────────────────────
    ax2 = axes[1]
    if "selected" in predictions_df.columns:
        sel = predictions_df[predictions_df["selected"] == True]
        pred_s   = sel["predicted_return"].clip(-0.05, 0.05)
        actual_s = sel["next_day_return"].clip(-0.10, 0.10)

        colors = np.where(actual_s > 0, ACCENT3, ACCENT4)
        ax2.scatter(pred_s * 100, actual_s * 100,
                    c=colors, alpha=0.55, s=18, rasterized=True)

        if len(pred_s) > 10:
            m2, b2 = np.polyfit(pred_s, actual_s, 1)
            x2 = np.linspace(pred_s.min(), pred_s.max(), 200)
            ax2.plot(x2 * 100, (m2 * x2 + b2) * 100,
                     color=ACCENT5, linewidth=1.5, label=f"Fit (slope={m2:.2f})")

        ax2.axhline(0, color=GRID_COLOR, linewidth=0.7, linestyle="--")
        ax2.axvline(0, color=GRID_COLOR, linewidth=0.7, linestyle="--")

        r2, _  = pearsonr(pred_s, actual_s)
        ic2, _ = spearmanr(pred_s, actual_s)
        ax2.set_title(f"Selected Trades Only ({len(sel)})  |  r={r2:.4f}  IC={ic2:.4f}", pad=10)
        ax2.set_xlabel("Predicted Return (%)")
        ax2.set_ylabel("Actual Return (%)")
        ax2.legend(fontsize=8)
    else:
        ax2.text(0.5, 0.5, "No 'selected' column\n(run Module 5 first)",
                 ha="center", va="center", transform=ax2.transAxes, color=TEXT_COLOR)

    ax2.grid(True, alpha=0.4)
    plt.suptitle("Predicted vs Actual Return", fontsize=13, color=TEXT_COLOR, y=1.01)
    plt.tight_layout()
    _save(fig, "prediction_scatter.png")


# ══════════════════════════════════════════════════════════════════════════════
# CHART 4 — FEATURE IMPORTANCE
# ══════════════════════════════════════════════════════════════════════════════

def plot_feature_importance():
    """Plots RF and XGB feature importances side by side."""
    rf_path  = MODELS_DIR / "rf_model.pkl"
    xgb_path = MODELS_DIR / "xgb_model.pkl"
    fc_path  = MODELS_DIR / "feature_cols.pkl"

    if not (rf_path.exists() and xgb_path.exists() and fc_path.exists()):
        logger.warning("Model files not found — skipping feature importance chart")
        return

    import pickle
    with open(rf_path,  "rb") as f: rf_model  = pickle.load(f)
    with open(xgb_path, "rb") as f: xgb_model = pickle.load(f)
    with open(fc_path,  "rb") as f: feat_cols = pickle.load(f)

    rf_imp  = rf_model.feature_importances_
    xgb_imp = xgb_model.feature_importances_

    rf_df  = pd.DataFrame({"feature": feat_cols, "importance": rf_imp}).sort_values("importance", ascending=True).tail(20)
    xgb_df = pd.DataFrame({"feature": feat_cols, "importance": xgb_imp}).sort_values("importance", ascending=True).tail(20)

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    fig.patch.set_facecolor(DARK_BG)

    for ax, df, title, color in zip(
        axes,
        [rf_df, xgb_df],
        ["Random Forest — Feature Importance", "XGBoost — Feature Importance"],
        [ACCENT1, ACCENT5]
    ):
        bars = ax.barh(df["feature"], df["importance"], color=color, alpha=0.82, height=0.6)
        ax.set_title(title, pad=10)
        ax.set_xlabel("Importance Score")
        ax.grid(True, axis="x", alpha=0.3)

        # Value labels
        for bar, val in zip(bars, df["importance"]):
            ax.text(bar.get_width() + 0.0003, bar.get_y() + bar.get_height() / 2,
                    f"{val:.4f}", va="center", fontsize=7, color=TEXT_COLOR)

    plt.suptitle("Feature Importance — RF vs XGBoost", fontsize=13, color=TEXT_COLOR)
    plt.tight_layout()
    _save(fig, "feature_importance.png")


# ══════════════════════════════════════════════════════════════════════════════
# CHART 5 — RETURN DISTRIBUTION
# ══════════════════════════════════════════════════════════════════════════════

def plot_return_distribution(daily: pd.DataFrame):
    """Distribution of daily portfolio returns vs benchmark."""
    p = daily["portfolio_return"] * 100
    b = daily["benchmark_return"] * 100

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    fig.patch.set_facecolor(DARK_BG)

    for ax, data, color, label in zip(
        axes,
        [p, b],
        [ACCENT1, ACCENT2],
        ["Portfolio", "Benchmark"]
    ):
        ax.hist(data, bins=40, color=color, alpha=0.7, edgecolor="none", density=True)
        mu, std = data.mean(), data.std()
        from scipy.stats import norm
        x = np.linspace(data.min(), data.max(), 200)
        ax.plot(x, norm.pdf(x, mu, std), color="white", linewidth=1.2, label="Normal fit")
        ax.axvline(0,  color=GRID_COLOR, linewidth=0.8, linestyle="--")
        ax.axvline(mu, color=color,      linewidth=1.2, linestyle="--", alpha=0.8,
                   label=f"Mean = {mu:+.3f}%")

        ax.set_title(f"{label} Daily Returns  (σ={std:.3f}%)", pad=10)
        ax.set_xlabel("Daily Return (%)")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # Annotate VaR (5%)
        var5 = float(np.percentile(data, 5))
        ax.axvline(var5, color=ACCENT4, linewidth=1.0, linestyle=":", alpha=0.7,
                   label=f"VaR 5% = {var5:.3f}%")
        ax.legend(fontsize=8)

    plt.suptitle("Daily Return Distributions", fontsize=13, color=TEXT_COLOR)
    plt.tight_layout()
    _save(fig, "return_distribution.png")


# ══════════════════════════════════════════════════════════════════════════════
# CHART 6 — DRAWDOWN
# ══════════════════════════════════════════════════════════════════════════════

def plot_drawdown(daily: pd.DataFrame):
    """Underwater chart showing drawdown from peak at each point in time."""
    dates  = pd.to_datetime(daily["date"])
    equity = 1 + daily["cum_portfolio"]
    peak   = equity.cummax()
    dd     = (equity - peak) / peak * 100

    bench_eq = 1 + daily["cum_benchmark"]
    bench_pk = bench_eq.cummax()
    bench_dd = (bench_eq - bench_pk) / bench_pk * 100

    fig, ax = plt.subplots(figsize=(12, 4))
    fig.patch.set_facecolor(DARK_BG)

    ax.fill_between(dates, dd,    0, alpha=0.35, color=ACCENT4, label="Portfolio Drawdown")
    ax.fill_between(dates, bench_dd, 0, alpha=0.18, color=ACCENT2, label="Benchmark Drawdown")
    ax.plot(dates, dd,    color=ACCENT4, linewidth=1.0, alpha=0.9)
    ax.plot(dates, bench_dd, color=ACCENT2, linewidth=0.8, alpha=0.6)

    max_dd = float(dd.min())
    max_dd_date = dates.iloc[dd.idxmin()]
    ax.annotate(f"Max DD\n{max_dd:.2f}%",
                xy=(max_dd_date, max_dd),
                xytext=(0, -30), textcoords="offset points",
                color=ACCENT4, fontsize=8,
                arrowprops=dict(arrowstyle="->", color=ACCENT4, lw=0.8))

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.1f}%"))
    ax.set_title("Drawdown from Peak", pad=12)
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown (%)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.4)
    plt.tight_layout()
    _save(fig, "drawdown.png")


# ══════════════════════════════════════════════════════════════════════════════
# CHART 7 — MONTHLY RETURN HEATMAP
# ══════════════════════════════════════════════════════════════════════════════

def plot_monthly_heatmap(daily: pd.DataFrame):
    """Calendar-style monthly return heatmap."""
    daily = daily.copy()
    daily["date"]  = pd.to_datetime(daily["date"])
    daily["year"]  = daily["date"].dt.year
    daily["month"] = daily["date"].dt.month

    monthly = (
        daily.groupby(["year", "month"])["portfolio_return"]
        .apply(lambda x: float((1 + x).prod() - 1))
        .reset_index()
    )
    pivot = monthly.pivot(index="year", columns="month", values="portfolio_return") * 100

    month_names = ["Jan","Feb","Mar","Apr","May","Jun",
                   "Jul","Aug","Sep","Oct","Nov","Dec"]
    pivot.columns = [month_names[m - 1] for m in pivot.columns]

    fig, ax = plt.subplots(figsize=(14, max(3, len(pivot) * 1.2)))
    fig.patch.set_facecolor(DARK_BG)

    sns.heatmap(
        pivot,
        ax=ax,
        cmap="RdYlGn",
        center=0,
        annot=True,
        fmt=".2f",
        linewidths=0.5,
        linecolor=DARK_BG,
        cbar_kws={"label": "Monthly Return (%)"},
        annot_kws={"size": 9},
    )
    ax.set_title("Monthly Returns Heatmap (%)", pad=12)
    ax.set_ylabel("Year")
    ax.set_xlabel("")
    plt.tight_layout()
    _save(fig, "monthly_heatmap.png")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def run_visualization(daily: pd.DataFrame = None,
                      predictions_df: pd.DataFrame = None) -> None:
    """
    Generates all 7 charts.

    Parameters
    ----------
    daily          : daily returns DataFrame from Module 6
    predictions_df : predictions DataFrame from Module 4 (with 'selected' col from Module 5)
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        handlers=[logging.StreamHandler()],
    )

    logger.info("=" * 65)
    logger.info("MODULE 9 — VISUALIZATION")
    logger.info("=" * 65)

    _apply_dark_style()

    # ── Load data if not passed ───────────────────────────────────────────
    if daily is None:
        daily_path = OUTPUTS_DIR / "daily_returns.csv"
        if not daily_path.exists():
            raise FileNotFoundError(
                f"daily_returns.csv not found. Run Module 6 first."
            )
        daily = pd.read_csv(daily_path, parse_dates=["date"])

    if predictions_df is None:
        pred_path = FEATURES_DIR / "predictions.parquet"
        if pred_path.exists():
            predictions_df = pd.read_parquet(pred_path)
        else:
            logger.warning("predictions.parquet not found — scatter plot will be limited")
            predictions_df = pd.DataFrame()

    # ── Generate all charts ───────────────────────────────────────────────
    logger.info("\n[1/7] Equity curve...")
    plot_equity_curve(daily)

    logger.info("[2/7] Rolling Sharpe ratio...")
    plot_rolling_sharpe(daily)

    if not predictions_df.empty:
        logger.info("[3/7] Prediction scatter...")
        plot_prediction_scatter(predictions_df)
    else:
        logger.warning("[3/7] Skipped prediction scatter — no data")

    logger.info("[4/7] Feature importance...")
    plot_feature_importance()

    logger.info("[5/7] Return distribution...")
    plot_return_distribution(daily)

    logger.info("[6/7] Drawdown chart...")
    plot_drawdown(daily)

    logger.info("[7/7] Monthly return heatmap...")
    plot_monthly_heatmap(daily)

    logger.info("\n" + "=" * 65)
    logger.info("MODULE 9 COMPLETE — All charts saved to outputs/")
    logger.info("=" * 65)


if __name__ == "__main__":
    run_visualization()
