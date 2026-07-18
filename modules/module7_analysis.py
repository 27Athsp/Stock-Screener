"""
MODULE 7: EXPECTED vs ACTUAL RETURN ANALYSIS
=============================================
Compares model-predicted returns against realised market returns.

Metrics computed:
  direction_accuracy    fraction of predictions where predicted direction == actual direction
  mse                   mean squared error (predicted vs actual return)
  rmse                  root mean squared error
  mae                   mean absolute error
  correlation           Pearson correlation between predicted and actual
  bias                  mean prediction error (positive = model over-estimates)
  hit_rate_by_quintile  direction accuracy broken down by prediction quintile
  calibration           how close predicted return magnitudes are to actual magnitudes

Output:
  outputs/predictions.csv            all rows with predicted vs actual
  outputs/analysis_summary.json      full analysis metrics dict
"""

import sys
import json
import logging
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import FEATURES_DIR, OUTPUTS_DIR

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7.A — CORE PREDICTION ACCURACY
# ══════════════════════════════════════════════════════════════════════════════

def compute_prediction_accuracy(df: pd.DataFrame) -> dict:
    """
    Computes MSE, RMSE, MAE, Pearson correlation, and bias between
    predicted_return and next_day_return (actual).
    """
    pred   = df["predicted_return"].values
    actual = df["next_day_return"].values

    errors   = pred - actual
    mse      = float(np.mean(errors ** 2))
    rmse     = float(np.sqrt(mse))
    mae      = float(np.mean(np.abs(errors)))
    bias     = float(np.mean(errors))          # positive → model overestimates
    corr, _  = stats.pearsonr(pred, actual)

    # Information coefficient (rank correlation — standard in quant finance)
    ic, _    = stats.spearmanr(pred, actual)

    return {
        "mse":         round(mse,  8),
        "rmse":        round(rmse, 6),
        "mae":         round(mae,  6),
        "bias":        round(bias, 6),
        "pearson_r":   round(float(corr), 4),
        "ic":          round(float(ic),   4),   # Information Coefficient
    }


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7.B — DIRECTION ACCURACY
# ══════════════════════════════════════════════════════════════════════════════

def compute_direction_accuracy(df: pd.DataFrame) -> dict:
    """
    Measures how often the predicted direction (up/down) matches the actual direction.
    Also breaks down accuracy by prediction quintile and confidence bucket.
    """
    df = df.copy()
    df["actual_direction"]    = (df["next_day_return"] > 0).astype(int)
    df["predicted_direction_"] = (df["predicted_return"] > 0).astype(int)
    df["direction_correct"]   = df["actual_direction"] == df["predicted_direction_"]

    overall = float(df["direction_correct"].mean())

    # Quintile breakdown: does the model do better at extreme predictions?
    df["pred_quintile"] = pd.qcut(df["predicted_return"], q=5,
                                   labels=["Q1 (low)", "Q2", "Q3", "Q4", "Q5 (high)"])
    quintile_acc = (
        df.groupby("pred_quintile", observed=True)["direction_correct"]
        .mean()
        .round(4)
        .to_dict()
    )
    quintile_acc = {str(k): v for k, v in quintile_acc.items()}

    # Confidence bucket breakdown
    df["conf_bucket"] = pd.cut(
        df["prediction_confidence"],
        bins=[0.50, 0.51, 0.52, 0.53, 0.55, 1.0],
        labels=["0.50-0.51", "0.51-0.52", "0.52-0.53", "0.53-0.55", ">0.55"]
    )
    conf_acc = (
        df.groupby("conf_bucket", observed=True)["direction_correct"]
        .agg(["mean", "count"])
        .round(4)
        .to_dict()
    )

    return {
        "direction_accuracy":         round(overall, 4),
        "direction_accuracy_pct":     round(overall * 100, 2),
        "quintile_accuracy":          quintile_acc,
        "high_confidence_accuracy":   round(
            float(df[df["prediction_confidence"] >= 0.52]["direction_correct"].mean()), 4
        ),
    }


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7.C — RETURN SPREAD ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def compute_return_spread(df: pd.DataFrame) -> dict:
    """
    Long-short spread: average actual return of top-quintile predictions
    vs bottom-quintile predictions. This is the key alpha signal metric.
    """
    df = df.copy()
    df["pred_quintile_num"] = pd.qcut(df["predicted_return"], q=5, labels=False)

    top_actual    = df[df["pred_quintile_num"] == 4]["next_day_return"].mean()
    bottom_actual = df[df["pred_quintile_num"] == 0]["next_day_return"].mean()
    spread        = top_actual - bottom_actual

    return {
        "top_quintile_avg_return":    round(float(top_actual),    6),
        "bottom_quintile_avg_return": round(float(bottom_actual), 6),
        "long_short_spread":          round(float(spread),        6),
        "spread_annualised":          round(float(spread * 252),  4),
    }


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7.D — SELECTED TRADES ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def compute_selected_accuracy(df: pd.DataFrame) -> dict:
    """
    Accuracy analysis restricted to trades that were actually selected
    (selected == True in the portfolio). These are the predictions that
    actually drove PnL.
    """
    if "selected" not in df.columns:
        return {}

    sel = df[df["selected"] == True].copy()
    if sel.empty:
        return {}

    correct    = (sel["predicted_return"] > 0) == (sel["next_day_return"] > 0)
    win_rate   = float(correct.mean())

    avg_win    = float(sel[sel["next_day_return"] > 0]["next_day_return"].mean())
    avg_loss   = float(sel[sel["next_day_return"] < 0]["next_day_return"].mean())
    profit_factor = abs(avg_win / avg_loss) if avg_loss != 0 else np.inf

    return {
        "selected_trades":          len(sel),
        "selected_direction_acc":   round(win_rate, 4),
        "selected_win_rate_pct":    round(win_rate * 100, 2),
        "avg_win_return":           round(avg_win,  6),
        "avg_loss_return":          round(avg_loss, 6),
        "profit_factor":            round(profit_factor, 4),
        "expectancy":               round(float(sel["next_day_return"].mean()), 6),
    }


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7.E — MAIN ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def run_analysis(predictions_df: pd.DataFrame = None) -> dict:
    """
    Runs full expected vs actual return analysis.

    Parameters
    ----------
    predictions_df : from Module 4 (data/features/predictions.parquet)
                     must contain: predicted_return, next_day_return,
                                   prediction_confidence, predicted_direction

    Returns
    -------
    analysis dict with all metrics
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        handlers=[logging.StreamHandler()],
    )

    logger.info("=" * 65)
    logger.info("MODULE 7 — EXPECTED vs ACTUAL RETURN ANALYSIS")
    logger.info("=" * 65)

    # ── Load predictions ──────────────────────────────────────────────────
    if predictions_df is None:
        pred_path = FEATURES_DIR / "predictions.parquet"
        if not pred_path.exists():
            raise FileNotFoundError(
                f"predictions.parquet not found at {pred_path}. Run Module 4 first."
            )
        predictions_df = pd.read_parquet(pred_path)

    logger.info(f"Loaded {len(predictions_df):,} prediction rows")
    logger.info(f"Test period: {predictions_df['date'].min().date()} → "
                f"{predictions_df['date'].max().date()}")

    # ── Run analyses ──────────────────────────────────────────────────────
    logger.info("\n[1/4] Computing prediction accuracy metrics...")
    accuracy   = compute_prediction_accuracy(predictions_df)

    logger.info("[2/4] Computing direction accuracy...")
    direction  = compute_direction_accuracy(predictions_df)

    logger.info("[3/4] Computing return spread (IC analysis)...")
    spread     = compute_return_spread(predictions_df)

    logger.info("[4/4] Computing selected-trade accuracy...")
    selected   = compute_selected_accuracy(predictions_df)

    # ── Assemble full analysis dict ───────────────────────────────────────
    analysis = {
        "prediction_accuracy": accuracy,
        "direction_analysis":  direction,
        "return_spread":       spread,
        "selected_accuracy":   selected,
        "data_summary": {
            "total_rows":    len(predictions_df),
            "date_start":    str(predictions_df["date"].min().date()),
            "date_end":      str(predictions_df["date"].max().date()),
            "unique_tickers": int(predictions_df["ticker"].nunique()),
            "unique_dates":   int(predictions_df["date"].nunique()),
        }
    }

    # ── Save outputs ──────────────────────────────────────────────────────
    predictions_df.to_csv(OUTPUTS_DIR / "predictions.csv", index=False)
    logger.info(f"Saved: outputs/predictions.csv ({len(predictions_df):,} rows)")

    with open(OUTPUTS_DIR / "analysis_summary.json", "w") as f:
        json.dump(analysis, f, indent=2, default=str)
    logger.info("Saved: outputs/analysis_summary.json")

    # ── Print summary ─────────────────────────────────────────────────────
    logger.info("\n" + "=" * 65)
    logger.info("MODULE 7 COMPLETE — ANALYSIS RESULTS")
    logger.info("─" * 65)
    logger.info("  PREDICTION ACCURACY")
    logger.info(f"  RMSE                   : {accuracy['rmse']:.6f}")
    logger.info(f"  MAE                    : {accuracy['mae']:.6f}")
    logger.info(f"  Pearson r              : {accuracy['pearson_r']:.4f}")
    logger.info(f"  Information Coefficient: {accuracy['ic']:.4f}")
    logger.info(f"  Prediction Bias        : {accuracy['bias']:+.6f}")
    logger.info("─" * 65)
    logger.info("  DIRECTION ACCURACY")
    logger.info(f"  Overall                : {direction['direction_accuracy_pct']:.2f}%")
    logger.info(f"  High-confidence (>0.52): {direction['high_confidence_accuracy']*100:.2f}%")
    logger.info("─" * 65)
    logger.info("  LONG-SHORT SPREAD (IC ANALYSIS)")
    logger.info(f"  Top quintile avg return : {spread['top_quintile_avg_return']*100:+.4f}%")
    logger.info(f"  Bot quintile avg return : {spread['bottom_quintile_avg_return']*100:+.4f}%")
    logger.info(f"  L/S Spread              : {spread['long_short_spread']*100:+.4f}%")
    logger.info(f"  Annualised spread       : {spread['spread_annualised']*100:+.2f}%")
    logger.info("─" * 65)
    if selected:
        logger.info("  SELECTED TRADES (PORTFOLIO)")
        logger.info(f"  Total trades           : {selected['selected_trades']}")
        logger.info(f"  Win rate               : {selected['selected_win_rate_pct']:.2f}%")
        logger.info(f"  Avg win                : {selected['avg_win_return']*100:+.4f}%")
        logger.info(f"  Avg loss               : {selected['avg_loss_return']*100:+.4f}%")
        logger.info(f"  Profit factor          : {selected['profit_factor']:.3f}")
        logger.info(f"  Expectancy             : {selected['expectancy']*100:+.4f}%")
    logger.info("=" * 65)

    return analysis


if __name__ == "__main__":
    analysis = run_analysis()
