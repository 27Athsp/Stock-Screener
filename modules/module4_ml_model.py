"""
MODULE 4: MACHINE LEARNING MODEL TRAINING
==========================================
Trains three models on the feature matrix produced by Module 3.

Models:
  1. RandomForestRegressor  — predicts next-day return magnitude
  2. XGBRegressor           — predicts next-day return magnitude
  3. LogisticRegression     — predicts direction (up=1 / down=0)

Split strategy:
  Chronological 70/30 split (NOT random) to prevent look-ahead bias.
  Train: earliest 70% of dates | Test: most recent 30%.

Hyperparameter tuning:
  GridSearchCV with TimeSeriesSplit (Module 8) applied to all three models.

Output columns added to test set:
  rf_predicted_return        RandomForest regression prediction
  xgb_predicted_return       XGBoost regression prediction
  predicted_return           ensemble average of RF + XGB predictions
  direction_prob             LogisticRegression P(up) — confidence score
  predicted_direction        1=up / 0=down
  prediction_confidence      max(direction_prob, 1-direction_prob) in [0.5, 1.0]

Saved:
  models/rf_model.pkl        best RandomForest
  models/xgb_model.pkl       best XGBoost
  models/lr_model.pkl        best LogisticRegression
  models/scaler.pkl          StandardScaler fitted on training data
  models/feature_cols.pkl    ordered feature column list
  data/features/predictions.parquet   test-set predictions + actuals
"""

import sys
import pickle
import logging
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error,
    accuracy_score, classification_report,
)

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import FEATURES_DIR, MODELS_DIR, TRAIN_SPLIT, RANDOM_STATE
from modules.module3_features import FEATURE_COLS, TARGET_COL
from modules.module8_optimization import tune_random_forest, tune_xgboost, tune_logistic

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4.A — CHRONOLOGICAL TRAIN / TEST SPLIT
# ══════════════════════════════════════════════════════════════════════════════

def chronological_split(df: pd.DataFrame):
    """
    Splits data chronologically to prevent look-ahead bias.
    Sorts by date, takes first TRAIN_SPLIT fraction as train,
    remainder as test.

    Returns
    -------
    train_df, test_df, cutoff_date
    """
    df = df.sort_values("date").reset_index(drop=True)
    n_train      = int(len(df) * TRAIN_SPLIT)
    train_df     = df.iloc[:n_train].copy()
    test_df      = df.iloc[n_train:].copy()
    cutoff_date  = train_df["date"].max()

    logger.info(f"Train: {len(train_df):,} rows  ({train_df['date'].min().date()} → {cutoff_date.date()})")
    logger.info(f"Test : {len(test_df):,} rows  ({test_df['date'].min().date()} → {test_df['date'].max().date()})")

    return train_df, test_df, cutoff_date


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4.B — SCALING
# ══════════════════════════════════════════════════════════════════════════════

def fit_scaler(X_train: pd.DataFrame):
    """Fits StandardScaler on training data only (no leakage)."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    return scaler, X_train_scaled


def apply_scaler(scaler: StandardScaler, X: pd.DataFrame) -> np.ndarray:
    return scaler.transform(X)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4.C — MODEL TRAINING
# ══════════════════════════════════════════════════════════════════════════════

def train_models(X_train_scaled, y_train_reg, y_train_dir):
    """
    Trains all three models via GridSearchCV (Module 8).
    Returns fitted best estimators.
    """
    logger.info("Tuning RandomForest Regressor...")
    rf_model  = tune_random_forest(X_train_scaled, y_train_reg)

    logger.info("Tuning XGBoost Regressor...")
    xgb_model = tune_xgboost(X_train_scaled, y_train_reg)

    logger.info("Tuning Logistic Regression (direction)...")
    lr_model  = tune_logistic(X_train_scaled, y_train_dir)

    return rf_model, xgb_model, lr_model


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4.D — PREDICTION & METRICS
# ══════════════════════════════════════════════════════════════════════════════

def generate_predictions(
    rf_model, xgb_model, lr_model,
    X_test_scaled, test_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Generates predictions on the test set from all three models.
    Ensembles RF + XGB regression outputs.
    Extracts direction probability from LogisticRegression.
    """
    result = test_df[["ticker", "date", "price_open", "price_close", TARGET_COL]].copy()

    # Regression predictions
    result["rf_predicted_return"]   = rf_model.predict(X_test_scaled)
    result["xgb_predicted_return"]  = xgb_model.predict(X_test_scaled)

    # Ensemble: simple average of both regressors
    result["predicted_return"] = (
        result["rf_predicted_return"] + result["xgb_predicted_return"]
    ) / 2

    # Direction prediction
    lr_probs = lr_model.predict_proba(X_test_scaled)
    # lr classes: 0=down, 1=up
    up_prob_idx = list(lr_model.classes_).index(1)
    result["direction_prob"]         = lr_probs[:, up_prob_idx]
    result["predicted_direction"]    = (result["direction_prob"] >= 0.5).astype(int)
    result["prediction_confidence"]  = result["direction_prob"].apply(
        lambda p: max(p, 1 - p)   # distance from 0.5, bounded [0.5, 1.0]
    )

    return result


def evaluate_models(predictions: pd.DataFrame) -> dict:
    """
    Computes regression and classification metrics on test set predictions.
    """
    actual   = predictions[TARGET_COL]
    pred_ret = predictions["predicted_return"]
    actual_dir = (actual > 0).astype(int)
    pred_dir   = predictions["predicted_direction"]

    metrics = {
        # Regression
        "mse":                   float(mean_squared_error(actual, pred_ret)),
        "rmse":                  float(np.sqrt(mean_squared_error(actual, pred_ret))),
        "mae":                   float(mean_absolute_error(actual, pred_ret)),
        "correlation":           float(actual.corr(pred_ret)),

        # Classification (direction)
        "direction_accuracy":    float(accuracy_score(actual_dir, pred_dir)),
        "avg_confidence":        float(predictions["prediction_confidence"].mean()),

        # RF individual
        "rf_mse":                float(mean_squared_error(actual, predictions["rf_predicted_return"])),
        "rf_corr":               float(actual.corr(predictions["rf_predicted_return"])),

        # XGB individual
        "xgb_mse":               float(mean_squared_error(actual, predictions["xgb_predicted_return"])),
        "xgb_corr":              float(actual.corr(predictions["xgb_predicted_return"])),

        # Data info
        "train_split":           TRAIN_SPLIT,
        "test_rows":             len(predictions),
    }
    return metrics


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4.E — PERSIST MODELS
# ══════════════════════════════════════════════════════════════════════════════

def save_models(rf_model, xgb_model, lr_model, scaler, feature_cols):
    """Pickles all models and the scaler to the models/ directory."""
    artifacts = {
        "rf_model.pkl":       rf_model,
        "xgb_model.pkl":      xgb_model,
        "lr_model.pkl":       lr_model,
        "scaler.pkl":         scaler,
        "feature_cols.pkl":   feature_cols,
    }
    for fname, obj in artifacts.items():
        path = MODELS_DIR / fname
        with open(path, "wb") as f:
            pickle.dump(obj, f)
        logger.info(f"Saved: {path}")


def load_models():
    """Loads all saved model artifacts from models/."""
    artifacts = {}
    for fname in ["rf_model.pkl", "xgb_model.pkl", "lr_model.pkl",
                  "scaler.pkl", "feature_cols.pkl"]:
        path = MODELS_DIR / fname
        with open(path, "rb") as f:
            artifacts[fname.replace(".pkl", "")] = pickle.load(f)
    return artifacts


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4.F — MAIN ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def run_ml_training(features_df: pd.DataFrame = None) -> tuple:
    """
    Runs the full Module 4 + 8 pipeline end-to-end.

    Steps:
      1. Load feature matrix
      2. Chronological train/test split (70/30)
      3. Scale features (fit on train only)
      4. Train + tune all three models (GridSearchCV)
      5. Generate predictions on test set
      6. Evaluate and log metrics
      7. Save models + predictions

    Returns
    -------
    (predictions_df, metrics_dict)
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        handlers=[logging.StreamHandler()],
    )

    logger.info("=" * 65)
    logger.info("MODULE 4 — ML MODEL TRAINING  (+ Module 8: Optimization)")
    logger.info("=" * 65)

    # ── Step 1: Load ─────────────────────────────────────────────────────
    if features_df is None:
        path = FEATURES_DIR / "features.parquet"
        logger.info(f"\n[1/5] Loading feature matrix from {path}...")
        features_df = pd.read_parquet(path)
    logger.info(f"      {len(features_df):,} rows, {len(FEATURE_COLS)} features")

    # ── Step 2: Split ─────────────────────────────────────────────────────
    logger.info("\n[2/5] Chronological train/test split...")
    train_df, test_df, cutoff = chronological_split(features_df)

    X_train = train_df[FEATURE_COLS]
    X_test  = test_df[FEATURE_COLS]

    y_train_reg = train_df[TARGET_COL]
    y_test_reg  = test_df[TARGET_COL]

    # Direction labels: 1=up (positive return), 0=down/flat
    y_train_dir = (y_train_reg > 0).astype(int)

    logger.info(f"      Up days in train: {y_train_dir.mean()*100:.1f}%")

    # ── Step 3: Scale ─────────────────────────────────────────────────────
    logger.info("\n[3/5] Scaling features...")
    scaler, X_train_scaled = fit_scaler(X_train)
    X_test_scaled          = apply_scaler(scaler, X_test)
    logger.info("      StandardScaler fitted on training data only.")

    # ── Step 4: Train + Tune ──────────────────────────────────────────────
    logger.info("\n[4/5] Training models with GridSearchCV (TimeSeriesSplit)...")
    rf_model, xgb_model, lr_model = train_models(
        X_train_scaled, y_train_reg, y_train_dir
    )

    # ── Step 5: Predict + Evaluate ────────────────────────────────────────
    logger.info("\n[5/5] Generating predictions and evaluating...")
    predictions = generate_predictions(
        rf_model, xgb_model, lr_model,
        X_test_scaled, test_df,
    )
    metrics = evaluate_models(predictions)

    # ── Save ──────────────────────────────────────────────────────────────
    save_models(rf_model, xgb_model, lr_model, scaler, FEATURE_COLS)
    pred_path = FEATURES_DIR / "predictions.parquet"
    predictions.to_parquet(pred_path, index=False)
    logger.info(f"Predictions saved: {pred_path}")

    # ── Summary ───────────────────────────────────────────────────────────
    logger.info("\n" + "=" * 65)
    logger.info("MODULE 4 COMPLETE")
    logger.info(f"  Test rows              : {metrics['test_rows']:,}")
    logger.info(f"  Direction accuracy     : {metrics['direction_accuracy']*100:.2f}%")
    logger.info(f"  Ensemble RMSE          : {metrics['rmse']:.6f}")
    logger.info(f"  Ensemble Correlation   : {metrics['correlation']:.4f}")
    logger.info(f"  RF  RMSE               : {np.sqrt(metrics['rf_mse']):.6f}  |  Corr: {metrics['rf_corr']:.4f}")
    logger.info(f"  XGB RMSE               : {np.sqrt(metrics['xgb_mse']):.6f}  |  Corr: {metrics['xgb_corr']:.4f}")
    logger.info(f"  Avg confidence         : {metrics['avg_confidence']:.4f}")
    logger.info("=" * 65)

    # Direction report
    actual_dir = (predictions[TARGET_COL] > 0).astype(int)
    logger.info("\nClassification Report (direction):")
    print(classification_report(actual_dir, predictions["predicted_direction"],
                                target_names=["Down", "Up"]))

    return predictions, metrics


if __name__ == "__main__":
    predictions, metrics = run_ml_training()
    print("\nSample predictions:")
    print(predictions[["ticker", "date", TARGET_COL,
                        "predicted_return", "direction_prob",
                        "prediction_confidence"]].head(10).to_string(index=False))
