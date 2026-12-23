"""Leak-free panel feature engineering and LightGBM multi-quantile training."""

import time
import numpy as np
import pandas as pd
import lightgbm as lgb

QUANTILES = [0.10, 0.30, 0.50, 0.70, 0.80, 0.90]

CAT_COLS = ["city_id", "store_id", "product_id", "first_category_id", "second_category_id"]

COMMON_FEATS = [
    "city_id", "store_id", "product_id", "first_category_id", "second_category_id",
    "dayofweek", "is_weekend", "holiday_flag", "day_of_month", "month",
    "activity_flag", "discount", "discount_depth", "is_micro_discount", "promo_streak",
    "precpt", "avg_temperature", "avg_humidity", "avg_wind_level",
    "lag1_stockout_hrs", "roll_stockout_rate_7",
]

FEATS_RAW = COMMON_FEATS + ["raw_lag_1", "raw_lag_7", "raw_lag_14", "raw_roll_mean_7", "raw_roll_mean_28"]
FEATS_REC = COMMON_FEATS + ["rec_lag_1", "rec_lag_7", "rec_lag_14", "rec_roll_mean_7", "rec_roll_mean_28"]


def compute_promo_streak(act_arr, store_arr, prod_arr):
    """Linear-time scan of consecutive active promotion days per (store_id, product_id)."""
    n = len(act_arr)
    streak = np.zeros(n, dtype=np.int16)
    cur = 0
    for i in range(n):
        if i > 0 and (store_arr[i] != store_arr[i - 1] or prod_arr[i] != prod_arr[i - 1]):
            cur = 0
        if act_arr[i] == 1:
            cur += 1
        else:
            cur = 0
        streak[i] = cur
    return streak


def build_panel_features(df, quantiles=QUANTILES):
    """Construct leak-free calendar, promotion, lag, rolling, and empirical quantile features.

    Assumes df is sorted by (store_id, product_id, dt) and already contains 'demand_rec'.
    """
    out = df.copy()
    out["dayofweek"] = out["dt"].dt.dayofweek.astype("int8")
    out["is_weekend"] = (out["dayofweek"] >= 5).astype("int8")
    out["day_of_month"] = out["dt"].dt.day.astype("int8")
    out["month"] = out["dt"].dt.month.astype("int8")

    out["discount_depth"] = (1.0 - out["discount"]).clip(lower=0.0)
    out["is_micro_discount"] = ((out["activity_flag"] == 0) & (out["discount"] < 1.0)).astype("int8")
    out["promo_streak"] = compute_promo_streak(
        out["activity_flag"].to_numpy(),
        out["store_id"].to_numpy(),
        out["product_id"].to_numpy(),
    )

    # Strictly shifted lag/rolling features (horizon H=1 day, zero same-day leakage)
    g = out.groupby(["store_id", "product_id"], sort=False)
    out["raw_lag_1"] = g["sale_amount"].shift(1)
    out["raw_lag_7"] = g["sale_amount"].shift(7)
    out["raw_lag_14"] = g["sale_amount"].shift(14)

    out["rec_lag_1"] = g["demand_rec"].shift(1)
    out["rec_lag_7"] = g["demand_rec"].shift(7)
    out["rec_lag_14"] = g["demand_rec"].shift(14)

    out["lag1_stockout_hrs"] = g["stock_hour6_22_cnt"].shift(1)
    out["oos_rate_lag1"] = out["lag1_stockout_hrs"] / 16.0

    g2 = out.groupby(["store_id", "product_id"], sort=False)
    out["raw_roll_mean_7"] = g2["raw_lag_1"].rolling(7, min_periods=1).mean().reset_index(level=[0, 1], drop=True)
    out["raw_roll_mean_28"] = g2["raw_lag_1"].rolling(28, min_periods=1).mean().reset_index(level=[0, 1], drop=True)
    out["rec_roll_mean_7"] = g2["rec_lag_1"].rolling(7, min_periods=1).mean().reset_index(level=[0, 1], drop=True)
    out["rec_roll_mean_28"] = g2["rec_lag_1"].rolling(28, min_periods=1).mean().reset_index(level=[0, 1], drop=True)
    out["roll_stockout_rate_7"] = g2["oos_rate_lag1"].rolling(7, min_periods=1).mean().reset_index(level=[0, 1], drop=True)

    for q in quantiles:
        out[f"emp_q{int(q*100)}"] = g2["raw_lag_1"].rolling(28, min_periods=5).quantile(q).reset_index(level=[0, 1], drop=True)

    for c in CAT_COLS:
        out[c] = out[c].astype("category")

    return out


def pinball_loss(y_true, y_pred, q):
    """Pinball (quantile) loss at quantile level q in (0, 1)."""
    diff = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.mean(np.maximum(q * diff, (q - 1.0) * diff)))


def train_lgb_quantiles(train_df, feat_cols, target_col, quantiles=QUANTILES, random_state=42):
    """Train LightGBM quantile regressors with frozen hyperparameters."""
    t0 = time.time()
    models = {}
    for q in quantiles:
        model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=q,
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=63,
            subsample_for_bin=100000,
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(train_df[feat_cols], train_df[target_col])
        models[q] = model
    return models, time.time() - t0


def predict_lgb_quantiles(models, eval_df, feat_cols, quantiles=QUANTILES):
    """Predict non-negative, monotonically non-crossing quantiles."""
    preds = {}
    for q in quantiles:
        preds[q] = np.clip(models[q].predict(eval_df[feat_cols]), 0.0, None)
    for i in range(1, len(quantiles)):
        q_prev, q_cur = quantiles[i - 1], quantiles[i]
        preds[q_cur] = np.maximum(preds[q_cur], preds[q_prev])
    return preds
