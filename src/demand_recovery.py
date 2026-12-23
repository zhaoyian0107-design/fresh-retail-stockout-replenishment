"""Right-censored hourly demand recovery via intraday profile scaling (sell-out spike excluded)."""

import numpy as np
import pandas as pd


def extract_hourly_matrices(df):
    """Stack 24-hour array columns into (N, 24) numpy float/int matrices."""
    hours_sale = np.vstack(df["hours_sale"].to_numpy()).astype(np.float64)
    hours_oos = np.vstack(df["hours_stock_status"].to_numpy()).astype(np.int8)
    return hours_sale, hours_oos


def fit_intraday_profiles(df, hours_sale, split_col="split", train_value="train"):
    """Fit 16h business-hour (6:00-21:59) demand weights on full-day in-stock training rows only.

    Grouped by (first_category_id, is_weekend) with global fallback to guarantee zero leakage.
    """
    is_weekend = (df["dt"].dt.dayofweek >= 5).astype(np.int8).to_numpy()
    m_fit = (df[split_col].to_numpy() == train_value) & (df["stock_hour6_22_cnt"].to_numpy() == 0)

    sale_biz = hours_sale[:, 6:22]
    global_sum = sale_biz[m_fit].sum(axis=0)
    global_w = global_sum / max(float(global_sum.sum()), 1e-12)

    profiles = {}
    cats = df["first_category_id"].to_numpy()
    for cat in np.unique(cats):
        for wk in (0, 1):
            m = m_fit & (cats == cat) & (is_weekend == wk)
            if m.sum() >= 30:
                s = sale_biz[m].sum(axis=0)
                tot = float(s.sum())
                profiles[(int(cat), int(wk))] = (s / tot) if tot > 1e-9 else global_w
            else:
                profiles[(int(cat), int(wk))] = global_w

    return profiles, global_w


def recover_censored_demand(
    df,
    hours_sale,
    hours_oos,
    profiles,
    global_w,
    min_weight=0.25,
    max_mult=3.0,
    exclude_sellout_hour=True,
):
    """Vectorized right-censored demand recovery.

    When exclude_sellout_hour=True, excludes the last in-stock hour immediately preceding
    each 0->1 stockout transition from the scaling ratio while keeping full observed sales as floor.
    """
    is_weekend = (df["dt"].dt.dayofweek >= 5).astype(np.int8).to_numpy()
    cats = df["first_category_id"].to_numpy()
    keys = list(zip(cats.astype(int), is_weekend.astype(int)))
    w_matrix = np.vstack([profiles.get(k, global_w) for k in keys])

    sale_biz = hours_sale[:, 6:22]
    sale_nonbiz = hours_sale[:, :6].sum(axis=1) + hours_sale[:, 22:].sum(axis=1)
    oos_biz = hours_oos[:, 6:22]

    if exclude_sellout_hour:
        flip_0_to_1 = (oos_biz[:, :-1] == 0) & (oos_biz[:, 1:] == 1)
        last_instock = np.zeros_like(oos_biz, dtype=bool)
        last_instock[:, :-1] = flip_0_to_1
        clean_mask = (oos_biz == 0) & (~last_instock)
    else:
        clean_mask = oos_biz == 0

    obs_biz_sale = (sale_biz * clean_mask).sum(axis=1)
    valid_weight = (w_matrix * clean_mask).sum(axis=1)

    demand_rec = np.full(len(df), np.nan, dtype=np.float64)
    ok = valid_weight >= min_weight
    mult = np.minimum(1.0 / valid_weight[ok], max_mult)
    rec = obs_biz_sale[ok] * mult + sale_nonbiz[ok]
    demand_rec[ok] = np.maximum(rec, df["sale_amount"].to_numpy()[ok])

    return demand_rec, valid_weight
