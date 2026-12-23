"""Newsvendor counterfactual simulation, exact Lagrangian solver, and Gurobi SAA optimizer."""

import numpy as np
import pandas as pd
import gurobipy as gp
from gurobipy import GRB

# (tier, unit_cost c, stockout_penalty Cu, overage_penalty Co, critical_fractile q*)
TIER_PARAMS_BASE = [
    ("A", 12.0, 8.0, 2.0, 0.80),
    ("B", 10.0, 7.0, 3.0, 0.70),
    ("C",  8.0, 5.0, 5.0, 0.50),
]

TIER_PARAMS_HETEROGENEOUS = [
    ("A", 10.0, 20.0, 2.0, 20.0 / 22.0),
    ("B", 10.0,  7.0, 3.0,  0.70),
    ("C", 10.0,  2.5, 5.0,  2.5 / 7.5),
]


def assign_category_tiers(df, tier_params=TIER_PARAMS_BASE, cats_sorted=None):
    """Map first_category_id to parametric cost tiers (Normalized Cost Index, not currency)."""
    out = df.copy()
    out["first_category_id"] = out["first_category_id"].astype(int)
    if cats_sorted is None:
        cats_sorted = sorted(out["first_category_id"].unique())
    tier_map = {cid: tier_params[i % len(tier_params)] for i, cid in enumerate(cats_sorted)}
    out["tier"] = out["first_category_id"].map(lambda x: tier_map[x][0])
    out["c"] = out["first_category_id"].map(lambda x: tier_map[x][1]).astype(float)
    out["cu"] = out["first_category_id"].map(lambda x: tier_map[x][2]).astype(float)
    out["co"] = out["first_category_id"].map(lambda x: tier_map[x][3]).astype(float)
    out["q_star"] = out["first_category_id"].map(lambda x: tier_map[x][4]).astype(float)
    return out


def newsvendor_order_direct(df, prefix):
    """Direct critical-fractile lookup: A->P80, B->P70, C->P50."""
    q_arr = np.zeros(len(df), dtype=float)
    t = df["tier"].to_numpy()
    q_arr[t == "A"] = df.loc[t == "A", f"{prefix}_p80"].to_numpy()
    q_arr[t == "B"] = df.loc[t == "B", f"{prefix}_p70"].to_numpy()
    q_arr[t == "C"] = df.loc[t == "C", f"{prefix}_p50"].to_numpy()
    return np.clip(q_arr, 0.0, None)


def row_mismatch_cost(df, order_arr, cu_arr=None, co_arr=None, target_col="demand_rec"):
    """Per-row normalized mismatch cost index: Cu * max(D - Q, 0) + Co * max(Q - D, 0)."""
    q = np.clip(np.asarray(order_arr, dtype=float), 0.0, None)
    d = df[target_col].to_numpy()
    cu = df["cu"].to_numpy() if cu_arr is None else cu_arr
    co = df["co"].to_numpy() if co_arr is None else co_arr
    return cu * np.maximum(d - q, 0.0) + co * np.maximum(q - d, 0.0)


def evaluate_orders(df, order_arr, name, c_arr=None, cu_arr=None, co_arr=None, target_col="demand_rec"):
    """Evaluate fill rate, waste rate, normalized cost index, and golden-subset cost per row."""
    q = np.clip(np.asarray(order_arr, dtype=float), 0.0, None)
    d = df[target_col].to_numpy()
    c = df["c"].to_numpy() if c_arr is None else c_arr
    cu = df["cu"].to_numpy() if cu_arr is None else cu_arr
    co = df["co"].to_numpy() if co_arr is None else co_arr

    sold = np.minimum(q, d)
    under = np.maximum(d - q, 0.0)
    over = np.maximum(q - d, 0.0)
    cost_vec = cu * under + co * over
    m_gold = (df["stock_hour6_22_cnt"] == 0).to_numpy()

    return {
        "Strategy": name,
        "Fill_Rate": f"{sold.sum() / max(d.sum(), 1e-9):.2%}",
        "Waste_Rate": f"{over.sum() / max(q.sum(), 1e-9):.2%}",
        "Underage_Idx": round(float((cu * under).sum()), 1),
        "Overage_Idx": round(float((co * over).sum()), 1),
        "Total_Cost_Idx": round(float(cost_vec.sum()), 1),
        "Gold_Cost_Per_Row": round(float(cost_vec[m_gold].mean()), 3) if m_gold.any() else np.nan,
        "Total_Spend_Idx": round(float((c * q).sum()), 1),
    }


def paired_date_rel_savings_ci(df, cost_new, cost_ref, B=2000, seed=42):
    """Paired date-clustered bootstrap for relative cost reduction: (ref - new) / ref."""
    rng = np.random.default_rng(seed)
    uniq_d, inv = np.unique(df["dt"].to_numpy(), return_inverse=True)
    G = len(uniq_d)
    s_new = np.bincount(inv, weights=cost_new, minlength=G)
    s_ref = np.bincount(inv, weights=cost_ref, minlength=G)
    idx = rng.integers(0, G, size=(B, G))
    tot_new = s_new[idx].sum(axis=1)
    tot_ref = s_ref[idx].sum(axis=1)
    rel = (tot_ref - tot_new) / tot_ref
    est = float((cost_ref.sum() - cost_new.sum()) / cost_ref.sum())
    lo, hi = np.quantile(rel, [0.025, 0.975])
    return est, float(lo), float(hi)


def solve_store_day_gurobi(items, scenarios, prob, d, cost, cu, co, budget, q_fallback):
    """Multi-scenario SAA LP via gurobipy (extensible MILP framework for integer MOQ / capacity).

    Falls back to budget-feasible pro-rata scaling if solver status is non-optimal.
    """
    m = gp.Model("fresh_store_day")
    m.Params.OutputFlag = 0

    Q = m.addVars(items, lb=0.0, name="Q")
    u = m.addVars(items, scenarios, lb=0.0, name="u")
    o = m.addVars(items, scenarios, lb=0.0, name="o")

    m.addConstrs((u[i, s] >= d[i, s] - Q[i] for i in items for s in scenarios), name="underage")
    m.addConstrs((o[i, s] >= Q[i] - d[i, s] for i in items for s in scenarios), name="overage")
    m.addConstr(gp.quicksum(cost[i] * Q[i] for i in items) <= budget, name="budget")

    m.setObjective(
        gp.quicksum(prob[s] * (cu[i] * u[i, s] + co[i] * o[i, s]) for i in items for s in scenarios),
        GRB.MINIMIZE,
    )
    m.optimize()

    if m.Status == GRB.OPTIMAL:
        return np.array([Q[i].X for i in items], dtype=float), float(m.ObjVal)

    spend = float(np.sum(cost * q_fallback))
    scale = min(1.0, budget / max(spend, 1e-9))
    return np.asarray(q_fallback, dtype=float) * scale, np.nan


def solve_budget_newsvendor_exact(D, P, cost, cu_, co_, budget):
    """Exact fractional-knapsack / Lagrangian multiplier solution for single-budget continuous SAA."""
    n, _ = D.shape
    order = np.argsort(D, axis=1)
    ds = np.take_along_axis(D, order, 1)
    F = np.cumsum(P[order], axis=1)
    d_prev = np.hstack([np.zeros((n, 1)), ds[:, :-1]])
    widths = np.maximum(ds - d_prev, 0.0)
    F_before = np.hstack([np.zeros((n, 1)), F[:, :-1]])
    marg_gain = cu_[:, None] * (1.0 - F_before) - co_[:, None] * F_before
    ratio = marg_gain / cost[:, None]

    pos = (widths > 1e-12) & (ratio > 0.0)
    ii, kk = np.where(pos)
    if len(ii) == 0:
        return np.zeros(n, dtype=float), float(np.sum(P[None, :] * cu_[:, None] * D))

    r_flat = ratio[ii, kk]
    w_flat = widths[ii, kk]
    c_flat = cost[ii] * w_flat
    sort_idx = np.argsort(-r_flat, kind="mergesort")

    Q = np.zeros(n, dtype=float)
    rem = float(budget)
    for idx in sort_idx:
        if rem <= 1e-12:
            break
        seg_cost = c_flat[idx]
        if seg_cost <= rem:
            Q[ii[idx]] += w_flat[idx]
            rem -= seg_cost
        else:
            Q[ii[idx]] += rem / cost[ii[idx]]
            rem = 0.0

    exp_cost = float(
        np.sum(
            P[None, :]
            * (
                cu_[:, None] * np.maximum(D - Q[:, None], 0.0)
                + co_[:, None] * np.maximum(Q[:, None] - D, 0.0)
            )
        )
    )
    return Q, exp_cost
