"""Shared portfolio calculations for the UI and scripting API."""
import itertools
import random
import pandas as pd
import numpy as np
from trade_stats import (drawdown_stats, ordered_profits, basic_stats, consec_streaks, max_stagnation_days, equity_regression)

def _ensure_columns(df: pd.DataFrame, label: str) -> pd.DataFrame:
    col_map = {}

    def _first(targets, dest):
        for c in targets:
            if c in df.columns and dest not in col_map.values():
                col_map[c] = dest
                return

    _first(["open_time","Open time","Open time ($)","Time"],   "open_time")
    _first(["close_time","Close time"],                        "close_time")
    _first(["symbol","Symbol"],                                "symbol")
    _first(["type","Type","Direction"],                        "type")
    _first(["net_profit","P/L in money","Profit","profit"],    "net_profit")
    _first(["open_price","Open price","Price"],                "open_price")
    _first(["close_price","Close price"],                      "close_price")
    _first(["volume","Volume","Size","size"],                  "volume")
    _first(["commission","Commission"],                        "commission")
    _first(["swap","Swap"],                                    "swap")
    _first(["comment","Comment"],                              "comment")

    df = df.rename(columns=col_map)

    if "net_profit" not in df.columns:
        for c in ["profit","Profit","P/L"]:
            if c in df.columns:
                comm  = pd.to_numeric(df.get("commission", 0), errors="coerce").fillna(0)
                swap_ = pd.to_numeric(df.get("swap", 0),       errors="coerce").fillna(0)
                df["net_profit"] = pd.to_numeric(df[c], errors="coerce").fillna(0) + comm + swap_
                break

    for tc in ["open_time","close_time"]:
        if tc in df.columns:
            df[tc] = pd.to_datetime(df[tc], dayfirst=True, errors="coerce")

    if "net_profit" in df.columns:
        df["net_profit"] = pd.to_numeric(df["net_profit"], errors="coerce").fillna(0)
        df["win"] = df["net_profit"] > 0

    df["_strategy"] = label
    df["_ea"]       = label   # EA = the uploaded filename stem
    return df


def _scale_df(df: pd.DataFrame, multiplier: float) -> pd.DataFrame:
    """Return a copy of df with net_profit scaled by multiplier."""
    out = df.copy()
    out["net_profit"] = out["net_profit"] * multiplier
    if "win" in out.columns:
        out["win"] = out["net_profit"] > 0
    return out


def _get_effective_dfs(strategy_dfs: dict, lot_overrides: dict) -> dict:
    """Return strategy_dfs with lot-scaled copies substituted where overrides exist."""
    result = {}
    for label, df in strategy_dfs.items():
        mult = lot_overrides.get(label, 1.0)
        result[label] = _scale_df(df, mult) if mult != 1.0 else df
    return result


def _combine(dfs_dict: dict, deposit: float) -> pd.DataFrame:
    if not dfs_dict:
        return pd.DataFrame()
    combined = pd.concat([d.copy() for d in dfs_dict.values()], ignore_index=True)
    if "close_time" in combined.columns:
        combined = combined.sort_values("close_time").reset_index(drop=True)
    if "net_profit" in combined.columns:
        combined["equity"] = deposit + combined["net_profit"].cumsum()
    return combined


def _get_active_df(view_mode: str, eff_dfs: dict, portfolios: dict, deposit: float):
    if view_mode == "Portfolio (all)":
        return _combine(eff_dfs, deposit), "Portfolio (all)"
    if view_mode in portfolios:
        members = {k: eff_dfs[k] for k in portfolios[view_mode] if k in eff_dfs}
        return _combine(members, deposit), view_mode
    if view_mode in eff_dfs:
        df = eff_dfs[view_mode].copy()
        if "close_time" in df.columns:
            df = df.sort_values("close_time").reset_index(drop=True)
        if "net_profit" in df.columns:
            df["equity"] = deposit + df["net_profit"].cumsum()
        return df, view_mode
    return pd.DataFrame(), view_mode


def _calc_stats(df: pd.DataFrame, deposit: float) -> dict:
    s = {}
    if df.empty or "net_profit" not in df.columns:
        return s
    profits = ordered_profits(df)   # close_time order — matters for DD & streaks
    s.update(basic_stats(profits))

    # Avg lot size
    if "volume" in df.columns:
        s["avg_lot"] = float(pd.to_numeric(df["volume"], errors="coerce").mean())
    else:
        s["avg_lot"] = 0.0

    # Balance-based DD, MT5 convention (% relative to peak at deepest point)
    _dd = drawdown_stats(profits, deposit)
    s["max_dd"]       = _dd["max_dd"]
    s["max_dd_pct"]   = _dd["max_dd_pct"]
    s["ret_dd_ratio"] = s["net_profit"] / abs(s["max_dd"]) if s["max_dd"] else 0

    s.update(consec_streaks(profits))

    if "close_time" in df.columns:
        vc = df["close_time"].dropna()
        vo = df["open_time"].dropna() if "open_time" in df.columns else vc
        if not vc.empty:
            s["start_date"]         = vo.min() if not vo.empty else vc.min()
            s["end_date"]           = vc.max()
            days                    = max((s["end_date"] - s["start_date"]).days, 1)
            s["years"]              = days / 365.25
            s["yearly_avg_profit"]  = s["net_profit"] / s["years"]
            s["monthly_avg_profit"] = s["net_profit"] / max(days / 30.44, 1)
            s["cagr"]               = ((deposit + s["net_profit"]) / deposit) ** (1 / s["years"]) - 1

    if "close_time" in df.columns:
        s["max_stagnation_days"] = max_stagnation_days(df, deposit)

    # Monthly tables — both $ and %
    if "close_time" in df.columns:
        mdf = df[["close_time","net_profit"]].dropna().copy()
        mdf["year"]  = mdf["close_time"].dt.year
        mdf["month"] = mdf["close_time"].dt.month
        monthly = mdf.groupby(["year","month"])["net_profit"].sum().reset_index()
        pivot_d = monthly.pivot(index="year", columns="month", values="net_profit").fillna(0)
        pivot_d.columns = [pd.Timestamp(2000, int(m), 1).strftime("%b") for m in pivot_d.columns]
        pivot_d["YTD"] = pivot_d.sum(axis=1)
        s["monthly_table_dollar"] = pivot_d

        # % — each month relative to deposit
        pivot_p = pivot_d.copy()
        for col in pivot_p.columns:
            pivot_p[col] = pivot_p[col] / deposit * 100
        s["monthly_table_pct"] = pivot_p

    return s

