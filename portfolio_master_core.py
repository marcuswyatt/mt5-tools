"""Shared portfolio calculations for the UI and scripting API."""
import itertools
import random
import pandas as pd
import numpy as np
from trade_stats import (drawdown_stats, ordered_profits, basic_stats, consec_streaks, max_stagnation_days, equity_regression)

GENERIC_COMMENTS = {"manual", "ultimate breakout system"}

def _normalise(df: pd.DataFrame, label: str) -> pd.DataFrame:
    df = df.copy()  # ensure we never mutate the original
    col_map = {}
    def _f(targets, dest):
        for c in targets:
            if c in df.columns and dest not in col_map.values():
                col_map[c] = dest; return
    _f(["open_time","Open time","Open time ($)","Time"],  "open_time")
    _f(["close_time","Close time"],                       "close_time")
    _f(["symbol","Symbol"],                               "symbol")
    _f(["type","Type","Direction"],                       "type")
    _f(["net_profit","P/L in money","Profit","profit"],   "net_profit")
    _f(["volume","Volume","Size","size"],                  "volume")
    _f(["commission","Commission"],                        "commission")
    _f(["swap","Swap"],                                    "swap")
    df = df.rename(columns=col_map)
    if "net_profit" not in df.columns:
        for c in ["profit","Profit","P/L"]:
            if c in df.columns:
                comm  = pd.to_numeric(df.get("commission",0), errors="coerce").fillna(0)
                swap_ = pd.to_numeric(df.get("swap",0),       errors="coerce").fillna(0)
                df["net_profit"] = pd.to_numeric(df[c], errors="coerce").fillna(0)+comm+swap_
                break
    for tc in ["open_time","close_time"]:
        if tc in df.columns:
            df[tc] = pd.to_datetime(df[tc], dayfirst=True, errors="coerce")
    if "net_profit" in df.columns:
        df["net_profit"] = pd.to_numeric(df["net_profit"], errors="coerce").fillna(0)
    df["_strategy"] = label
    df["_ea"]       = label   # EA = the uploaded filename stem
    return df


def _full_stats(df: pd.DataFrame, deposit: float, idx: int, custom_name: str) -> dict:
    s = {}
    if df.empty or "net_profit" not in df.columns:
        return s

    label   = df["_strategy"].iloc[0] if "_strategy" in df.columns else f"#{idx}"
    symbol  = df["symbol"].iloc[0] if "symbol" in df.columns else ""
    profits = df["net_profit"].fillna(0)

    s["#"]              = idx
    s["Strategy Name"]  = custom_name if custom_name else label
    s["Symbol"]         = str(symbol).split(".")[0] if symbol else ""
    s["# Trades"]       = len(df)
    s["Net Profit ($)"] = round(float(profits.sum()), 2)
    s["Avg Win ($)"]    = round(float(profits[profits > 0].mean()), 2) if (profits > 0).any() else 0.0
    s["Avg Loss ($)"]   = round(float(profits[profits < 0].mean()), 2) if (profits < 0).any() else 0.0
    s["% Wins"]         = round(float((profits > 0).sum() / len(profits) * 100), 2)

    gp = float(profits[profits > 0].sum())
    gl = float(profits[profits < 0].sum())
    s["Profit Factor"]  = round(gp / abs(gl), 2) if gl else 999.0

    if "commission" in df.columns:
        s["Commissions ($)"] = round(float(pd.to_numeric(df["commission"], errors="coerce").fillna(0).sum()), 2)
    else:
        s["Commissions ($)"] = 0.0

    # Balance-based DD in close_time order, MT5 convention (% of peak)
    _dd = drawdown_stats(ordered_profits(df), deposit)
    s["Max DD ($)"]   = _dd["max_dd"]
    s["Max DD (%)"]   = _dd["max_dd_pct"]
    s["Ret/DD"]       = round(s["Net Profit ($)"] / abs(s["Max DD ($)"]), 2) if s["Max DD ($)"] else 0.0

    if "close_time" in df.columns and "open_time" in df.columns:
        vc = df["close_time"].dropna(); vo = df["open_time"].dropna()
        if not vc.empty:
            start = vo.min() if not vo.empty else vc.min()
            end   = vc.max()
            days  = max((end - start).days, 1)
            yrs   = days / 365.25
            s["Annual Profit ($)"] = round(s["Net Profit ($)"] / yrs, 2)
            s["Annual Profit (%)"] = round(s["Net Profit ($)"] / deposit / yrs * 100, 2)
        else:
            s["Annual Profit ($)"] = s["Annual Profit (%)"] = 0.0
    else:
        s["Annual Profit ($)"] = s["Annual Profit (%)"] = 0.0



    if "close_time" in df.columns:
        vc2 = df["close_time"].dropna()
        if not vc2.empty:
            total_days = max((vc2.max() - vc2.min()).days, 1)
            max_stag = max_stagnation_days(df, deposit)
            s["Stagnation (days)"] = max_stag
            s["Stagnation (%)"]    = round(max_stag / total_days * 100, 2)
        else:
            s["Stagnation (days)"] = 0; s["Stagnation (%)"] = 0.0
    else:
        s["Stagnation (days)"] = 0; s["Stagnation (%)"] = 0.0

    # Stability (R² of daily curve vs calendar days) and Growth Quality
    # (annualised return % × R²) — regressing on calendar time, not trade
    # index, so bursts of trade density don't distort the fit.
    _reg = equity_regression(df, deposit)
    s["Stability"]      = _reg["stability"]        # 0-100
    s["Growth Quality"] = _reg["growth_quality"]   # ~annual % × R²

    return s


def _daily_pnl(df: pd.DataFrame) -> pd.Series:
    if df.empty or "close_time" not in df.columns or "net_profit" not in df.columns:
        return pd.Series(dtype=float)
    tmp = df[["close_time","net_profit"]].dropna().copy()
    tmp["date"] = pd.to_datetime(tmp["close_time"]).dt.tz_localize(None).dt.normalize()
    return tmp.groupby("date")["net_profit"].sum()


def _pairwise_corr(series: dict, day_mask: pd.Index = None) -> pd.DataFrame:
    """Pairwise daily-P&L correlation. Each pair is computed only over the
    OVERLAP of the two strategies' active date ranges (zero-filled within it),
    so a strategy with a short history doesn't look like a diversifier just
    because it didn't exist for most of the other's life.
    day_mask, if given, further restricts the days considered (e.g. DD days)."""
    labels = list(series.keys())
    n = len(labels)
    mat = pd.DataFrame(np.eye(n), index=labels, columns=labels)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = series[labels[i]], series[labels[j]]
            r = 0.0
            if not a.empty and not b.empty:
                lo = max(a.index.min(), b.index.min())
                hi = min(a.index.max(), b.index.max())
                if lo <= hi:
                    idx = pd.date_range(lo, hi, freq="D")
                    if day_mask is not None:
                        idx = idx.intersection(day_mask)
                    if len(idx) >= 5:
                        av = a.reindex(idx, fill_value=0.0)
                        bv = b.reindex(idx, fill_value=0.0)
                        if av.std() > 0 and bv.std() > 0:
                            r = float(av.corr(bv))
            mat.iloc[i, j] = mat.iloc[j, i] = round(r, 6) if np.isfinite(r) else 0.0
    return mat


def _correlation_matrix(dfs: dict) -> pd.DataFrame:
    series = {lbl: _daily_pnl(df) for lbl, df in dfs.items()}
    return _pairwise_corr(series)


def _conditional_correlation(dfs: dict, deposit: float) -> pd.DataFrame:
    """Correlation computed only on days where the combined portfolio is in drawdown."""
    series  = {lbl: _daily_pnl(df) for lbl, df in dfs.items()}
    aligned = pd.DataFrame(series).fillna(0)
    combined_daily = aligned.sum(axis=1)
    cum = deposit + combined_daily.cumsum()
    in_dd = cum < cum.cummax()
    dd_days = aligned.index[in_dd]
    if len(dd_days) < 5:
        return _pairwise_corr(series)   # fallback if not enough drawdown days
    return _pairwise_corr(series, day_mask=pd.DatetimeIndex(dd_days))


def _portfolio_exceeds_corr(members: list, corr_matrix: pd.DataFrame, max_corr: float) -> bool:
    for a, b in itertools.combinations(members, 2):
        if a in corr_matrix.index and b in corr_matrix.columns:
            if abs(corr_matrix.loc[a, b]) > max_corr:
                return True
    return False


def _avg_correlation(members: list, corr_matrix: pd.DataFrame) -> float:
    """Average pairwise correlation across all member pairs."""
    pairs = list(itertools.combinations(members, 2))
    if not pairs:
        return 0.0
    vals = []
    for a, b in pairs:
        if a in corr_matrix.index and b in corr_matrix.columns:
            vals.append(abs(corr_matrix.loc[a, b]))
    return round(float(np.mean(vals)), 4) if vals else 0.0


def _diversity_bonus(members: list, dfs: dict) -> float:
    """
    Returns a bonus score 0.0–1.0 based on:
      - Symbol diversity (unique symbols / n_members)
      - Session diversity (strategies trading at different hours)
    """
    if len(members) < 2:
        return 0.0

    symbols = []
    hour_sets = []
    for m in members:
        df = dfs.get(m)
        if df is None: continue
        # Symbol
        if "symbol" in df.columns:
            sym = str(df["symbol"].iloc[0]).split(".")[0].upper()
            symbols.append(sym)
        # Trading hours — get modal hour of closes
        if "close_time" in df.columns:
            hrs = pd.to_datetime(df["close_time"], errors="coerce").dt.hour.dropna()
            if not hrs.empty:
                hour_sets.append(set(hrs.value_counts().head(6).index.tolist()))

    sym_score = len(set(symbols)) / len(members) if symbols else 0.0

    session_score = 0.0
    if len(hour_sets) >= 2:
        overlaps = []
        for h1, h2 in itertools.combinations(hour_sets, 2):
            if h1 | h2:
                overlaps.append(len(h1 & h2) / len(h1 | h2))
        session_score = 1.0 - (sum(overlaps) / len(overlaps)) if overlaps else 0.0

    return int(round((sym_score * 0.6 + session_score * 0.4) * 100))  # 0-100


def _composite_score(full: dict, weights: dict, diversity: float, deposit: float) -> float:
    """
    Weighted composite score. Each metric is normalised before weighting.
    weights keys: ret_dd, stability, stagnation, win_rate, growth_quality, diversity
    """
    def _norm(val, low, high):
        if high == low: return 0.5
        return max(0.0, min(1.0, (val - low) / (high - low)))

    ret_dd   = full.get("Ret/DD", 0.0)
    stab     = full.get("Stability", 0.0)
    stag     = full.get("Stagnation (%)", 100.0)
    wr       = full.get("% Wins", 0.0)
    gq       = full.get("Growth Quality", 0.0)

    # Normalise each component. Ranges must match the scales the metrics are
    # actually stored in: Stability / Diversity are ints 0-100, Growth Quality
    # is annualised-return% × R² (typically 0-100). Getting these wrong
    # saturates the component at 1.0 and silently removes it from the ranking.
    n_ret_dd = _norm(ret_dd,    0, 10)
    n_stab   = _norm(stab,      0, 100)
    n_stag   = _norm(100-stag,  0, 100)   # inverted: lower stagnation = higher score
    n_wr     = _norm(wr,        40, 90)
    n_gq     = _norm(gq,        0, 100)
    n_div    = _norm(diversity, 0, 100)

    score = (
        weights.get("ret_dd",       0.35) * n_ret_dd   +
        weights.get("stability",    0.25) * n_stab     +
        weights.get("stagnation",   0.20) * n_stag     +
        weights.get("win_rate",     0.10) * n_wr       +
        weights.get("growth_quality",0.05)* n_gq       +
        weights.get("diversity",    0.05) * n_div
    )
    return int(round(float(score) * 1000))


def _evaluate_combo(members: list, dfs: dict, deposit: float,
                    weights: dict, corr_matrix: pd.DataFrame,
                    cond_corr_matrix: pd.DataFrame) -> dict:
    frames = [dfs[m].copy() for m in members if m in dfs]
    if not frames: return {}
    combined = pd.concat(frames, ignore_index=True)
    if "close_time" in combined.columns:
        combined = combined.sort_values("close_time").reset_index(drop=True)
    combined["_strategy"] = " + ".join(members)

    full      = _full_stats(combined, deposit, 0, " + ".join(members))
    diversity = _diversity_bonus(members, dfs)
    score     = _composite_score(full, weights, diversity, deposit)
    avg_corr  = _avg_correlation(members, corr_matrix)
    avg_cond  = _avg_correlation(members, cond_corr_matrix)

    return {
        "members":       members,
        "score":         score,
        "net_profit":    full.get("Net Profit ($)", 0.0),
        "max_dd":        full.get("Max DD ($)", 0.0),
        "ret_dd":        full.get("Ret/DD", 0.0),
        "stag_pct":      full.get("Stagnation (%)", 0.0),
        "stability":     full.get("Stability", 0.0),
        "growth_quality":full.get("Growth Quality", 0.0),
        "diversity":     diversity,
        "avg_corr":      avg_corr,
        "avg_cond_corr": avg_cond,
        "full_stats":    full,
    }


def _search_exhaustive(labels, dfs, deposit, weights, min_s, max_s,
                       use_corr, corr_limit, corr_matrix, cond_corr_matrix,
                       max_results, prog_cb, cancelled=None):
    results = []
    total = _combo_estimate(len(labels), min_s, max_s)
    done = 0
    for size in range(min_s, max_s + 1):
        for combo in itertools.combinations(labels, size):
            combo = list(combo)
            done += 1
            if done % 100 == 0:
                prog_cb(done, total, f"Exhaustive: {done:,} / {total:,}")
            if use_corr and corr_matrix is not None:
                if _portfolio_exceeds_corr(combo, corr_matrix, corr_limit):
                    continue
            if cancelled and cancelled(): break
            r = _evaluate_combo(combo, dfs, deposit, weights, corr_matrix, cond_corr_matrix)
            if r: results.append(r)
        if cancelled and cancelled(): break
    prog_cb(total, total, "Cancelled." if (cancelled and cancelled()) else "Done.")
    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:max_results]


def _search_greedy(labels, dfs, deposit, weights, min_s, max_s,
                   use_corr, corr_limit, corr_matrix, cond_corr_matrix,
                   max_results, prog_cb, cancelled=None):
    """
    Greedy incremental build: start with best single strategy,
    repeatedly add the strategy that most improves the composite score.
    Runs once per starting strategy to explore diverse starting points.
    """
    results = []
    n = len(labels)
    total_starts = n
    for start_idx, seed in enumerate(labels):
        prog_cb(start_idx, total_starts, f"Greedy: seed {start_idx+1}/{total_starts}")
        current = [seed]
        if min_s <= 1:
            result = _evaluate_combo(current[:], dfs, deposit, weights, corr_matrix, cond_corr_matrix)
            if result: results.append(result)
        # Grow until max_s
        while len(current) < max_s:
            best_score = -999
            best_add   = None
            for candidate in labels:
                if candidate in current: continue
                trial = current + [candidate]
                if use_corr and corr_matrix is not None:
                    if _portfolio_exceeds_corr(trial, corr_matrix, corr_limit):
                        continue
                r = _evaluate_combo(trial, dfs, deposit, weights, corr_matrix, cond_corr_matrix)
                if r and r["score"] > best_score:
                    best_score = r["score"]
                    best_add   = candidate
            if best_add is None: break
            current.append(best_add)
            # Record each size if >= min_s
            if len(current) >= min_s:
                r = _evaluate_combo(current[:], dfs, deposit, weights, corr_matrix, cond_corr_matrix)
                if r: results.append(r)

        if cancelled and cancelled(): break
    prog_cb(total_starts, total_starts, "Cancelled." if (cancelled and cancelled()) else "Done.")
    # Deduplicate by member set
    seen = set(); unique = []
    for r in sorted(results, key=lambda x: x["score"], reverse=True):
        key = frozenset(r["members"])
        if key not in seen:
            seen.add(key); unique.append(r)
    return unique[:max_results]


def _search_montecarlo(labels, dfs, deposit, weights, min_s, max_s,
                       use_corr, corr_limit, corr_matrix, cond_corr_matrix,
                       max_results, n_samples, prog_cb, cancelled=None, rng=None):
    rng = rng or random
    results = []; seen = set()
    for i in range(n_samples):
        if i % 100 == 0:
            prog_cb(i, n_samples, f"Monte Carlo: {i:,} / {n_samples:,} samples")
        size  = rng.randint(min_s, min(max_s, len(labels)))
        combo = sorted(rng.sample(labels, size))
        key   = frozenset(combo)
        if key in seen: continue
        seen.add(key)
        if use_corr and corr_matrix is not None:
            if _portfolio_exceeds_corr(combo, corr_matrix, corr_limit):
                continue
        r = _evaluate_combo(combo, dfs, deposit, weights, corr_matrix, cond_corr_matrix)
        if r: results.append(r)
        if cancelled and cancelled(): break
    prog_cb(n_samples, n_samples, "Cancelled." if (cancelled and cancelled()) else "Done.")
    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:max_results]


def _combo_estimate(n: int, min_s: int, max_s: int) -> int:
    from math import comb
    return sum(comb(n, r) for r in range(min_s, max_s + 1))


def _is_generic_comment(strat) -> bool:
    return str(strat).strip().lower() in GENERIC_COMMENTS


def _build_strategy_dfs(file_dfs: dict) -> dict:
    """
    Given {filename: df}, return {strategy_label: df} where each entry is
    all trades for one unique strategy comment within one file.
    Single-strategy files keep the bare comment name as label unless the
    same comment appears in other files too — then the label is prefixed
    with the file name ("file — strategy") so files never overwrite
    each other. Generic comments (EA default names) always fall back to
    the file name.
    """
    # Pre-scan: how many files resolve to each bare single-strategy name
    bare_counts = {}
    for ea_label, df in file_dfs.items():
        if "strategy" not in df.columns:
            continue
        strategies = df["strategy"].dropna().unique().tolist()
        if len(strategies) == 1 and not _is_generic_comment(strategies[0]):
            bare_counts[strategies[0]] = bare_counts.get(strategies[0], 0) + 1

    result = {}
    for ea_label, df in file_dfs.items():
        if "strategy" not in df.columns:
            result[ea_label] = df
            continue
        strategies = df["strategy"].dropna().unique().tolist()
        if len(strategies) == 1:
            strat = strategies[0]
            if _is_generic_comment(strat):
                lbl = ea_label
            elif bare_counts.get(strat, 0) > 1:
                lbl = f"{ea_label} — {strat}"
            else:
                lbl = strat
            if lbl in result:
                lbl = f"{ea_label} — {strat}"
            s_df = df.copy()
            s_df["_strategy"] = lbl
            result[lbl] = s_df
        else:
            for strat in strategies:
                s_df = df[df["strategy"] == strat].copy()
                if not s_df.empty:
                    lbl = f"{ea_label} — {strat}"
                    s_df["_strategy"] = lbl
                    result[lbl] = s_df
    return result

