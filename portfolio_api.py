"""Headless Portfolio Builder and Master API. See PORTFOLIO_CLI.md."""
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd

import mt5_parser
import portfolio_builder_core as builder
import portfolio_master_core as master

DEFAULT_WEIGHTS = dict(ret_dd=.35, stability=.25, stagnation=.20,
                       win_rate=.10, growth_quality=.05, diversity=.05)


def json_value(value):
    """Convert results to strict JSON; undefined numeric metrics become null."""
    if isinstance(value, pd.DataFrame):
        return json_value(value.reset_index().to_dict(orient="records"))
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if isinstance(value, np.generic):
        return json_value(value.item())
    if value is pd.NaT or value is pd.NA:
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, complex):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _number(value, name, minimum=0, strict=False):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result) or result < minimum or (strict and result == minimum):
        raise ValueError(f"{name} must be finite and {'greater than' if strict else 'at least'} {minimum}")
    return result


def _integer(value, name, minimum=1):
    result = _number(value, name, minimum)
    if result != int(result):
        raise ValueError(f"{name} must be an integer")
    return int(result)


def load_strategies(config, base_dir="."):
    """Load reports; paths are relative to the configuration file directory.

    Each report is a strategy unless split_strategies is true (Master rules).
    Normalized CSVs require close_time and net_profit; other formats use the
    application's report parser.
    """
    allowed = {"version", "reports", "deposit", "split_strategies", "members",
               "multipliers", "portfolios", "search"}
    if not isinstance(config, dict) or set(config) - allowed:
        raise ValueError("Invalid configuration or unknown configuration keys")
    if config.get("version", 1) != 1:
        raise ValueError("Unsupported configuration version")
    reports = config.get("reports")
    if not isinstance(reports, list) or not reports:
        raise ValueError("reports must be a nonempty list of paths or {path, label} objects")
    frames = {}
    for report in reports:
        if isinstance(report, str):
            report = {"path": report}
        if not isinstance(report, dict) or set(report) - {"path", "label"}:
            raise ValueError("Each report must be a path or {path, label} object")
        path = Path(base_dir) / report["path"]
        label = report.get("label", path.stem)
        if not isinstance(label, str) or not label.strip() or label in frames:
            raise ValueError(f"Invalid or duplicate report label: {label}")
        raw = path.read_bytes()
        df = None
        if path.suffix.lower() == ".csv":
            import io
            candidate = pd.read_csv(io.BytesIO(raw))
            if {"close_time", "net_profit"} <= set(candidate.columns):
                df = candidate
                for column in ["open_time", "close_time"]:
                    if column in df:
                        df[column] = pd.to_datetime(df[column], format="ISO8601", errors="coerce")
        if df is None:
            df, _ = mt5_parser.detect_and_parse(raw, path.name)
        if df is None or df.empty:
            raise ValueError(f"No trades parsed from {path}")
        profit_column = next((c for c in ["net_profit", "P/L in money", "Profit", "profit", "P/L"] if c in df), None)
        if profit_column is None or not np.isfinite(pd.to_numeric(df[profit_column], errors="coerce")).all():
            raise ValueError(f"Missing or invalid profits in {path}")
        df = builder._ensure_columns(df.copy(), label)
        if not {"close_time", "net_profit"} <= set(df.columns):
            raise ValueError(f"Missing close_time or net_profit in {path}")
        if df.close_time.isna().any() or not np.isfinite(df.net_profit).all():
            raise ValueError(f"Invalid trade dates or profits in {path}")
        frames[label] = df
    if config.get("split_strategies", False):
        original_count = sum(map(len, frames.values()))
        frames = master._build_strategy_dfs(frames)
        if sum(map(len, frames.values())) != original_count:
            raise ValueError("Strategy splitting lost trades; check missing or duplicate strategy names")
    members = config.get("members", list(frames))
    _members(members, frames)
    multipliers = config.get("multipliers", {})
    if not isinstance(multipliers, dict) or set(multipliers) - set(frames):
        raise ValueError("multipliers contains unknown strategy labels")
    for label, multiplier in multipliers.items():
        frames[label] = builder._scale_df(frames[label], _number(multiplier, "multiplier", strict=True))
    return {label: frames[label] for label in members}


def _members(members, frames):
    if (not isinstance(members, list) or not members or
            any(not isinstance(m, str) for m in members) or
            len(set(members)) != len(members) or set(members) - set(frames)):
        raise ValueError("members must be a nonempty list of unique, known strategy labels")


def run(config, action="analyze", base_dir=".", progress=None):
    """Run inspect, analyze, or search; return a JSON-compatible result dict."""
    if action not in {"inspect", "analyze", "search"}:
        raise ValueError(f"Unknown action: {action}")
    deposit = _number(config.get("deposit", 10000), "deposit", strict=True)
    dfs = load_strategies(config, base_dir)
    result = {"version": 1, "action": action, "deposit": deposit,
              "strategies": [{"label": k, "trades": len(v)} for k, v in dfs.items()]}
    if action == "inspect":
        return result
    corr = master._correlation_matrix(dfs)
    conditional = master._conditional_correlation(dfs, deposit)
    result["correlation"] = corr.to_dict()
    result["conditional_correlation"] = conditional.to_dict()
    if action == "analyze":
        combined = builder._combine(dfs, deposit)
        result["stats"] = builder._calc_stats(combined, deposit)
        result["equity"] = combined[["close_time", "net_profit", "equity"]].to_dict("records")
        result["strategy_stats"] = {k: builder._calc_stats(v, deposit) for k, v in dfs.items()}
        result["portfolios"] = {}
        for name, members in config.get("portfolios", {}).items():
            _members(members, dfs)
            result["portfolios"][name] = builder._calc_stats(
                builder._combine({k: dfs[k] for k in members}, deposit), deposit)
    else:
        options = config.get("search", {})
        if not isinstance(options, dict) or set(options) - {"mode", "min_size", "max_size", "max_results", "samples", "seed", "max_correlation", "weights"}:
            raise ValueError("Unknown search options")
        low = _integer(options.get("min_size", 1), "min_size")
        high = _integer(options.get("max_size", len(dfs)), "max_size")
        if not low <= high <= len(dfs):
            raise ValueError("Require 1 <= min_size <= max_size <= strategy count")
        top = _integer(options.get("max_results", 20), "max_results")
        samples = _integer(options.get("samples", 1000), "samples")
        seed = _integer(options.get("seed", 0), "seed", 0)
        weights = dict(DEFAULT_WEIGHTS)
        custom = options.get("weights", {})
        if not isinstance(custom, dict) or set(custom) - set(weights):
            raise ValueError("Unknown scoring weights")
        weights.update(custom)
        weights = {k: _number(v, k) for k, v in weights.items()}
        total = sum(weights.values())
        if not math.isfinite(total) or total == 0:
            raise ValueError("Scoring weights must have a finite, positive sum")
        weights = {k: v / total for k, v in weights.items()}
        limit = options.get("max_correlation")
        if limit is not None:
            limit = _number(limit, "max_correlation")
            if limit > 1:
                raise ValueError("max_correlation must be between 0 and 1")
        mode = options.get("mode", "greedy")
        args = (list(dfs), dfs, deposit, weights, low, high, limit is not None,
                limit, corr, conditional, top)
        callback = progress or (lambda *_: None)
        if mode == "exhaustive":
            rows = master._search_exhaustive(*args, callback)
        elif mode == "greedy":
            rows = master._search_greedy(*args, callback)
        elif mode in {"monte-carlo", "hybrid"}:
            rows = master._search_montecarlo(*args, samples, callback, rng=random.Random(seed))
            if mode == "hybrid":
                rows += master._search_greedy(*args, callback)
                rows = list({tuple(sorted(r["members"])): r for r in rows}.values())
                rows.sort(key=lambda r: r["score"], reverse=True)
        else:
            raise ValueError("mode must be exhaustive, greedy, monte-carlo, or hybrid")
        result.update(mode=mode, seed=seed, weights=weights,
                      possible_combinations=master._combo_estimate(len(dfs), low, high),
                      results=rows[:top])
    return json_value(result)
