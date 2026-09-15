# Portfolio scripting

Portfolio Builder and Portfolio Master share their calculations with a headless
Python API and CLI. No browser, Streamlit session, or MT5 connection is needed.
These commands analyse report files; they do not place trades or modify the UI's
current session. JSON configurations serve as saved, reproducible portfolios.

## Quick start

Save this as `portfolio.json`, replacing report paths with your own:

```json
{
  "version": 1,
  "reports": [
    {"path": "reports/strategy_a.htm", "label": "A"},
    {"path": "reports/strategy_b.htm", "label": "B"}
  ],
  "deposit": 10000,
  "multipliers": {"A": 1.5},
  "portfolios": {"Pair": ["A", "B"]},
  "search": {
    "mode": "hybrid",
    "min_size": 1,
    "max_size": 2,
    "max_results": 20,
    "samples": 1000,
    "seed": 42,
    "max_correlation": 0.8
  }
}
```

```powershell
python portfolio_cli.py inspect --config portfolio.json
python portfolio_cli.py analyze --config portfolio.json --output analysis.json
python portfolio_cli.py search --config portfolio.json --output ranked.json --progress
```

`inspect` lists strategy labels and trade counts. `analyze` returns aggregate and
per-strategy statistics, equity points, monthly tables, named sub-portfolios,
and correlation matrices. `search` returns ranked member lists, scores, and
statistics using Master scoring. Use the returned `members` list as the
configuration's top-level `members` to analyse a selected result.

## Configuration

- Report paths resolve relative to the configuration file. Each report can be
  a path string or a `{path, label}` object. Labels default to filename stems;
  duplicate labels are rejected. Supported inputs: MT5 HTM/HTML, Quant Analyzer
  CSV/HTML, and normalized CSV with `close_time` and `net_profit` columns.
- Use unambiguous ISO dates in normalized CSVs. Optional columns include
  `open_time`, `symbol`, `volume`, `commission`, `swap`, and `strategy`.
- `split_strategies: true` uses Master's strategy-comment grouping; default
  false keeps one strategy per report. Run `inspect` to discover resulting labels.
- `members` optionally selects a nonempty subset of strategy labels.
- `multipliers` applies positive P&L multipliers, matching Builder's What-If
  calculation. Trade volumes and commissions remain as reported.
- `portfolios` maps saved names to member lists, evaluated by `analyze`.
- Deposit defaults to 10000 and must be positive.
- Search modes: `exhaustive`, `greedy` (default), `monte-carlo`, `hybrid`.
  Size defaults are 1 through all selected strategies. Exhaustive runs evaluate
  every combination and can be expensive for large pools. Ctrl+C cancels a run.
- `max_correlation` optionally filters absolute pairwise correlations, 0–1.
  Omit it to disable filtering. Correlation and drawdown-day fallback rules
  match the UI; zero correlation can also indicate insufficient overlap.
- `weights` inside `search` accepts `ret_dd`, `stability`, `stagnation`,
  `win_rate`, `growth_quality`, and `diversity`. Defaults are .35/.25/.20/.10/.05/.05.
  Overrides merge with defaults and are normalized to sum to one.
- Monte Carlo and hybrid runs use a local random seed (default 0), making
  identical inputs reproducible without changing Python's global random state.

## AI / Python integration

```python
import json
from pathlib import Path
from portfolio_api import run

config_path = Path("portfolio.json").resolve()
config = json.loads(config_path.read_text(encoding="utf-8"))
result = run(config, action="search", base_dir=config_path.parent)
best_members = result["results"][0]["members"] if result["results"] else []
```

The CLI emits strict JSON to stdout or `--output`; optional progress and runtime
errors go to stderr. Exit codes: 0 success, 2 invalid input/runtime error,
130 cancellation. Runtime errors are JSON objects with `error` and `type`;
argument syntax errors use argparse's standard help text. Undefined numeric
metrics are JSON null. Output contains `version: 1`. Output-file parent folders
must exist. An empty search result is a successful run with no passing portfolio.

Run checks with `python -m unittest test_portfolio_api`.
