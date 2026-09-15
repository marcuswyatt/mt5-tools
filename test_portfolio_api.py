import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import portfolio_api as api
from portfolio_cli import main


class PortfolioApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for name, profits in [("a", [100, -40, 60]), ("b", [-20, 50, 10])]:
            (self.root / f"{name}.csv").write_text(
                "close_time,net_profit,symbol\n" + "".join(
                    f"2024-0{i+1}-15,{profit},EURUSD\n" for i, profit in enumerate(profits)), encoding="utf-8")
        self.config = {"reports": ["a.csv", "b.csv"], "deposit": 10000}

    def test_analysis_scaling_subportfolio_and_equity(self):
        self.config.update(multipliers={"a": 2}, portfolios={"only_a": ["a"]})
        result = api.run(self.config, base_dir=self.root)
        self.assertEqual(result["stats"]["net_profit"], 280)
        self.assertEqual(result["equity"][-1]["equity"], 10280)
        self.assertEqual(result["portfolios"]["only_a"]["net_profit"], 240)
        json.dumps(result, allow_nan=False)

    def test_search_modes_and_singletons(self):
        for mode in ["exhaustive", "greedy", "monte-carlo", "hybrid"]:
            self.config["search"] = {"mode": mode, "min_size": 1, "max_size": 2, "seed": 7}
            result = api.run(self.config, "search", self.root)
            self.assertEqual(len(result["results"]), 3)
            self.assertEqual(result, api.run(self.config, "search", self.root))
        self.config["search"] = {"mode": "greedy", "max_size": 1}
        self.assertEqual(len(api.run(self.config, "search", self.root)["results"]), 2)

    def test_validation(self):
        for update in [{"members": ["missing"]}, {"deposit": 0},
                       {"reports": ["a.csv", "a.csv"]},
                       {"search": {"min_size": 3}},
                       {"search": {"max_correlation": 2}},
                       {"multipliers": {"a": -1}}]:
            with self.subTest(update=update), self.assertRaises(ValueError):
                api.run(self.config | update, "search", self.root)

    def test_bad_data_rejected(self):
        for row in ["2024-01-01,garbage", "bad-date,100"]:
            (self.root / "a.csv").write_text("close_time,net_profit\n" + row)
            with self.assertRaises(ValueError):
                api.run(self.config, base_dir=self.root)

    def test_iso_dates_are_not_day_month_swapped(self):
        (self.root / "a.csv").write_text("close_time,net_profit\n2024-01-02,100")
        result = api.run(self.config, base_dir=self.root)
        self.assertTrue(result["equity"][0]["close_time"].startswith("2024-01-02"))

    def test_cli_json_and_errors(self):
        config_path = self.root / "config.json"
        config_path.write_text(json.dumps(self.config))
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(main(["inspect", "--config", str(config_path)]), 0)
        self.assertEqual(len(json.loads(output.getvalue())["strategies"]), 2)
        with contextlib.redirect_stderr(io.StringIO()) as error:
            self.assertEqual(main(["inspect", "--config", str(self.root / "missing.json")]), 2)
        self.assertIn("error", json.loads(error.getvalue()))

    def test_api_does_not_import_streamlit(self):
        subprocess.run([sys.executable, "-c", "import portfolio_api, sys; assert 'streamlit' not in sys.modules"], check=True)


if __name__ == "__main__":
    unittest.main()
