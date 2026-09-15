"""Report and chart checks that do not require a running Streamlit session."""
import ast
from pathlib import Path
import unittest

import pandas as pd
import plotly.graph_objects as go

from mt5_parser import calc_stats, _enrich


# Load the pure helpers without importing Streamlit in the bundled test runtime.
source = ast.parse(Path(__file__).with_name('view_trade_analysis.py').read_text(encoding='utf-8'))
scope = {'pd': pd, 'go': go}
helpers = ast.Module(body=[node for node in source.body
                          if isinstance(node, ast.FunctionDef)
                          and node.name in {'_generate_html_report', '_equity_drawdown_figure'}],
                     type_ignores=[])
exec(compile(helpers, 'view_trade_analysis.py', 'exec'), scope)


class TradeAnalysisReportTests(unittest.TestCase):
    def trades(self):
        return _enrich(pd.DataFrame({
            'open_time': pd.to_datetime(['2026-09-01 10:00', '2026-09-02 10:00']),
            'close_time': pd.to_datetime(['2026-09-01 11:00', '2026-09-02 11:00']),
            'symbol': ['XAUUSD', 'XAUUSD'], 'type': ['buy', 'sell'],
            'volume': [0.1, 0.1], 'open_price': [2500.0, 2501.0],
            'close_price': [2499.0, 2498.0], 'profit': [-10.0, 30.0],
            'commission': [0.0, 0.0], 'swap': [0.0, 0.0],
            'comment': ['EA <breakout> & "test"', None],
        }))

    def test_comment_export_is_escaped_and_missing_comments_are_blank(self):
        trades = self.trades()
        report = scope['_generate_html_report'](trades, calc_stats(trades), 'MT5', 'Original')
        self.assertIn('<th>comment</th>', report)
        self.assertIn('EA &lt;breakout&gt; &amp; &quot;test&quot;', report)
        self.assertNotIn('EA <breakout>', report)
        report = scope['_generate_html_report'](
            trades.drop(columns='comment'), calc_stats(trades), 'MT5', 'Original')
        self.assertIn('<th>comment</th>', report)

    def test_first_loss_is_drawdown_and_recovery_resets_it(self):
        fig = scope['_equity_drawdown_figure'](self.trades(), 'Strategy')
        self.assertEqual(list(fig.data[0].y), [0, -10, 20])
        self.assertEqual(list(fig.data[1].y), [0, -10, 0])

    def test_filtered_report_contains_each_strategy_and_combined_account(self):
        trades = self.trades()
        trades['strategy'] = ['Strategy A', 'Strategy B']
        generate = scope['_generate_html_report']
        report = generate(trades, calc_stats(trades), 'MT5', 'Original', strategy_breakdown=True)
        self.assertIn('<h3>Strategy: Strategy A</h3>', report)
        self.assertIn('<h3>Strategy: Strategy B</h3>', report)
        self.assertIn('id="combined_account_equity"', report)
        self.assertEqual(report.count('id="strategy_equity_'), 2)
        self.assertNotIn('<script src="https://cdn.plot.ly/', report)
        self.assertIn('EA &lt;breakout&gt; &amp; &quot;test&quot;', report)
        filtered = trades[trades['strategy'] == 'Strategy B']
        report = generate(filtered, calc_stats(filtered), 'MT5', 'Edited', strategy_breakdown=True)
        self.assertNotIn('<h3>Strategy: Strategy A</h3>', report)
        self.assertIn('<h3>Strategy: Strategy B</h3>', report)
        self.assertEqual(report.count('id="strategy_equity_'), 1)
        self.assertIn('id="combined_account_equity"', report)

    def test_combined_account_offsets_strategies_and_sorts_trades(self):
        trades = pd.DataFrame({
            'close_time': pd.to_datetime(['2026-09-02', '2026-09-01', '2026-09-01']),
            'net_profit': [-5, -10, 20], 'strategy': ['B', 'A', 'B'],
        })
        fig = scope['_equity_drawdown_figure'](trades, 'Account')
        self.assertEqual(list(fig.data[0].y), [0, 10, 5])
        self.assertEqual(list(fig.data[1].y), [0, 0, -5])

    def test_edited_comparison_is_distinct(self):
        trades = self.trades()
        edited = trades.copy()
        edited['net_profit'] = [10, 30]
        fig = scope['_equity_drawdown_figure'](trades, 'Strategy', edited)
        self.assertEqual(list(fig.data[0].y), [0, -10, 20])
        self.assertEqual(list(fig.data[2].y), [0, 10, 40])
        self.assertEqual(list(fig.data[3].y), [0, 0, 0])

    def test_strategy_page_renders_reports_and_all_charts_for_each_view(self):
        from streamlit.testing.v1 import AppTest

        trades = self.trades()
        trades['strategy'] = ['Strategy A', 'Strategy B']
        edited = trades.copy()
        edited['net_profit'] = [5, 40]
        page = AppTest.from_string('from view_trade_analysis import render\nrender()')
        page.session_state['ta_df'] = trades
        page.session_state['ta_df_edited'] = edited
        page.session_state['ta_format'] = 'MT5'
        page.session_state['ta_mode'] = 'By Strategy'
        for view in ('Original', 'Edited', 'Both'):
            page.session_state['ta_view_sel'] = view
            page.run(timeout=30)
            self.assertFalse(page.exception, str(page.exception))
            self.assertFalse(page.error, str(page.error))
            self.assertGreaterEqual(len(page.get('plotly_chart')), 5)
            self.assertTrue(any(button.proto.label == '📄 Download Filtered Strategies HTML Report'
                                for button in page.get('download_button')))


if __name__ == '__main__':
    unittest.main()
