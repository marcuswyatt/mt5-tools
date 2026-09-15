import unittest

from mt5_parser import parse_account_balance


class AccountBalanceTests(unittest.TestCase):
    def test_exporter_snapshot_includes_cash_movements(self):
        # 10,000 opening + 2,000 deposit - 500 withdrawal + 125 trading P&L.
        report = b'<p>Balance: 11625.00 &nbsp; Equity: 11630.00</p>'
        self.assertEqual(parse_account_balance(report), 11625.0)

    def test_native_report_format_and_encoding(self):
        report = '<tr><td>Balance:</td><td><b>12\u00a0345.67</b></td></tr>'
        self.assertEqual(parse_account_balance(report.encode('utf-16')), 12345.67)

    def test_zero_and_negative_are_valid(self):
        self.assertEqual(parse_account_balance(b'<p>Balance: 0.00</p>'), 0.0)
        self.assertEqual(parse_account_balance(b'<p>Balance: -42.50</p>'), -42.5)

    def test_no_snapshot_does_not_infer_from_deals_or_opening_balance(self):
        report = b'<th>Balance</th><td>10000.00</td><p>Initial Deposit: 10000</p>'
        self.assertIsNone(parse_account_balance(report))
        self.assertIsNone(parse_account_balance(b'<p>Balance: unavailable</p>'))


if __name__ == '__main__':
    unittest.main()
