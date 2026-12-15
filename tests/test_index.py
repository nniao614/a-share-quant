import unittest

import polars as pl

from src.backtest_vec.index import metrics, replay_index
from src.run import demo


class IndexTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bars = (
            demo()
            .head(5)
            .with_columns(
                open=pl.Series([100, 100, 150, 90, 120]),
                close=pl.Series([100, 110, 105, 100, 110]),
            )
        )

    def test_gaps(self) -> None:
        df = replay_index(self.bars.reverse(), 1, 10)
        self.assertEqual(df["weight"].to_list(), [0, 0, 1, 0, 0])
        self.assertAlmostEqual(df["nav"][2], 105 / 150 * 0.999)
        self.assertAlmostEqual(df["nav"][3], 90 / 150 * 0.999**2)
        self.assertEqual(df["nav"][3], df["nav"][4])
        self.assertEqual(df["benchmark"][-1], 1.1)
        stats = metrics(df)
        self.assertAlmostEqual(stats["max_drawdown"][0], 90 / 150 * 0.999**2 - 1)
        self.assertEqual(stats["total_turnover"][0], 2)

    def test_flat(self) -> None:
        curve = replay_index(self.bars.with_columns(close=100), 1)
        summary = metrics(curve)
        for col in ["sharpe", "calmar"]:
            self.assertIsNone(summary[col][0])
        self.assertEqual(summary["annual_return"][0], 0)

    def test_prefix(self) -> None:
        df = demo()
        self.assertTrue(replay_index(df).head(80).equals(replay_index(df.head(80))))

    def test_invalid(self) -> None:
        for bars in [
            self.bars.with_columns(open=0),
            self.bars.with_columns(close=float("inf")),
            pl.concat([self.bars, self.bars]),
            self.bars.with_row_index("symbol"),
            self.bars.with_columns(hfq_close=100),
        ]:
            with self.assertRaises(ValueError):
                replay_index(bars, 1)
        for w, c in [(0, 0), (4, 0), (1, -1), (1, float("nan"))]:
            with self.assertRaises(ValueError):
                replay_index(self.bars, w, c)

    def test_cash_ledger(self) -> None:
        bars = demo()
        curve = replay_index(bars, 20, 10)
        cash, units = 1.0, 0.0
        for i, (opening, close) in enumerate(bars.select("open", "close").iter_rows()):
            invested = i > 20 and bars["close"][i - 1] > bars["close"][i - 21]
            if invested and not units:
                units, cash = cash * 0.999 / opening, 0.0
            elif not invested and units:
                cash, units = units * opening * 0.999, 0.0
            self.assertAlmostEqual(curve["nav"][i], cash + units * close)
