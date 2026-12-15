import unittest
from dataclasses import replace

import polars as pl
import yaml

from src.backtest_event.engine import Costs, replay
from src.data_pipeline.bars import validate
from src.factors.momentum import momentum_targets
from src.run_stocks import CONFIG, demo


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.costs = Costs(**yaml.safe_load(CONFIG.read_text()))
        self.bars = demo().head(3).with_columns(pl.Series("target", [100, 0, 100]))

    def test_timing_and_fees(self):
        eq, orders = replay(self.bars.reverse(), self.costs)
        self.assertEqual(orders["date"].to_list(), self.bars["date"].to_list()[1:])
        self.assertEqual(orders["delta"].to_list(), [100, -100])
        self.assertEqual(orders["price"].to_list(), [10.01, 10.1898])
        self.assertEqual(orders["tax"].to_list(), [0.0, 0.51])
        self.assertEqual(eq["cash"].to_list(), [100000.0, 98994.0, 100007.47])
        self.assertEqual(eq["equity"][1], 100014.0)

    def test_limits(self):
        for i, col in [(1, "upper"), (2, "lower")]:
            bars = self.bars.clone()
            bars[i, "open"] = bars[i, col]
            eq, orders = replay(bars, self.costs)
            self.assertEqual(orders["status"][-1], "limit")
            self.assertEqual(eq["cash"][i], eq["cash"][i - 1])

    def test_suspended(self):
        self.bars[1, "suspended"] = True
        self.assertEqual(
            replay(self.bars, self.costs)[1]["status"].to_list(), ["unavailable"]
        )

    def test_cash(self):
        self.assertEqual(
            replay(self.bars, replace(self.costs, initial_cash=1000))[1][
                "status"
            ].to_list(),
            ["cash"],
        )

    def test_reject_invalid(self):
        for df in [
            demo().slice(1),
            pl.concat([demo(), demo().head(1)]),
            demo().with_columns(open=float("nan")),
        ]:
            with self.assertRaises(ValueError):
                validate(df)
        with self.assertRaises(ValueError):
            replay(self.bars.with_columns(target=99), self.costs)

    def test_settlement(self):
        for field, value in [("hfq_close", 25.0), ("delisted", True)]:
            df = self.bars.clone()
            df[2, field] = value
            with self.assertRaisesRegex(ValueError, "settlement"):
                replay(df, self.costs)

    def test_prefix(self):
        df = validate(demo())
        signals = momentum_targets(df)
        self.assertTrue(signals.head(20).equals(momentum_targets(df.head(20))))
        self.assertEqual(signals["target"].head(10).sum(), 0)
        self.assertEqual(signals["target"][10], 100)
        self.assertEqual(signals["target"][11], 0)

    def test_st(self):
        df = validate(demo()).with_columns(is_st=True)
        self.assertEqual(momentum_targets(df)["target"].sum(), 0)

    def test_mixed_precision_limit(self):
        bars = self.bars.with_columns(pl.col("upper").cast(pl.Float32))
        bars[1, "open"] = 11.22
        bars[1, "upper"] = 11.22
        self.assertEqual(replay(bars, self.costs)[1]["status"].to_list(), ["limit"])
        bars[1, "open"] = 11.215
        with self.assertRaisesRegex(ValueError, "cents"):
            replay(bars, self.costs)

    def test_sell_funds_rotation(self):
        a = self.bars.with_columns(symbol=pl.lit("Z"))
        b = self.bars.with_columns(symbol=pl.lit("A"), target=pl.Series([0, 100, 0]))
        _, orders = replay(
            pl.concat([a, b]).reverse(), replace(self.costs, initial_cash=1050)
        )
        self.assertEqual(orders["symbol"].to_list(), ["Z", "Z", "A"])
        self.assertEqual(orders["status"].to_list(), ["filled"] * 3)

    def test_missing_target(self):
        with self.assertRaisesRegex(ValueError, "target"):
            replay(demo(), self.costs)

    def test_no_orders(self):
        eq, orders = replay(self.bars.with_columns(target=0), self.costs)
        self.assertTrue(orders.is_empty())
        self.assertEqual(eq["cash"].to_list(), [100000.0] * 3)
