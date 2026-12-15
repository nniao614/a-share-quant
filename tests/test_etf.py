import unittest
from dataclasses import replace
from datetime import date, timedelta
from math import sin

import polars as pl
import yaml

from src.backtest_event.engine import Costs, replay
from src.backtest_event.metrics import compute_metrics
from src.backtest_vec.wfo import run_wfo
from src.data_pipeline.bars import validate
from src.factors.etf_rotation import etf_rotation_weights
from src.run_etf import DEFAULT_CONFIG, demo


def _synthetic_etf_panel(n_days: int = 120) -> pl.DataFrame:
    start = date(2023, 1, 2)
    days = [start + timedelta(days=i) for i in range(int(n_days * 1.5)) if i % 7 < 5][
        :n_days
    ]
    rows = []
    specs = [
        ("510300", "risk", 0, 0.0015, 0.015),
        ("510500", "risk", 0, -0.0010, 0.015),
        ("518880", "defensive", 0, 0.0008, 0.004),
    ]
    for symbol, role, offset, drift, amp in specs:
        prev = 3.000
        for i in range(offset, len(days)):
            open_px = round(prev, 3)
            close_px = round(max(0.500, prev * (1.0 + drift + amp * sin(i / 5.0))), 3)
            upper = None if i == offset else round(prev * 1.10, 3)
            lower = None if i == offset else round(prev * 0.90, 3)
            if upper is not None and lower is not None:
                open_px = min(max(open_px, lower), upper)
                close_px = min(max(close_px, lower), upper)
            rows.append(
                (
                    days[i],
                    symbol,
                    False,
                    False,
                    False,
                    open_px,
                    close_px,
                    close_px,
                    upper,
                    lower,
                    1.0,
                    role,
                    "broad",
                )
            )
            prev = close_px
    return pl.DataFrame(
        rows,
        schema={
            "date": pl.Date,
            "symbol": pl.String,
            "suspended": pl.Boolean,
            "is_st": pl.Boolean,
            "delisted": pl.Boolean,
            "open": pl.Float64,
            "close": pl.Float64,
            "hfq_close": pl.Float64,
            "upper": pl.Float64,
            "lower": pl.Float64,
            "adj_factor": pl.Float64,
            "role": pl.String,
            "category": pl.String,
        },
        orient="row",
    )


class EtfTests(unittest.TestCase):
    def setUp(self) -> None:
        self.costs = Costs(**yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf8")))

    def test_three_decimal_ticks_and_sparse_nullable_limits(self):
        panel = validate(demo(), price_decimals=3, require_dense=False)
        self.assertGreater(panel["upper"].null_count(), 0)
        self.assertEqual(
            panel.filter(pl.col("symbol") == "510500").height,
            panel.filter(pl.col("symbol") == "510300").height - 25,
        )
        bad = demo().with_columns(
            pl.when(pl.col("symbol") == "510300")
            .then(3.8545)
            .otherwise(pl.col("open"))
            .alias("open")
        )
        with self.assertRaisesRegex(ValueError, "3 decimals"):
            validate(bad, price_decimals=3, require_dense=False)

    def test_zero_tax_weight_sizing_and_minimum_fee(self):
        days = [date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4)]
        df = pl.DataFrame(
            {
                "date": days * 2,
                "symbol": ["510300"] * 3 + ["518880"] * 3,
                "suspended": [False] * 6,
                "is_st": [False] * 6,
                "delisted": [False] * 6,
                "open": [3.500, 3.500, 3.600, 5.000, 5.000, 5.000],
                "close": [3.500, 3.550, 3.600, 5.000, 5.000, 5.000],
                "hfq_close": [3.500, 3.550, 3.600, 5.000, 5.000, 5.000],
                "upper": [None, 3.850, 3.905, None, 5.500, 5.500],
                "lower": [None, 3.150, 3.195, None, 4.500, 4.500],
                "adj_factor": [1.0] * 6,
                "target_weight": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            }
        )
        eq, orders = replay(df, replace(self.costs, initial_cash=10000, minimum_fee=0))
        self.assertEqual(orders["tax"].to_list(), [0.0, 0.0, 0.0])
        self.assertEqual(orders["status"].to_list(), ["filled", "filled", "filled"])
        # Day 1 buys 510300 at 3.500 * 1.001 = 3.5035; 10000 / (3.5035 * 1.0001) -> 2800 shares
        self.assertEqual(orders["delta"][0], 2800)
        # Day 2 sells 510300 first then buys 518880
        self.assertEqual(orders["symbol"].to_list(), ["510300", "510300", "518880"])
        self.assertGreater(eq["equity"][-1], 10000.0)

    def test_dividend_and_consolidation_adjustment(self):
        days = [date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4)]
        # Day 1 cash dividend (adj_factor 1.0 -> 1.02), Day 2 consolidation (1.02 -> 0.51)
        df = pl.DataFrame(
            {
                "date": days,
                "symbol": ["512100"] * 3,
                "suspended": [False] * 3,
                "is_st": [False] * 3,
                "delisted": [False] * 3,
                "open": [1.000, 0.980, 2.000],
                "close": [1.000, 0.990, 2.020],
                "hfq_close": [1.000, 0.990 * 1.02, 2.020 * 0.51],
                "upper": [None, 1.078, 2.178],
                "lower": [None, 0.882, 1.782],
                "adj_factor": [1.0, 1.02, 0.51],
                "cash_dividend": [0.0, 1 - 1 / 1.02, 0.0],
                "split_ratio": [1.0, 1.0, 0.5],
                "target_weight": [1.0, 1.0, 1.0],
            }
        )
        eq, orders = replay(df, replace(self.costs, initial_cash=10000, minimum_fee=0))
        self.assertEqual(orders["status"].to_list(), ["filled", "filled"])
        # Day 1 buys 10100 shares; Day 2 consolidation halves to 5050 and trims odd 50 shares
        self.assertEqual(orders["delta"].to_list(), [10100, -50])
        self.assertGreater(eq["equity"][-1], 10000.0)

    def test_rotation_prefix_invariance_and_defensive_fallback(self):
        panel = validate(demo(), price_decimals=3, require_dense=False)
        full = etf_rotation_weights(panel, momentum_window=10, ma_window=10, top_k=1)
        first_30_dates = panel["date"].unique().sort().head(30).to_list()
        prefix_in = panel.filter(pl.col("date").is_in(first_30_dates))
        prefix_out = etf_rotation_weights(
            prefix_in, momentum_window=10, ma_window=10, top_k=1
        )
        self.assertTrue(
            full.filter(pl.col("date").is_in(first_30_dates)).equals(prefix_out)
        )

        # Force negative drift for all risk ETFs, positive for defensive -> should pick 518880
        days = [date(2024, 1, 2) + timedelta(days=i) for i in range(40)]
        rows = []
        for idx, d in enumerate(days):
            for sym, role, px in [
                ("510300", "risk", round(4.000 - 0.02 * idx, 3)),
                ("518880", "defensive", round(4.000 + 0.02 * idx, 3)),
            ]:
                rows.append(
                    (
                        d,
                        sym,
                        False,
                        False,
                        False,
                        px,
                        px,
                        px,
                        None if idx == 0 else round(px * 1.15, 3),
                        None if idx == 0 else round(px * 0.85, 3),
                        1.0,
                        role,
                        "broad",
                    )
                )
        neg_panel = pl.DataFrame(
            rows,
            schema=panel.drop("cash_dividend").schema,
            orient="row",
        )
        sig = etf_rotation_weights(
            neg_panel, momentum_window=5, ma_window=5, top_k=1, rebalance_days=5
        )
        tail = sig.filter(pl.col("date") == days[-1])
        w_map = dict(zip(tail["symbol"].to_list(), tail["target_weight"].to_list()))
        self.assertEqual(w_map["510300"], 0.0)
        self.assertEqual(w_map["518880"], 1.0)

    def test_metrics_and_wfo_on_synthetic_panel(self):
        panel = validate(
            _synthetic_etf_panel(120), price_decimals=3, require_dense=False
        )
        eq, orders, folds = run_wfo(
            panel,
            self.costs,
            train_days=40,
            test_days=25,
            momentum_windows=(5, 10),
            ma_windows=(10,),
            top_ks=(1,),
            rebalance_days=5,
        )
        self.assertGreaterEqual(len(folds), 3)
        self.assertEqual(eq.height, 80)
        m = compute_metrics(eq, orders, benchmark_bars=panel, benchmark_symbol="510300")
        self.assertIsNotNone(m["benchmark_total_return"])
        self.assertIsNotNone(m["excess_return"])

    def test_wfo_continuous_ledger_and_first_open(self):
        bars = _synthetic_etf_panel(72).filter(pl.col("symbol") == "510300")
        params = {
            "train_days": 36,
            "momentum_windows": (5,),
            "ma_windows": (0,),
            "top_ks": (1,),
            "rebalance_days": 4,
        }
        eq, orders, folds = run_wfo(bars, self.costs, test_days=7, **params)
        long_eq, long_orders, _ = run_wfo(bars, self.costs, test_days=36, **params)
        self.assertTrue(eq.equals(long_eq))
        self.assertTrue(orders.equals(long_orders))
        self.assertEqual(eq.height, 36)
        self.assertEqual(orders["date"][0], bars["date"][36])
        self.assertTrue(
            set(orders["date"]).issubset(set(bars["date"].to_list()[36::4]))
        )
        factor = 1.0
        for fold in folds:
            factor *= 1 + fold["oos_total_return"]
        m = compute_metrics(eq, orders)
        self.assertAlmostEqual(
            factor, eq["equity"][-1] / float(self.costs.initial_cash)
        )
        self.assertAlmostEqual(m["total_return"], factor - 1)

    def test_cash_dividend_and_missing_held_quote(self):
        bars = _synthetic_etf_panel(4)
        risk = pl.col("symbol") == "510300"
        event = risk & (pl.col("date") == bars["date"][2])
        bars = bars.with_columns(
            target_weight=risk.cast(pl.Float64),
            rebalance=pl.col("date") == bars["date"][0],
        )
        eq, orders = replay(bars, self.costs)
        ratio = bars["close"][1] / (bars["close"][1] - 0.02)
        adjusted, _ = replay(
            bars.with_columns(
                cash_dividend=pl.when(event).then(0.02).otherwise(0.0),
                adj_factor=pl.when(risk & (pl.col("date") >= bars["date"][2]))
                .then(ratio)
                .otherwise(1.0),
            ).with_columns(hfq_close=pl.col("close") * pl.col("adj_factor")),
            self.costs,
        )
        self.assertEqual(orders.height, 1)
        self.assertAlmostEqual(
            adjusted["cash"][2] - eq["cash"][2], orders["delta"][0] * 0.02
        )
        with self.assertRaisesRegex(ValueError, "missing held"):
            replay(bars.filter(~event), self.costs)

    def test_invalid_factor_and_partial_benchmark(self):
        bars = _synthetic_etf_panel(20)
        with self.assertRaisesRegex(ValueError, "adj_factor"):
            validate(
                bars.with_columns(adj_factor=0.0), require_dense=False, price_decimals=3
            )
        eq, orders = replay(etf_rotation_weights(bars), self.costs)
        self.assertIsNone(
            compute_metrics(eq, orders, benchmark_bars=bars.slice(1))["excess_return"]
        )

    def test_share_events_and_limit_rounding(self):
        from src.data_pipeline.etf_fetcher import _limit_price, _parse_actions

        payload = (
            'var shTESThfq={"total":3,"data":['
            '{"d":"2022-09-05","f":"1","s":"0.36555","u":"0"},'
            '{"d":"2024-01-10","f":"1","s":"0.36555","u":"0.037"},'
            '{"d":"1900-01-01","f":"1","s":"1","u":"0"}]}; /* signature */'
        )
        events = _parse_actions(payload, "shTEST")
        self.assertEqual(events[1], (date(2022, 9, 5), 0.0, 0.36555))
        self.assertEqual(events[2], (date(2024, 1, 10), 0.037, 1.0))
        self.assertEqual(_limit_price(1.005 * 1.1), 1.106)
        with self.assertRaises(ValueError):
            _parse_actions("error", "shTEST")

    def test_zero_volume_verification(self):
        from io import BytesIO
        from unittest.mock import patch

        from src.data_pipeline.etf_fetcher import _confirm_trading

        payload = (
            b'{"data":{"szTEST":{"day":[["2024-11-01","2.1","2","2.2","1.9","10"]]}}}'
        )
        with patch(
            "src.data_pipeline.etf_fetcher.urlopen",
            side_effect=lambda *args, **kwargs: BytesIO(payload),
        ):
            _confirm_trading("szTEST", date(2024, 11, 1), 2.1, 2.0)
            with self.assertRaisesRegex(ValueError, "conflicting"):
                _confirm_trading("szTEST", date(2024, 11, 1), 2.1, 1.99)

    def test_retry_blocked_buy_and_supersede(self):
        bars = (
            _synthetic_etf_panel(5)
            .filter(pl.col("symbol") == "510300")
            .with_columns(
                target_weight=pl.lit(1.0),
                rebalance=pl.Series([True, False, False, False, False]),
                suspended=pl.Series([False, True, False, False, False]),
            )
        )
        _, off = replay(bars, self.costs)
        _, on = replay(bars, self.costs, retry_rejected=True)
        self.assertEqual(off["status"].to_list(), ["unavailable"])
        self.assertEqual(on["status"].to_list(), ["unavailable", "filled"])
        self.assertEqual(on["date"][1], bars["date"][2])
        bars[1, "rebalance"] = True
        bars[1, "target_weight"] = 0.0
        _, updated = replay(bars, self.costs, retry_rejected=True)
        self.assertTrue(updated.equals(off))

    def test_retry_blocked_sale_before_purchase(self):
        bars = _synthetic_etf_panel(5).filter(pl.col("role") == "risk")
        dates = bars["date"].unique().sort()
        first = pl.col("symbol") == "510300"
        bars = bars.with_columns(
            target_weight=(first == (pl.col("date") == dates[0])).cast(pl.Float64),
            rebalance=pl.col("date") <= dates[1],
            open=pl.when(first & (pl.col("date") == dates[2]))
            .then(pl.col("lower"))
            .otherwise(pl.col("open")),
        )
        _, orders = replay(bars, self.costs, retry_rejected=True)
        self.assertEqual(
            orders.filter(pl.col("date") == dates[2])["status"][0], "limit"
        )
        retry = orders.filter(pl.col("date") == dates[3])
        self.assertEqual(retry["symbol"].to_list(), ["510300", "510500"])
        self.assertEqual(retry["status"].to_list(), ["filled", "filled"])
        self.assertEqual(orders["date"][-1], dates[3])

    def test_action_consistency_before_any_purchase(self):
        bars = _synthetic_etf_panel(3)
        for col, value in [
            ("cash_dividend", 0.02),
            ("split_ratio", 0.5),
            ("adj_factor", 1.1),
        ]:
            with (
                self.subTest(col=col),
                self.assertRaisesRegex(ValueError, "510300.*adj_factor"),
            ):
                df = bars.with_columns(cash_dividend=0.0, split_ratio=1.0)
                df[1, col] = value
                validate(df, price_decimals=3, require_dense=False)

    def test_zero_drawdown_training_order(self):
        from src.backtest_vec.wfo import _training_rank

        def rank(ret, calmar):
            return _training_rank(
                {"total_return": ret, "calmar": calmar, "sharpe": None}
            )

        self.assertGreater(rank(0.01, None), rank(0.0, None))
        self.assertGreater(rank(0.0, None), rank(-0.02, -0.5))
        self.assertGreater(rank(0.02, 1.0), rank(0.03, 0.5))
