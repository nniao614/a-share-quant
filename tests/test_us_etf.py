import unittest
from datetime import date, timedelta
from math import sin

import polars as pl
import yaml

from src.backtest_event.engine import Costs
from src.backtest_event.ledger import run_stateful_backtest
from src.backtest_event.metrics import yearly_breakdown
from src.backtest_vec.stateful_wfo import run_capital_stress, run_stateful_wfo
from src.data_pipeline.bars import validate
from src.factors.us_etf_strategy import (
    RotationConfig,
    decide_weights,
    portfolio_annualized_vol,
)
from src.run_us_etf import DEFAULT_CONFIG, demo


def _synthetic_us_panel(n_days: int = 90) -> pl.DataFrame:
    start = date(2022, 1, 3)
    days = [start + timedelta(days=i) for i in range(int(n_days * 1.5)) if i % 7 < 5][
        :n_days
    ]
    rows = []
    specs = [
        ("SPY", "risk", 0.0012, 0.012),
        ("QQQ", "risk", 0.0018, 0.024),
        ("GLD", "defensive", 0.0006, 0.005),
        ("SHY", "defensive", 0.00015, 0.0008),
    ]
    for sym, role, drift, amp in specs:
        px = 100.00
        for i, d in enumerate(days):
            open_px = round(px, 2)
            close_px = round(max(10.0, px * (1.0 + drift + amp * sin(i / 4.0))), 2)
            rows.append(
                (
                    d,
                    sym,
                    False,
                    False,
                    False,
                    open_px,
                    close_px,
                    close_px,
                    None,
                    None,
                    1.0,
                    0.0,
                    1.0,
                    role,
                    "us_etf",
                )
            )
            px = close_px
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
            "cash_dividend": pl.Float64,
            "split_ratio": pl.Float64,
            "role": pl.String,
            "category": pl.String,
        },
        orient="row",
    )


class UsEtfTests(unittest.TestCase):
    def setUp(self) -> None:
        self.costs = Costs(**yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf8")))

    def test_all_null_float64_limits_and_adjustment_validation(self):
        panel = validate(demo(), price_decimals=2, require_dense=False)
        self.assertEqual(panel["upper"].null_count(), panel.height)
        self.assertEqual(panel.schema["upper"], pl.Float64)

        bad = panel.clone()
        spy_rows = bad.with_row_index().filter(pl.col("symbol") == "SPY")["index"].to_list()
        bad[spy_rows[1], "cash_dividend"] = 0.25
        with self.assertRaisesRegex(ValueError, "adj_factor"):
            validate(bad, price_decimals=2, require_dense=False)

    def test_score_modes_rank_buffer_and_covariance_target_vol(self):
        days = [date(2023, 1, 2) + timedelta(days=i) for i in range(31)]
        # SPY steady uptrend with small noise, QQQ choppy higher recent spike, IWM weak
        history: dict[str, list[tuple[date, float]]] = {"SPY": [], "QQQ": [], "IWM": [], "SHY": []}
        for i, d in enumerate(days):
            history["SPY"].append((d, 100.0 * (1.003 ** i) * (1.0 + 0.006 * sin(i))))
            history["QQQ"].append((d, 100.0 * (1.004 ** i) * (1.0 + 0.03 * (1 if i % 2 == 0 else -1))))
            history["IWM"].append((d, 100.0 * (1.002 ** i) * (1.0 + 0.002 * sin(i + 1))))
            history["SHY"].append((d, 100.0 + 0.01 * i))

        day_rows = {
            s: {"symbol": s, "suspended": False, "delisted": False, "role": "defensive" if s == "SHY" else "risk"}
            for s in history
        }

        for mode in ("return", "risk_adj", "slope_r2"):
            cfg = RotationConfig(momentum_window=15, ma_window=10, top_k=1, score_mode=mode)
            w, scores = decide_weights(day_rows, history, set(), cfg)
            self.assertLessEqual(sum(w.values()), 1.0 + 1e-9)
            self.assertIsNotNone(scores["SPY"])

        # Rank buffer keeps held IWM if within top_k + rank_buffer
        cfg_no_buf = RotationConfig(momentum_window=15, ma_window=10, top_k=1, rank_buffer=0, score_mode="return")
        cfg_buf = RotationConfig(momentum_window=15, ma_window=10, top_k=1, rank_buffer=2, score_mode="return")
        w_no_buf, _ = decide_weights(day_rows, history, {"IWM"}, cfg_no_buf)
        w_buf, _ = decide_weights(day_rows, history, {"IWM"}, cfg_buf)
        self.assertNotIn("IWM", w_no_buf)
        self.assertEqual(w_buf, {"IWM": 1.0})

        # Covariance target_vol scales down volatile QQQ/SPY without leverage; excess stays in cash
        cfg_vol = RotationConfig(
            momentum_window=15,
            ma_window=10,
            top_k=2,
            weighting_mode="inv_vol",
            vol_window=20,
            target_vol=0.03,
            excess_to="cash",
        )
        w_vol, _ = decide_weights(day_rows, history, set(), cfg_vol)
        self.assertLess(sum(w_vol.values()), 1.0)
        self.assertNotIn("SHY", w_vol)
        est_vol = portfolio_annualized_vol(w_vol, history, 20)
        self.assertIsNotNone(est_vol)
        self.assertLessEqual(est_vol, 0.0305)

    def test_target_vol_scales_high_vol_defensive_etf_when_risk_off(self):
        days = [date(2023, 1, 2) + timedelta(days=i) for i in range(31)]
        history: dict[str, list[tuple[date, float]]] = {"SPY": [], "TLT": []}
        for i, d in enumerate(days):
            # SPY downtrend (ineligible)
            history["SPY"].append((d, 100.0 * (0.996 ** i)))
            # TLT uptrend with strong oscillation (high vol defensive ETF)
            history["TLT"].append((d, 100.0 * (1.003 ** i) * (1.0 + 0.025 * (1 if i % 2 == 0 else -1))))

        day_rows = {
            "SPY": {"symbol": "SPY", "suspended": False, "delisted": False, "role": "risk"},
            "TLT": {"symbol": "TLT", "suspended": False, "delisted": False, "role": "defensive"},
        }
        cfg = RotationConfig(
            momentum_window=15,
            ma_window=10,
            top_k=1,
            vol_window=20,
            target_vol=0.05,
            excess_to="cash",
            defensive_mode="best_positive",
        )
        w, _ = decide_weights(day_rows, history, set(), cfg)
        self.assertIn("TLT", w)
        self.assertGreater(w["TLT"], 0.0)
        self.assertLess(w["TLT"], 1.0)
        est_vol = portfolio_annualized_vol(w, history, 20)
        self.assertIsNotNone(est_vol)
        self.assertLessEqual(est_vol, 0.0505)

    def test_stateful_backtest_strict_prefix_invariance(self):
        full = validate(_synthetic_us_panel(90), price_decimals=2, require_dense=False)
        first_50 = full["date"].unique().sort().head(50).to_list()
        prefix = full.filter(pl.col("date").is_in(first_50))
        cfg = RotationConfig(
            momentum_window=10,
            ma_window=15,
            top_k=2,
            rebalance_days=5,
            rank_buffer=1,
            score_mode="slope_r2",
            weighting_mode="inv_vol",
            target_vol=0.12,
        )
        eq_full, ord_full, dec_full = run_stateful_backtest(full, self.costs, cfg, retry_rejected=True)
        eq_pre, ord_pre, dec_pre = run_stateful_backtest(prefix, self.costs, cfg, retry_rejected=True)
        self.assertTrue(eq_full.filter(pl.col("date").is_in(first_50)).equals(eq_pre))
        self.assertTrue(ord_full.filter(pl.col("date").is_in(first_50)).equals(ord_pre))
        self.assertTrue(dec_full.filter(pl.col("date").is_in(first_50)).equals(dec_pre))

    def test_stateful_wfo_continuity_and_prefix_invariance(self):
        full = validate(_synthetic_us_panel(70), price_decimals=2, require_dense=False)
        dates = full["date"].unique().sort().to_list()
        grid = [
            RotationConfig(momentum_window=5, ma_window=10, top_k=1, rebalance_days=5, rank_buffer=1),
            RotationConfig(momentum_window=10, ma_window=10, top_k=2, rebalance_days=5, rank_buffer=1),
        ]
        eq_all, ord_all, _, folds_all = run_stateful_wfo(
            full, self.costs, grid, train_days=30, test_days=15, retry_rejected=True
        )
        prefix_45 = full.filter(pl.col("date").is_in(dates[:45]))
        eq_pre, ord_pre, _, folds_pre = run_stateful_wfo(
            prefix_45, self.costs, grid, train_days=30, test_days=15, retry_rejected=True
        )
        # Fold 1 [dates[30] .. dates[44]] must be identical before Fold 2 boundary decision
        fold1_dates = dates[30:45]
        self.assertTrue(eq_all.filter(pl.col("date").is_in(fold1_dates)).equals(eq_pre))
        self.assertTrue(ord_all.filter(pl.col("date").is_in(fold1_dates)).equals(ord_pre))
        self.assertEqual(folds_all[0]["momentum_window"], folds_pre[0]["momentum_window"])
        self.assertGreaterEqual(len(folds_all), 3)

    def test_yearly_breakdown_and_capital_stress(self):
        panel = validate(demo(), price_decimals=2, require_dense=False)
        cfg = RotationConfig(momentum_window=10, ma_window=15, top_k=2, rebalance_days=10)
        eq, _, _ = run_stateful_backtest(panel, self.costs, cfg)
        yr = yearly_breakdown(eq, benchmark_bars=panel, benchmark_symbol="SPY")
        self.assertEqual(len(yr), 1)
        stress = run_capital_stress(panel, self.costs, cfg, capitals=(500, 10000))
        self.assertEqual([r["initial_cash"] for r in stress], [500, 10000])

    def test_wfo_boundary_decisions_unique_and_explain_next_day(self):
        full = validate(_synthetic_us_panel(70), price_decimals=2, require_dense=False)
        grid = [
            RotationConfig(momentum_window=5, ma_window=10, top_k=1, rebalance_days=5),
            RotationConfig(momentum_window=10, ma_window=10, top_k=2, rebalance_days=5),
        ]
        _, _, decs, folds = run_stateful_wfo(
            full, self.costs, grid, train_days=30, test_days=15, retry_rejected=True
        )
        # Exactly one decision row per (date, symbol) even across WFO fold boundaries!
        self.assertEqual(decs.height, decs.select("date", "symbol").unique().height)
        self.assertIn("fold", decs.columns)
        self.assertIn("config_hash", decs.columns)
        for f in folds[1:]:
            train_end = date.fromisoformat(f["train_end"])
            bnd_rows = decs.filter(pl.col("date") == train_end)
            self.assertEqual(bnd_rows["fold"].unique().to_list(), [f["fold"]])
            self.assertEqual(bnd_rows["config_hash"].unique().to_list(), [f["config_hash"]])

    def test_fetcher_post_cutoff_split_and_residual_guard(self):
        from src.data_pipeline.us_etf_fetcher import _fetch_single_us_etf, _future_split_product

        class _FakeSeries:
            def __init__(self, items):
                self._items = items
            def __len__(self):
                return len(self._items)
            def items(self):
                return iter(self._items)

        class _FakeHist:
            def __init__(self, rows, split_adj=1.0, bad_adj=False):
                self.index = [r[0] for r in rows]
                self.columns = ["Open", "High", "Low", "Close", "Volume", "Dividends", "Stock Splits", "Adj Close"]
                self._rows = rows
                self._split_adj = split_adj
                self._bad_adj = bad_adj
            @property
            def empty(self):
                return len(self._rows) == 0
            @property
            def iloc(self):
                return self
            def isna(self):
                return self
            def any(self):
                class _False:
                    def __bool__(self):
                        return False
                    def any(self):
                        return False
                return _False()
            def sort_index(self):
                return self
            def __getitem__(self, key):
                if isinstance(key, (list, int, slice)):
                    return self
                idx_map = {"Open": 1, "High": 2, "Low": 3, "Close": 4, "Volume": 5, "Dividends": 6, "Stock Splits": 7, "Adj Close": 8}
                pos = idx_map[key]
                class _Col:
                    def __init__(self, vals):
                        self._vals = vals
                    def tolist(self):
                        return self._vals
                return _Col([r[pos] for r in self._rows])

        class _FakeTicker:
            def __init__(self, post_split=2.0, bad_adj=False):
                self.splits = _FakeSeries([(date(2025, 6, 1), post_split)])
                self._bad_adj = bad_adj
                self._post_split = post_split
            def history(self, **kwargs):
                end = kwargs.get("end")
                base = [
                    (date(2025, 1, 2), 100.0, 101.0, 99.0, 100.0, 1000, 0.0, 0.0, 100.0),
                    (date(2025, 1, 3), 102.0, 103.0, 101.0, 102.0, 1000, 0.0, 0.0, 102.0 if not self._bad_adj else 130.0),
                ]
                return _FakeHist(base, split_adj=self._post_split, bad_adj=self._bad_adj)

        class _FakeYF:
            def __init__(self, bad_adj=False):
                self._bad_adj = bad_adj
            def Ticker(self, sym):
                return _FakeTicker(bad_adj=self._bad_adj)

        self.assertAlmostEqual(_future_split_product([(date(2025, 6, 1), 2.0)], date(2025, 5, 1)), 2.0)
        df_cut, info_cut = _fetch_single_us_etf(_FakeYF(), {"symbol": "SPY"}, "2025-01-01", "2025-05-01")
        # 100 split-adjusted with a post-cutoff 2:1 split reconstructs back to nominal $200!
        self.assertAlmostEqual(float(df_cut["close"][0]), 200.0)
        self.assertEqual(info_cut["price_basis"], "reconstructed_raw")
        with self.assertRaisesRegex(ValueError, "residual"):
            _fetch_single_us_etf(_FakeYF(bad_adj=True), {"symbol": "SPY"}, "2025-01-01", None)
