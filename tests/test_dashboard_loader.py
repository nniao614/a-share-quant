import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.dashboard.loader import load_dashboard_data, to_taipei_str
from src.execution.shadow_ledger import append_snapshot_parquet


class DashboardLoaderTests(unittest.TestCase):
    def test_empty_state_and_timezone_conversion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = load_dashboard_data(root / "wfo", root / "paper", root / "missing.json")
            self.assertIsNone(data["snapshots"])
            self.assertIsNone(data["live_paper_metrics"])
            self.assertFalse(data["stale_alert"])
            self.assertFalse(data["execution_alert"])
            self.assertEqual(to_taipei_str("2025-01-15T14:30:00+00:00"), "2025-01-15 22:30:00 CST")

    def test_segmented_metrics_positions_and_stale_alert(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wfo_dir = root / "wfo"
            paper_dir = root / "paper"
            wfo_dir.mkdir()
            paper_dir.mkdir()

            (wfo_dir / "metrics.json").write_text(
                json.dumps({"total_return": 0.50, "cagr": 0.10, "sharpe": 0.85, "max_drawdown": -0.15}),
                encoding="utf8",
            )
            append_snapshot_parquet(
                paper_dir / "snapshots.parquet",
                {
                    "date": "2025-01-15",
                    "paper_cash": 2000.0,
                    "paper_equity": 10000.0,
                    "shadow_cash": 2050.0,
                    "shadow_dividend_accrued": 50.0,
                    "shadow_equity": 10050.0,
                    "benchmark_close": 500.0,
                    "positions_json": json.dumps(
                        {"SPY": {"qty": 16, "current_price": 500.0, "market_value": 8000.0, "unrealized_pl": 100.0}}
                    ),
                    "target_weights_json": json.dumps({"SPY": 0.80}),
                    "recorded_at_utc": "2025-01-15T21:15:00+00:00",
                },
            )
            append_snapshot_parquet(
                paper_dir / "snapshots.parquet",
                {
                    "date": "2025-01-16",
                    "paper_cash": 2000.0,
                    "paper_equity": 10160.0,
                    "shadow_cash": 2050.0,
                    "shadow_dividend_accrued": 50.0,
                    "shadow_equity": 10210.0,
                    "benchmark_close": 505.0,
                    "positions_json": json.dumps(
                        {"SPY": {"qty": 16, "current_price": 510.0, "market_value": 8160.0, "unrealized_pl": 260.0}}
                    ),
                    "target_weights_json": json.dumps({"SPY": 0.80}),
                    "recorded_at_utc": "2025-01-16T21:15:00+00:00",
                },
            )
            # Fixed Wednesday timestamp -> 48h earlier is Monday -> 48 weekday hours > 36
            now_wed = datetime(2025, 1, 15, 20, 0, tzinfo=timezone.utc)
            old_ts = (now_wed - timedelta(hours=48)).isoformat()
            (paper_dir / "runs.jsonl").write_text(
                json.dumps({"timestamp_utc": old_ts, "stage": "reconcile_close", "status": "OK"}) + "\n",
                encoding="utf8",
            )

            data = load_dashboard_data(wfo_dir, paper_dir, now_utc=now_wed, stale_hours=36)
            self.assertTrue(data["scheduler_stale_alert"])
            self.assertTrue(data["stale_alert"])
            self.assertAlmostEqual(data["live_paper_metrics"]["total_return"], 0.016)
            self.assertAlmostEqual(data["wfo_metrics"]["total_return"], 0.50)
            pos = data["positions_comparison"][0]
            self.assertEqual(pos["symbol"], "SPY")
            self.assertAlmostEqual(pos["actual_weight"], 8160.0 / 10160.0)
            self.assertAlmostEqual(pos["drift"], 8160.0 / 10160.0 - 0.80)

    def test_unknown_target_and_weekend_freshness_and_execution_alert(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wfo_dir = root / "wfo"
            paper_dir = root / "paper"
            wfo_dir.mkdir()
            paper_dir.mkdir()

            append_snapshot_parquet(
                paper_dir / "snapshots.parquet",
                {
                    "date": "2025-01-17",
                    "paper_cash": 2000.0,
                    "paper_equity": 10000.0,
                    "shadow_cash": 2000.0,
                    "shadow_dividend_accrued": 0.0,
                    "shadow_equity": 10000.0,
                    "benchmark_close": 500.0,
                    "positions_json": json.dumps(
                        {"SPY": {"qty": 16, "current_price": 500.0, "market_value": 8000.0, "unrealized_pl": 0.0}}
                    ),
                    "target_weights_json": None,
                    "valuation_warnings": "missing_mark_prices:XYZ",
                    "recorded_at_utc": "2025-01-17T21:15:00+00:00",
                },
            )
            # Friday 16:15 NY -> Monday 08:30 NY is ~64h wall clock, but only ~16 weekday hours!
            fri_ts = "2025-01-17T21:15:00+00:00"
            mon_now = datetime(2025, 1, 20, 13, 30, tzinfo=timezone.utc)
            (paper_dir / "runs.jsonl").write_text(
                json.dumps({"timestamp_utc": fri_ts, "stage": "execute_open_window", "status": "HALTED_UNKNOWN_BUY"}) + "\n",
                encoding="utf8",
            )
            meta = root / "meta.json"
            meta.write_text(json.dumps({"fetched_at_utc": fri_ts}), encoding="utf8")

            data = load_dashboard_data(wfo_dir, paper_dir, meta, now_utc=mon_now, stale_hours=36)
            self.assertFalse(data["data_stale_alert"])
            self.assertFalse(data["scheduler_stale_alert"])
            self.assertTrue(data["execution_alert"])
            self.assertFalse(data["target_known"])
            self.assertEqual(data["valuation_warnings"], "missing_mark_prices:XYZ")
            pos = data["positions_comparison"][0]
            self.assertIsNone(pos["target_weight"])
            self.assertIsNone(pos["drift"])
            self.assertEqual(pos["target_status"], "UNKNOWN")
