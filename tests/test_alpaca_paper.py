import json
import os
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import polars as pl

from src.backtest_event.engine import Costs
from src.backtest_event.ledger import run_stateful_backtest
from src.dashboard.loader import load_dashboard_data
from src.data_pipeline.bars import validate
from src.execution.alpaca_paper import (
    BrokerQueryError,
    PaperDeployConfig,
    PaperRiskConfig,
    enforce_paper_environment,
    execute_open_window,
    load_deploy_config,
    plan_after_close,
    reconcile_close,
    save_deploy_config,
)
from src.execution.shadow_ledger import rebuild_shadow_state
from src.execution.state_store import ExecutionStateStore
from src.factors.us_etf_strategy import RotationConfig
from src.run_us_etf import demo


class FakeBroker:
    def __init__(
        self,
        *,
        account_id: str = "paper-acct-1",
        equity: float = 100000.0,
        cash: float = 100000.0,
        holidays: set[date] | None = None,
    ) -> None:
        self.account_id = account_id
        self.equity = equity
        self.cash = cash
        self.holidays = holidays or set()
        self.positions: dict[str, dict] = {}
        self.quotes: dict[str, dict] = {}
        self.orders_by_cid: dict[str, dict] = {}
        self.submitted_calls: list[dict] = []
        self.fail_on_submit_cid: str | None = None
        self.query_error_cids: set[str] = set()
        self.partial_cids: dict[str, int] = {}
        self.custom_open_close: dict[date, tuple[str, str]] = {}

    def get_account(self) -> dict:
        return {
            "account_id": self.account_id,
            "cash": self.cash,
            "non_marginable_buying_power": self.cash,
            "equity": self.equity,
            "shorting_enabled": False,
            "status": "ACTIVE",
        }

    def get_positions(self) -> dict[str, dict]:
        return {k: dict(v) for k, v in self.positions.items()}

    def get_latest_quotes(self, symbols: list[str]) -> dict[str, dict]:
        return {s: self.quotes[s] for s in symbols if s in self.quotes}

    def get_order_by_client_id(self, client_order_id: str) -> dict | None:
        if client_order_id in self.query_error_cids:
            raise BrokerQueryError(f"simulated 503 for {client_order_id}")
        return self.orders_by_cid.get(client_order_id)

    def get_open_orders(self) -> list[dict]:
        return [
            o
            for o in self.orders_by_cid.values()
            if o["status"] in ("SUBMITTED", "PARTIAL", "CANCEL_PENDING")
        ]

    def submit_limit_order(
        self,
        *,
        symbol: str,
        side: str,
        qty: int,
        limit_price: float,
        client_order_id: str,
        tif: str = "day",
    ) -> dict:
        self.submitted_calls.append(
            {
                "symbol": symbol,
                "side": side,
                "qty": qty,
                "limit_price": limit_price,
                "cid": client_order_id,
            }
        )
        if self.fail_on_submit_cid == client_order_id:
            # Broker accepted & filled order even though client timed out
            self.orders_by_cid[client_order_id] = {
                "broker_order_id": f"brk-{client_order_id}",
                "client_order_id": client_order_id,
                "symbol": symbol,
                "status": "FILLED",
                "filled_qty": qty,
                "filled_avg_price": limit_price,
                "filled_at_utc": None,
            }
            if side == "buy":
                self.cash -= qty * limit_price
                prev_qty = self.positions.get(symbol, {}).get("qty", 0)
                self.positions[symbol] = {
                    "qty": prev_qty + qty,
                    "avg_entry_price": limit_price,
                    "current_price": limit_price,
                    "market_value": (prev_qty + qty) * limit_price,
                    "unrealized_pl": 0.0,
                }
            raise TimeoutError("simulated read timeout")

        if client_order_id in self.partial_cids:
            p_qty = self.partial_cids[client_order_id]
            fill_px = round(limit_price, 2)
            rec = {
                "broker_order_id": f"brk-{client_order_id}",
                "client_order_id": client_order_id,
                "symbol": symbol,
                "status": "PARTIAL",
                "filled_qty": p_qty,
                "filled_avg_price": fill_px,
                "filled_at_utc": None,
            }
            self.orders_by_cid[client_order_id] = rec
            return rec

        fill_px = round(limit_price * (0.999 if side == "buy" else 1.001), 2)
        if side == "sell":
            self.cash += qty * fill_px
            cur = self.positions[symbol]["qty"] - qty
            if cur > 0:
                self.positions[symbol]["qty"] = cur
            else:
                self.positions.pop(symbol, None)
        else:
            self.cash -= qty * fill_px
            prev_qty = self.positions.get(symbol, {}).get("qty", 0)
            self.positions[symbol] = {
                "qty": prev_qty + qty,
                "avg_entry_price": fill_px,
                "current_price": fill_px,
                "market_value": (prev_qty + qty) * fill_px,
                "unrealized_pl": 0.0,
            }
        rec = {
            "broker_order_id": f"brk-{client_order_id}",
            "client_order_id": client_order_id,
            "symbol": symbol,
            "status": "FILLED",
            "filled_qty": qty,
            "filled_avg_price": fill_px,
            "filled_at_utc": None,
        }
        self.orders_by_cid[client_order_id] = rec
        return rec

    def get_calendar(self, start: date, end: date) -> list[dict]:
        days = []
        cur = start
        while cur <= end:
            if cur.weekday() < 5 and cur not in self.holidays:
                op, cl = self.custom_open_close.get(cur, ("09:30", "16:00"))
                days.append({"date": cur, "open": op, "close": cl})
            cur += timedelta(days=1)
        return days


class AlpacaPaperTests(unittest.TestCase):
    def setUp(self) -> None:
        self._old_env = {
            k: os.environ.get(k)
            for k in ("ALPACA_PAPER", "ALPACA_BASE_URL", "APCA_API_BASE_URL")
        }
        os.environ["ALPACA_PAPER"] = "true"
        os.environ.pop("ALPACA_BASE_URL", None)
        os.environ.pop("APCA_API_BASE_URL", None)

    def tearDown(self) -> None:
        for k, v in self._old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_paper_only_guardrails(self):
        enforce_paper_environment()
        os.environ["ALPACA_PAPER"] = "false"
        with self.assertRaisesRegex(RuntimeError, "ALPACA_PAPER"):
            enforce_paper_environment()
        os.environ["ALPACA_PAPER"] = "true"
        os.environ["ALPACA_BASE_URL"] = "https://api.alpaca.markets"
        with self.assertRaisesRegex(RuntimeError, "forbidden"):
            enforce_paper_environment()

    def test_dry_run_and_timeout_recovery_prevent_duplicate_orders(self):
        with tempfile.TemporaryDirectory() as tmp:
            paper_dir = Path(tmp)
            now_utc = datetime(2025, 1, 15, 14, 31, tzinfo=timezone.utc)
            broker = FakeBroker()
            broker.quotes = {
                s: {"bid": 99.9, "ask": 100.1, "mid": 100.0, "timestamp_utc": now_utc}
                for s in ("SPY", "QQQ", "GLD", "SHY")
            }
            store = ExecutionStateStore(paper_dir / "paper_state.sqlite")
            store.save_plan("p1", "2025-01-14", "2025-01-15", {"SPY": 1.0})

            # Dry run never submits to broker and never pollutes orders table
            dry = execute_open_window("p1", broker, paper_dir, submit=False, now_utc=now_utc)
            self.assertEqual(dry["status"], "DRY_RUN")
            self.assertEqual(len(broker.submitted_calls), 0)
            self.assertEqual(len(store.all_orders()), 0)
            self.assertGreater(len(store.list_dry_run_previews("p1")), 0)

            # Simulate timeout leaving order UNKNOWN -> circuit breaker halts
            broker.fail_on_submit_cid = "p1-SPY-buy"
            res = execute_open_window("p1", broker, paper_dir, submit=True, now_utc=now_utc)
            self.assertEqual(res["status"], "HALTED_UNKNOWN_BUY")
            self.assertEqual(res["orders"][0]["status"], "UNKNOWN")
            self.assertEqual(len(broker.submitted_calls), 1)

            # Re-running reconciles UNKNOWN -> FILLED via client_order_id and does NOT duplicate submit
            res2 = execute_open_window("p1", broker, paper_dir, submit=True, now_utc=now_utc)
            self.assertEqual(res2["status"], "SUBMITTED")
            self.assertEqual(len(broker.submitted_calls), 1)

    def test_concurrent_lock_blocks_overlapping_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            paper_dir = Path(tmp)
            store = ExecutionStateStore(paper_dir / "paper_state.sqlite")
            self.assertTrue(store.acquire_lock("execute_open_window", "other-pid"))
            with self.assertRaisesRegex(RuntimeError, "concurrent"):
                execute_open_window("p1", FakeBroker(), paper_dir, submit=False)

    def test_two_stage_sell_then_buy_and_shadow_dividend_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            paper_dir = Path(tmp)
            now_utc = datetime(2025, 1, 16, 14, 31, tzinfo=timezone.utc)
            broker = FakeBroker(equity=10000.0, cash=0.0)
            broker.positions = {
                "SPY": {
                    "qty": 100,
                    "avg_entry_price": 100.0,
                    "current_price": 100.0,
                    "market_value": 10000.0,
                    "unrealized_pl": 0.0,
                }
            }
            broker.quotes = {
                "SPY": {"bid": 99.95, "ask": 100.05, "mid": 100.0, "timestamp_utc": now_utc},
                "QQQ": {"bid": 199.90, "ask": 200.10, "mid": 200.0, "timestamp_utc": now_utc},
            }
            store = ExecutionStateStore(paper_dir / "paper_state.sqlite")
            store.upsert_planned_order(
                client_order_id="p0-SPY-buy",
                plan_id="p0",
                signal_date="2025-01-10",
                exec_date="2025-01-13",
                symbol="SPY",
                side="buy",
                qty=100,
                limit_price=100.0,
                ref_price=100.0,
            )
            store.update_order_status(
                "p0-SPY-buy", status="FILLED", filled_qty=100, filled_avg_price=100.0
            )
            store.record_corporate_action("SPY", "2025-01-14", cash_dividend=1.00)

            store.save_plan("p2", "2025-01-15", "2025-01-16", {"QQQ": 1.0})
            res = execute_open_window(
                "p2",
                broker,
                paper_dir,
                submit=True,
                risk=PaperRiskConfig(budget_cap=100000.0, max_order_notional=100000.0),
                now_utc=now_utc,
            )
            self.assertEqual(res["status"], "SUBMITTED")
            self.assertEqual([c["side"] for c in broker.submitted_calls], ["sell", "buy"])
            self.assertGreaterEqual(broker.cash, 0.0)

            snap = reconcile_close(
                broker,
                paper_dir,
                initial_cash=10000.0,
                as_of_date=date(2025, 1, 16),
                plan_id="p2",
            )
            shadow = rebuild_shadow_state(
                store,
                initial_cash=10000.0,
                mark_prices={"SPY": 100.0, "QQQ": 200.0},
                as_of_date="2025-01-16",
            )
            self.assertEqual(snap["shadow_dividend_accrued"], 100.0)
            self.assertEqual(snap["shadow_dividend_receivable"], 100.0)
            self.assertGreater(snap["shadow_equity"], snap["paper_equity"])
            self.assertEqual(shadow["shadow_equity"], snap["shadow_equity"])

    def test_plan_after_close_uses_broker_positions(self):
        with tempfile.TemporaryDirectory() as tmp:
            paper_dir = Path(tmp)
            bars = demo()
            last_d = bars["date"].max()
            # Simulate running shortly after last bar market close (16:15 NY)
            now_utc = datetime(last_d.year, last_d.month, last_d.day, 20, 15, tzinfo=timezone.utc)
            broker = FakeBroker()
            cfg = RotationConfig(momentum_window=10, ma_window=15, top_k=2, rebalance_days=1)
            plan = plan_after_close(bars, cfg, broker, paper_dir, now_utc=now_utc)
            self.assertIn("target_weights", plan)
            self.assertLessEqual(sum(plan["target_weights"].values()), 1.0 + 1e-9)

    # --- Repro 1 & P0-01 & P0-04: Whole-batch risk gate + unknown external positions + daily turnover ---
    def test_repro1_pretrade_turnover_and_external_position_send_zero_orders(self):
        with tempfile.TemporaryDirectory() as tmp:
            paper_dir = Path(tmp)
            now_utc = datetime(2025, 1, 15, 14, 31, tzinfo=timezone.utc)
            broker = FakeBroker(equity=20000.0, cash=10000.0)
            broker.positions = {
                "OTHER": {"qty": 100, "market_value": 10000.0, "current_price": 100.0},
            }
            broker.quotes = {
                "SPY": {"bid": 99.9, "ask": 100.1, "mid": 100.0, "timestamp_utc": now_utc},
                "OTHER": {"bid": 99.9, "ask": 100.1, "mid": 100.0, "timestamp_utc": now_utc},
            }
            store = ExecutionStateStore(paper_dir / "paper_state.sqlite")
            store.save_plan("p1", "2025-01-14", "2025-01-15", {"SPY": 0.9})

            res = execute_open_window(
                "p1",
                broker,
                paper_dir,
                submit=True,
                risk=PaperRiskConfig(max_daily_turnover=0.01),
                now_utc=now_utc,
                universe_symbols={"SPY"},
            )
            self.assertEqual(res["status"], "HALTED_UNKNOWN_POSITIONS")
            self.assertEqual(broker.submitted_calls, [])

            # Even without OTHER, selling SPY (50%) then buying QQQ (50%) hits 1% turnover limit BEFORE any sell!
            broker2 = FakeBroker(equity=10000.0, cash=0.0)
            broker2.positions = {
                "SPY": {"qty": 100, "market_value": 10000.0, "current_price": 100.0},
            }
            broker2.quotes = {
                "SPY": {"bid": 99.9, "ask": 100.1, "mid": 100.0, "timestamp_utc": now_utc},
                "QQQ": {"bid": 99.9, "ask": 100.1, "mid": 100.0, "timestamp_utc": now_utc},
            }
            paper_dir2 = paper_dir / "sub2"
            store2 = ExecutionStateStore(paper_dir2 / "paper_state.sqlite")
            store2.save_plan("p1", "2025-01-14", "2025-01-15", {"QQQ": 0.9})
            with self.assertRaisesRegex(RuntimeError, "turnover"):
                execute_open_window(
                    "p1",
                    broker2,
                    paper_dir2,
                    submit=True,
                    risk=PaperRiskConfig(max_daily_turnover=0.01),
                    now_utc=now_utc,
                    universe_symbols={"SPY", "QQQ"},
                )
            self.assertEqual(broker2.submitted_calls, [])

            # Splitting across two plans on same day cannot bypass daily turnover
            store2.save_plan("p_small1", "2025-01-14", "2025-01-15", {"QQQ": 0.6})
            # First run succeeds (~60% turnover <= 0.80 cap)
            broker3 = FakeBroker(equity=10000.0, cash=10000.0)
            broker3.quotes = broker2.quotes
            paper_dir3 = paper_dir / "sub3"
            store3 = ExecutionStateStore(paper_dir3 / "paper_state.sqlite")
            store3.save_plan("p_a", "2025-01-14", "2025-01-15", {"QQQ": 0.6})
            r_ok = execute_open_window(
                "p_a",
                broker3,
                paper_dir3,
                submit=True,
                risk=PaperRiskConfig(max_daily_turnover=0.80),
                now_utc=now_utc,
                universe_symbols={"QQQ", "SPY"},
            )
            self.assertEqual(r_ok["status"], "SUBMITTED")
            store3.save_plan("p_b", "2025-01-14", "2025-01-15", {"QQQ": 0.6, "SPY": 0.35})
            with self.assertRaisesRegex(RuntimeError, "turnover"):
                execute_open_window(
                    "p_b",
                    broker3,
                    paper_dir3,
                    submit=True,
                    risk=PaperRiskConfig(max_daily_turnover=0.80),
                    now_utc=now_utc,
                    universe_symbols={"QQQ", "SPY"},
                )

    # --- Repro 2 & P0-02: Buy-side UNKNOWN stops BBB, broker query exception stays UNKNOWN ---
    def test_repro2_buy_unknown_halts_subsequent_buys_and_query_error_safe(self):
        with tempfile.TemporaryDirectory() as tmp:
            paper_dir = Path(tmp)
            now_utc = datetime(2025, 1, 15, 14, 31, tzinfo=timezone.utc)
            broker = FakeBroker(equity=100000.0, cash=100000.0)
            broker.quotes = {
                "AAA": {"bid": 99.9, "ask": 100.1, "mid": 100.0, "timestamp_utc": now_utc},
                "BBB": {"bid": 99.9, "ask": 100.1, "mid": 100.0, "timestamp_utc": now_utc},
            }
            store = ExecutionStateStore(paper_dir / "paper_state.sqlite")
            store.save_plan("p1", "2025-01-14", "2025-01-15", {"AAA": 0.5, "BBB": 0.5})
            broker.fail_on_submit_cid = "p1-AAA-buy"

            res = execute_open_window("p1", broker, paper_dir, submit=True, now_utc=now_utc)
            self.assertEqual(res["status"], "HALTED_UNKNOWN_BUY")
            # Only AAA submitted; BBB NEVER submitted!
            self.assertEqual([c["symbol"] for c in broker.submitted_calls], ["AAA"])

            # While broker query fails with BrokerQueryError, rerun stays HALTED_UNRESOLVED and submits nothing
            broker.query_error_cids.add("p1-AAA-buy")
            res_err = execute_open_window("p1", broker, paper_dir, submit=True, now_utc=now_utc)
            self.assertEqual(res_err["status"], "HALTED_UNRESOLVED")
            self.assertEqual([c["symbol"] for c in broker.submitted_calls], ["AAA"])

            # Once query recovers, BBB can proceed cleanly without re-submitting AAA
            broker.query_error_cids.clear()
            res_rec = execute_open_window("p1", broker, paper_dir, submit=True, now_utc=now_utc)
            self.assertEqual(res_rec["status"], "SUBMITTED")
            self.assertEqual([c["symbol"] for c in broker.submitted_calls], ["AAA", "BBB"])

    # --- Repro 3 & P0-03: Expired/early/holiday/outside-window/Friday->Tuesday lookup ---
    def test_repro3_plan_expiry_window_holiday_and_overnight_lookup(self):
        with tempfile.TemporaryDirectory() as tmp:
            paper_dir = Path(tmp)
            now_utc = datetime(2025, 1, 15, 14, 31, tzinfo=timezone.utc)
            broker = FakeBroker(holidays={date(2025, 1, 20)})  # MLK Day Monday holiday!
            broker.quotes = {
                "SPY": {"bid": 99.9, "ask": 100.1, "mid": 100.0, "timestamp_utc": now_utc},
            }
            store = ExecutionStateStore(paper_dir / "paper_state.sqlite")
            store.save_plan("p_old", "2020-01-02", "2020-01-03", {"SPY": 0.9})
            r_exp = execute_open_window("p_old", broker, paper_dir, submit=True, now_utc=now_utc)
            self.assertEqual(r_exp["status"], "HALTED_EXPIRED_PLAN")
            self.assertEqual(broker.submitted_calls, [])

            # Early plan (tomorrow) blocked
            store.save_plan("p_early", "2025-01-15", "2025-01-16", {"SPY": 0.9})
            r_early = execute_open_window("p_early", broker, paper_dir, submit=True, now_utc=now_utc)
            self.assertEqual(r_early["status"], "HALTED_EARLY_PLAN")

            # Outside open window (15:00 NY = 20:00 UTC) blocked
            late_utc = datetime(2025, 1, 16, 20, 0, tzinfo=timezone.utc)
            r_late = execute_open_window("p_early", broker, paper_dir, submit=True, now_utc=late_utc)
            self.assertEqual(r_late["status"], "HALTED_OUTSIDE_WINDOW")

            # Friday plan skips MLK holiday (2025-01-20) -> exec_date = Tuesday 2025-01-21
            store.save_plan("us_etf_rotation-2025-01-17", "2025-01-17", "2025-01-21", {"SPY": 0.9})
            # Holiday execution returns HALTED_MARKET_CLOSED
            r_hol = execute_open_window(
                None,
                broker,
                paper_dir,
                submit=True,
                now_utc=datetime(2025, 1, 20, 14, 31, tzinfo=timezone.utc),
            )
            self.assertEqual(r_hol["status"], "HALTED_MARKET_CLOSED")
            # Tuesday open automatically resolves Friday's plan with plan_id=None!
            tue_open = datetime(2025, 1, 21, 14, 31, tzinfo=timezone.utc)
            broker.quotes["SPY"]["timestamp_utc"] = tue_open
            r_tue = execute_open_window(None, broker, paper_dir, submit=True, now_utc=tue_open)
            self.assertEqual(r_tue["status"], "SUBMITTED")
            self.assertEqual(r_tue["plan_id"], "us_etf_rotation-2025-01-17")

    # --- Repro 4 & P0-05: Shadow ledger time filtering (no future fills, partial fill cutoff) ---
    def test_repro4_shadow_ledger_excludes_future_fills_and_respects_fill_times(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = ExecutionStateStore(Path(tmp) / "state.sqlite")
            store.upsert_planned_order(
                client_order_id="o2020-aaa",
                plan_id="p2020",
                signal_date="2020-01-02",
                exec_date="2020-01-03",
                symbol="AAA",
                side="buy",
                qty=400,
                limit_price=100.0,
                ref_price=100.0,
            )
            # Partial fill 100 on 2020-01-03, remaining 300 on 2020-01-04
            store.update_order_status(
                "o2020-aaa",
                status="PARTIAL",
                filled_qty=100,
                filled_avg_price=100.0,
                fill_exec_date="2020-01-03",
            )
            store.update_order_status(
                "o2020-aaa",
                status="FILLED",
                filled_qty=400,
                filled_avg_price=101.5,
                fill_exec_date="2020-01-04",
            )

            s_2019 = rebuild_shadow_state(
                store, initial_cash=50000.0, mark_prices={"AAA": 100.0}, as_of_date="2019-01-01"
            )
            self.assertEqual(s_2019["shadow_positions"], {})
            self.assertEqual(s_2019["shadow_cash"], 50000.0)

            s_day1 = rebuild_shadow_state(
                store, initial_cash=50000.0, mark_prices={"AAA": 100.0}, as_of_date="2020-01-03"
            )
            self.assertEqual(s_day1["shadow_positions"], {"AAA": 100})
            self.assertEqual(s_day1["shadow_cash"], 40000.0)

            s_day2 = rebuild_shadow_state(
                store, initial_cash=50000.0, mark_prices={"AAA": 102.0}, as_of_date="2020-01-04"
            )
            self.assertEqual(s_day2["shadow_positions"], {"AAA": 400})

    # --- Repro 5 & P1-10: Dry run isolation + fresh recalculation at submit ---
    def test_repro5_dry_run_isolation_and_submit_qty_consistency(self):
        with tempfile.TemporaryDirectory() as tmp:
            paper_dir = Path(tmp)
            now_utc = datetime(2025, 1, 15, 14, 31, tzinfo=timezone.utc)
            broker = FakeBroker(equity=40000.0, cash=40000.0)
            broker.quotes = {"SPY": {"bid": 99.9, "ask": 100.0, "mid": 100.0, "timestamp_utc": now_utc}}
            store = ExecutionStateStore(paper_dir / "paper_state.sqlite")
            store.save_plan("p1", "2025-01-14", "2025-01-15", {"SPY": 1.0})

            dry = execute_open_window("p1", broker, paper_dir, submit=False, now_utc=now_utc)
            self.assertEqual(dry["orders"][0]["qty"], 398)
            self.assertEqual(store.all_orders(), [])

            # Quote doubles to $200 before actual submit -> both broker AND SQLite must record ~199 shares!
            broker.quotes["SPY"] = {"bid": 199.9, "ask": 200.0, "mid": 200.0, "timestamp_utc": now_utc}
            res = execute_open_window("p1", broker, paper_dir, submit=True, now_utc=now_utc)
            self.assertEqual(res["status"], "SUBMITTED")
            self.assertEqual(broker.submitted_calls[0]["qty"], 199)
            db_ord = store.get_order("p1-SPY-buy")
            self.assertEqual(db_ord["qty"], 199)
            self.assertEqual(db_ord["filled_qty"], 199)

    # --- P0-04 account binding, P0-07 rebalance calendar, P0-08 freshness, P0-09 crash, & full E2E ---
    def test_account_binding_and_reconcile_bars_dividends_splits_and_missing_prices(self):
        with tempfile.TemporaryDirectory() as tmp:
            paper_dir = Path(tmp)
            broker = FakeBroker(account_id="acct-A", equity=10000.0, cash=10000.0)
            store = ExecutionStateStore(paper_dir / "paper_state.sqlite")
            store.ensure_binding("acct-A", "us_etf_rotation")
            with self.assertRaisesRegex(RuntimeError, "bound to account"):
                execute_open_window(None, FakeBroker(account_id="acct-B"), paper_dir)

            # Reconcile with bars carrying ex-dividend and 2:1 split + initial position
            bars = demo()
            d_div = bars.filter((pl.col("symbol") == "SPY") & (pl.col("cash_dividend") > 0))["date"][0]
            broker.positions = {
                "SPY": {"qty": 50, "current_price": 100.0, "market_value": 5000.0, "unrealized_pl": 0.0}
            }
            broker.quotes = {
                "SPY": {"bid": 99.9, "ask": 100.1, "mid": 100.0, "timestamp_utc": datetime.now(timezone.utc)}
            }
            snap1 = reconcile_close(
                broker,
                paper_dir,
                bars=bars,
                initial_cash=5000.0,
                initial_positions={"SPY": 50},
                as_of_date=d_div,
            )
            # Dividend $0.50 * 50 = $25 receivable accrued (not in cash since pay_date is unset)
            self.assertAlmostEqual(snap1["shadow_dividend_accrued"], 25.0)
            self.assertAlmostEqual(snap1["shadow_dividend_receivable"], 25.0)
            self.assertEqual(snap1["valuation_source"], "eod_bars")
            # Idempotent re-run does not double-count dividend
            snap2 = reconcile_close(broker, paper_dir, bars=bars, as_of_date=d_div)
            self.assertAlmostEqual(snap2["shadow_dividend_accrued"], 25.0)
            # Unmatched target -> target_weights_json is None (UNKNOWN in dashboard)
            self.assertIsNone(snap2["target_weights_json"])

            # Missing mark prices trigger explicit warning and WARN_VALUATION audit
            store.upsert_planned_order(
                client_order_id="m-XYZ-buy",
                plan_id="pm",
                signal_date=d_div.isoformat(),
                exec_date=d_div.isoformat(),
                symbol="XYZ",
                side="buy",
                qty=10,
                limit_price=50.0,
                ref_price=50.0,
            )
            store.update_order_status("m-XYZ-buy", status="FILLED", filled_qty=10, filled_avg_price=50.0)
            snap_warn = reconcile_close(broker, paper_dir, bars=bars, as_of_date=d_div)
            self.assertIn("missing_mark_prices:XYZ", snap_warn["valuation_warnings"])

    def test_p0_07_rebalance_calendar_matches_backtest_and_p0_08_freshness(self):
        bars = demo()
        first_35 = bars["date"].unique().sort().head(35).to_list()
        sub = bars.filter(pl.col("date").is_in(first_35))
        costs = Costs(**{"initial_cash": 100000, "commission": 0.0, "minimum_fee": 0.0, "sell_tax": 0.0, "slippage": 0.001, "lot_size": 1, "price_decimals": 2, "benchmark": "SPY"})
        cfg = RotationConfig(momentum_window=10, ma_window=10, top_k=2, rebalance_days=5)
        _, _, decs = run_stateful_backtest(sub, costs, cfg)
        bt_reb_dates = set(decs.filter(pl.col("rebalance"))["date"].to_list())

        with tempfile.TemporaryDirectory() as tmp:
            paper_dir = Path(tmp)
            broker = FakeBroker()
            plan_reb_dates = set()
            for idx in range(len(first_35)):
                hist_slice = sub.filter(pl.col("date") <= first_35[idx])
                d = first_35[idx]
                res = plan_after_close(
                    hist_slice,
                    cfg,
                    broker,
                    paper_dir,
                    signal_date=d,
                    rebalance_anchor_date=first_35[0],
                    now_utc=datetime(d.year, d.month, d.day, 21, 5, tzinfo=timezone.utc),
                )
                if res["is_rebalance"]:
                    plan_reb_dates.add(d)
            self.assertEqual(plan_reb_dates, bt_reb_dates)

            # P0-08: Stale bars fail when signal_date=None
            with self.assertRaisesRegex(RuntimeError, "stale market data"):
                plan_after_close(
                    sub,
                    cfg,
                    broker,
                    Path(tmp) / "s",
                    now_utc=datetime(2025, 2, 1, 21, 5, tzinfo=timezone.utc),
                )
            # P0-08: Missing whole ETF from universe fails
            with self.assertRaisesRegex(RuntimeError, "incomplete universe"):
                plan_after_close(
                    sub,
                    cfg,
                    broker,
                    Path(tmp) / "m",
                    universe_symbols={"SPY", "QQQ", "MISSING_ETF"},
                    now_utc=datetime(first_35[-1].year, first_35[-1].month, first_35[-1].day, 21, 5, tzinfo=timezone.utc),
                )

    def test_p0_09_crash_recovery_submitting_state_and_full_offline_e2e(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paper_dir = root / "paper"
            wfo_dir = root / "wfo"
            # Deterministic 30-day uptrend panel so top_k=2 targets both SPY and QQQ
            raw_days = [date(2025, 1, 2) + timedelta(days=i) for i in range(45) if (date(2025, 1, 2) + timedelta(days=i)).weekday() < 5][:30]
            rows = []
            for sym, role, drift in [("SPY", "risk", 0.004), ("QQQ", "risk", 0.005), ("SHY", "defensive", 0.001)]:
                px = 100.0
                adj = 1.0
                for idx, d in enumerate(raw_days):
                    div = 0.50 if (sym == "SPY" and idx == len(raw_days) - 2) else 0.0
                    if div > 0.0:
                        adj *= px / (px - div)
                    px = round(px * (1.0 + drift), 2)
                    rows.append((d, sym, False, False, False, px, px, px * adj, None, None, adj, div, 1.0, role, "us"))
            bars = validate(
                pl.DataFrame(
                    rows,
                    schema={
                        "date": pl.Date, "symbol": pl.String, "suspended": pl.Boolean, "is_st": pl.Boolean,
                        "delisted": pl.Boolean, "open": pl.Float64, "close": pl.Float64, "hfq_close": pl.Float64,
                        "upper": pl.Float64, "lower": pl.Float64, "adj_factor": pl.Float64, "cash_dividend": pl.Float64,
                        "split_ratio": pl.Float64, "role": pl.String, "category": pl.String,
                    },
                    orient="row",
                ),
                price_decimals=2,
                require_dense=False,
            )
            sig_d = raw_days[-1]
            close_utc = datetime(sig_d.year, sig_d.month, sig_d.day, 21, 15, tzinfo=timezone.utc)
            broker = FakeBroker(equity=100000.0, cash=100000.0)
            cfg = RotationConfig(momentum_window=10, ma_window=10, top_k=2, rebalance_days=1)

            # 1) Plan after close
            plan = plan_after_close(bars, cfg, broker, paper_dir, now_utc=close_utc)
            self.assertEqual(plan["status"], "PLANNED")
            self.assertEqual(len(plan["target_weights"]), 2)
            exec_d = date.fromisoformat(plan["exec_date"])
            open_utc = datetime(exec_d.year, exec_d.month, exec_d.day, 14, 31, tzinfo=timezone.utc)
            broker.quotes = {
                s: {"bid": 99.9, "ask": 100.1, "mid": 100.0, "timestamp_utc": open_utc}
                for s in ("SPY", "QQQ", "SHY")
            }

            # 2) Dry run at open
            dry = execute_open_window(None, broker, paper_dir, submit=False, now_utc=open_utc)
            self.assertEqual(dry["status"], "DRY_RUN")
            self.assertEqual(len(broker.submitted_calls), 0)

            # 3a) Simulate crash right after writing SUBMITTING before broker RPC -> reconcile detects UNKNOWN and halts
            store_crash = ExecutionStateStore(root / "crash_sub" / "paper_state.sqlite")
            store_crash.save_plan("p_c", sig_d.isoformat(), exec_d.isoformat(), {"SPY": 1.0})
            store_crash.prepare_order_for_submit(
                client_order_id="p_c-SPY-buy",
                plan_id="p_c",
                signal_date=sig_d.isoformat(),
                exec_date=exec_d.isoformat(),
                symbol="SPY",
                side="buy",
                qty=100,
                limit_price=100.0,
                ref_price=100.0,
            )
            halted_sub = execute_open_window(None, FakeBroker(), root / "crash_sub", submit=True, now_utc=open_utc)
            self.assertEqual(halted_sub["status"], "HALTED_UNRESOLVED")

            # 3b) Crash simulation during live E2E: timeout AFTER broker accepts first buy -> UNKNOWN -> halts 2nd buy
            first_sym = sorted(plan["target_weights"])[0]
            broker.fail_on_submit_cid = f"{plan['plan_id']}-{first_sym}-buy"
            halted = execute_open_window(None, broker, paper_dir, submit=True, now_utc=open_utc)
            self.assertEqual(halted["status"], "HALTED_UNKNOWN_BUY")
            self.assertEqual(len(broker.submitted_calls), 1)

            # 4) Restart recovery reconciles first_sym via client_order_id and finishes 2nd buy cleanly
            broker.fail_on_submit_cid = None
            resumed = execute_open_window(None, broker, paper_dir, submit=True, now_utc=open_utc)
            self.assertEqual(resumed["status"], "SUBMITTED")
            cids_sent = [c["cid"] for c in broker.submitted_calls]
            self.assertEqual(len(cids_sent), 2)
            self.assertEqual(len(cids_sent), len(set(cids_sent)))

            # 5) Reconcile at close with bars & load into dashboard
            reconcile_close(broker, paper_dir, bars=bars, as_of_date=exec_d)
            dash = load_dashboard_data(wfo_dir, paper_dir, None, now_utc=open_utc)
            self.assertIsNotNone(dash["latest_paper"])
            self.assertTrue(dash["target_known"])
            self.assertFalse(dash["execution_alert"])
            self.assertEqual(dash["unresolved_orders_count"], 0)
            self.assertEqual(dash["paper_orders"].height, 2)
            self.assertGreater(len(dash["positions_comparison"]), 0)

    def test_deploy_config_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "deploy.yaml"
            cfg = PaperDeployConfig(
                universe_symbols=("SPY", "QQQ"),
                rotation=RotationConfig(momentum_window=60, top_k=2),
                approved=False,
            )
            save_deploy_config(cfg, p)
            loaded = load_deploy_config(p)
            self.assertEqual(loaded.config_hash(), cfg.config_hash())
            self.assertFalse(loaded.approved)


if __name__ == "__main__":
    import polars as pl  # noqa: F401
    unittest.main()
