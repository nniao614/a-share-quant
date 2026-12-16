import os
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from src.execution.alpaca_paper import (
    PaperRiskConfig,
    enforce_paper_environment,
    execute_open_window,
    plan_after_close,
    reconcile_close,
)
from src.execution.shadow_ledger import rebuild_shadow_state
from src.execution.state_store import ExecutionStateStore
from src.factors.us_etf_strategy import RotationConfig
from src.run_us_etf import demo


class FakeBroker:
    def __init__(self, *, equity: float = 100000.0, cash: float = 100000.0) -> None:
        self.equity = equity
        self.cash = cash
        self.positions: dict[str, dict] = {}
        self.quotes: dict[str, dict] = {}
        self.orders_by_cid: dict[str, dict] = {}
        self.submitted_calls: list[dict] = []
        self.fail_on_submit_cid: str | None = None

    def get_account(self) -> dict:
        return {
            "cash": self.cash,
            "non_marginable_buying_power": self.cash,
            "equity": self.equity,
            "shorting_enabled": False,
            "status": "ACTIVE",
        }

    def get_positions(self) -> dict[str, dict]:
        return dict(self.positions)

    def get_latest_quotes(self, symbols: list[str]) -> dict[str, dict]:
        return {s: self.quotes[s] for s in symbols if s in self.quotes}

    def get_order_by_client_id(self, client_order_id: str) -> dict | None:
        return self.orders_by_cid.get(client_order_id)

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
            {"symbol": symbol, "side": side, "qty": qty, "cid": client_order_id}
        )
        if self.fail_on_submit_cid == client_order_id:
            # Simulate broker actually receiving order even though client timed out
            self.orders_by_cid[client_order_id] = {
                "broker_order_id": f"brk-{client_order_id}",
                "client_order_id": client_order_id,
                "status": "FILLED",
                "filled_qty": qty,
                "filled_avg_price": limit_price,
            }
            raise TimeoutError("simulated read timeout")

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
            "status": "FILLED",
            "filled_qty": qty,
            "filled_avg_price": fill_px,
        }
        self.orders_by_cid[client_order_id] = rec
        return rec

    def get_calendar(self, start: date, end: date) -> list[dict]:
        return [
            {"date": start + timedelta(days=i), "open": "09:30", "close": "16:00"}
            for i in range(1, 5)
            if (start + timedelta(days=i)).weekday() < 5
        ]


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

            # Dry run never submits to broker
            dry = execute_open_window("p1", broker, paper_dir, submit=False, now_utc=now_utc)
            self.assertEqual(dry["status"], "DRY_RUN")
            self.assertEqual(len(broker.submitted_calls), 0)

            # Simulate timeout leaving order UNKNOWN
            broker.fail_on_submit_cid = "p1-SPY-buy"
            res = execute_open_window("p1", broker, paper_dir, submit=True, now_utc=now_utc)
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
            # Record an existing prior fill + cash dividend in shadow ledger before rebalance!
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
            # Sell executed first, freeing cash; shadow dividend ($100) NEVER added to broker cash!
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
            self.assertGreater(snap["shadow_equity"], snap["paper_equity"])
            self.assertEqual(shadow["shadow_equity"], snap["shadow_equity"])

    def test_plan_after_close_uses_broker_positions(self):
        with tempfile.TemporaryDirectory() as tmp:
            paper_dir = Path(tmp)
            bars = demo()
            broker = FakeBroker()
            cfg = RotationConfig(momentum_window=10, ma_window=15, top_k=2, rebalance_days=1)
            plan = plan_after_close(bars, cfg, broker, paper_dir)
            self.assertIn("target_weights", plan)
            self.assertLessEqual(sum(plan["target_weights"].values()), 1.0 + 1e-9)
