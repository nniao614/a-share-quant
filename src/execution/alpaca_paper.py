"""Alpaca Paper-only two-stage ETF execution engine with crash recovery."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Protocol
from zoneinfo import ZoneInfo

import polars as pl

from src.execution.shadow_ledger import (
    append_snapshot_parquet,
    export_orders_parquet,
    rebuild_shadow_state,
)
from src.execution.state_store import ExecutionStateStore, utc_now_iso
from src.factors.us_etf_strategy import RotationConfig, decide_weights, validate_roles

NY_TZ = ZoneInfo("America/New_York")
TAIPEI_TZ = ZoneInfo("Asia/Taipei")
PAPER_BASE_URL = "https://paper-api.alpaca.markets"


@dataclass(frozen=True)
class PaperRiskConfig:
    budget_cap: float = 100000.0
    max_order_notional: float = 100000.0
    max_daily_turnover: float = 2.0
    limit_collar: float = 0.005
    max_quote_age_sec: int = 300
    sell_timeout_sec: int = 60
    buy_timeout_sec: int = 60


class BrokerAdapter(Protocol):
    def get_account(self) -> dict[str, Any]: ...
    def get_positions(self) -> dict[str, dict[str, Any]]: ...
    def get_latest_quotes(self, symbols: list[str]) -> dict[str, dict[str, Any]]: ...
    def get_order_by_client_id(self, client_order_id: str) -> dict[str, Any] | None: ...
    def submit_limit_order(
        self,
        *,
        symbol: str,
        side: str,
        qty: int,
        limit_price: float,
        client_order_id: str,
        tif: str = "day",
    ) -> dict[str, Any]: ...
    def get_calendar(self, start: date, end: date) -> list[dict[str, Any]]: ...


def enforce_paper_environment() -> None:
    """Hard guardrail preventing accidental live-account connections."""
    paper_flag = os.environ.get("ALPACA_PAPER", "").strip().lower()
    if paper_flag != "true":
        raise RuntimeError(
            "ALPACA_PAPER must be explicitly set to 'true'; live trading is forbidden"
        )
    for var in ("ALPACA_BASE_URL", "APCA_API_BASE_URL"):
        val = os.environ.get(var, "").strip().rstrip("/")
        if val and val != PAPER_BASE_URL:
            raise RuntimeError(
                f"{var}={val} is forbidden; only {PAPER_BASE_URL} is allowed"
            )


class AlpacaPaperBroker:
    """Concrete Alpaca Paper Trading adapter (lazy-imports alpaca-py)."""

    def __init__(self) -> None:
        enforce_paper_environment()
        api_key = os.environ.get("ALPACA_API_KEY", "").strip()
        secret_key = os.environ.get("ALPACA_SECRET_KEY", "").strip()
        if not api_key or not secret_key:
            raise RuntimeError("ALPACA_API_KEY and ALPACA_SECRET_KEY are required")

        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.trading.client import TradingClient

        # Hardcoded paper=True regardless of any external config.
        self._trading = TradingClient(api_key, secret_key, paper=True)
        self._data = StockHistoricalDataClient(api_key, secret_key)

    def get_account(self) -> dict[str, Any]:
        acct = self._trading.get_account()
        return {
            "cash": float(acct.cash),
            "non_marginable_buying_power": float(
                getattr(acct, "non_marginable_buying_power", acct.cash)
            ),
            "equity": float(acct.equity),
            "shorting_enabled": bool(getattr(acct, "shorting_enabled", False)),
            "status": str(acct.status),
        }

    def get_positions(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for pos in self._trading.get_all_positions():
            out[str(pos.symbol)] = {
                "qty": int(float(pos.qty)),
                "avg_entry_price": float(pos.avg_entry_price),
                "current_price": float(pos.current_price),
                "market_value": float(pos.market_value),
                "unrealized_pl": float(pos.unrealized_pl),
            }
        return out

    def get_latest_quotes(self, symbols: list[str]) -> dict[str, dict[str, Any]]:
        from alpaca.data.requests import StockLatestQuoteRequest

        quotes = self._data.get_stock_latest_quote(
            StockLatestQuoteRequest(symbol_or_symbols=symbols)
        )
        out: dict[str, dict[str, Any]] = {}
        for sym in symbols:
            q = quotes[sym]
            bid = float(q.bid_price)
            ask = float(q.ask_price)
            mid = (bid + ask) / 2.0 if bid > 0 and ask > 0 else max(bid, ask)
            ts = q.timestamp
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            out[sym] = {
                "bid": bid,
                "ask": ask,
                "mid": mid,
                "timestamp_utc": ts.astimezone(timezone.utc),
            }
        return out

    def get_order_by_client_id(self, client_order_id: str) -> dict[str, Any] | None:
        try:
            o = self._trading.get_order_by_client_id(client_order_id)
        except Exception:
            return None
        return _normalize_alpaca_order(o)

    def submit_limit_order(
        self,
        *,
        symbol: str,
        side: str,
        qty: int,
        limit_price: float,
        client_order_id: str,
        tif: str = "day",
    ) -> dict[str, Any]:
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import LimitOrderRequest

        order_side = OrderSide.BUY if side.lower() == "buy" else OrderSide.SELL
        order_tif = TimeInForce.DAY if tif.lower() == "day" else TimeInForce.DAY
        req = LimitOrderRequest(
            symbol=symbol,
            qty=qty,
            side=order_side,
            time_in_force=order_tif,
            limit_price=round(limit_price, 2),
            client_order_id=client_order_id,
        )
        o = self._trading.submit_order(req)
        return _normalize_alpaca_order(o)

    def get_calendar(self, start: date, end: date) -> list[dict[str, Any]]:
        from alpaca.trading.requests import GetCalendarRequest

        cal = self._trading.get_calendar(GetCalendarRequest(start=start, end=end))
        return [
            {
                "date": c.date,
                "open": str(c.open),
                "close": str(c.close),
            }
            for c in cal
        ]


def _normalize_alpaca_order(o: Any) -> dict[str, Any]:
    raw_status = str(getattr(o.status, "value", o.status)).lower()
    mapping = {
        "filled": "FILLED",
        "partially_filled": "PARTIAL",
        "canceled": "CANCELED",
        "cancelled": "CANCELED",
        "expired": "CANCELED",
        "rejected": "REJECTED",
        "new": "SUBMITTED",
        "accepted": "SUBMITTED",
        "pending_new": "SUBMITTED",
        "accepted_for_bidding": "SUBMITTED",
    }
    return {
        "broker_order_id": str(o.id),
        "client_order_id": str(o.client_order_id),
        "status": mapping.get(raw_status, "SUBMITTED"),
        "filled_qty": int(float(o.filled_qty or 0)),
        "filled_avg_price": (
            float(o.filled_avg_price) if o.filled_avg_price is not None else None
        ),
    }


def _append_audit(runs_path: Path, event: dict[str, Any]) -> None:
    runs_path.parent.mkdir(parents=True, exist_ok=True)
    record = {"timestamp_utc": utc_now_iso(), **event}
    with runs_path.open("a", encoding="utf8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def ny_today() -> date:
    return datetime.now(NY_TZ).date()


def format_taipei(ts_utc: str | datetime) -> str:
    dt = (
        datetime.fromisoformat(ts_utc)
        if isinstance(ts_utc, str)
        else ts_utc
    )
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(TAIPEI_TZ).strftime("%Y-%m-%d %H:%M:%S CST")


def plan_after_close(
    bars: pl.DataFrame,
    cfg: RotationConfig,
    broker: BrokerAdapter,
    paper_dir: Path,
    *,
    signal_date: date | None = None,
    exec_date: date | None = None,
) -> dict[str, Any]:
    """Generate and persist T-close plan using actual broker holdings."""
    enforce_paper_environment()
    store = ExecutionStateStore(paper_dir / "paper_state.sqlite")
    runs_path = paper_dir / "runs.jsonl"

    sorted_bars = bars.sort("date", "symbol")
    dates = sorted_bars["date"].unique().sort().to_list()
    if not dates:
        raise ValueError("bars is empty")
    sig_d = signal_date or dates[-1]
    if dates[-1] < sig_d:
        raise RuntimeError(
            f"stale market data: latest bar {dates[-1]} < required {sig_d}"
        )

    day_df = sorted_bars.filter(pl.col("date") == sig_d)
    expected_syms = set(sorted_bars["symbol"].unique().to_list())
    actual_syms = set(day_df["symbol"].unique().to_list())
    if actual_syms != expected_syms:
        raise RuntimeError(
            f"incomplete daily bars on {sig_d}: missing {sorted(expected_syms - actual_syms)}"
        )

    r_set, d_set = validate_roles(sorted_bars)
    history_df = sorted_bars.filter(pl.col("date") <= sig_d)
    dated_history: dict[str, list[tuple[date, float]]] = {}
    for row in history_df.select("date", "symbol", "hfq_close").iter_rows(named=True):
        dated_history.setdefault(row["symbol"], []).append(
            (row["date"], float(row["hfq_close"]))
        )

    day_rows = {row["symbol"]: row for row in day_df.iter_rows(named=True)}
    positions = broker.get_positions()
    held_symbols = {s for s, p in positions.items() if int(p["qty"]) > 0}

    weights, _ = decide_weights(
        day_rows,
        dated_history,
        held_symbols,
        cfg,
        risk_symbols=r_set,
        defensive_symbols=d_set,
    )
    if sum(weights.values()) > 1.0 + 1e-6:
        raise ValueError("target weight sum exceeds 1.0")

    if exec_date is None:
        cal = broker.get_calendar(sig_d, date.fromordinal(sig_d.toordinal() + 10))
        next_days = [c["date"] for c in cal if c["date"] > sig_d]
        if not next_days:
            raise RuntimeError(f"cannot determine next trading day after {sig_d}")
        ex_d = next_days[0]
    else:
        ex_d = exec_date

    plan_id = f"us-etf-{sig_d.isoformat()}"
    store.save_plan(plan_id, sig_d.isoformat(), ex_d.isoformat(), weights)
    _append_audit(
        runs_path,
        {
            "stage": "plan_after_close",
            "status": "OK",
            "plan_id": plan_id,
            "signal_date": sig_d.isoformat(),
            "exec_date": ex_d.isoformat(),
            "target_weights": weights,
        },
    )
    return {
        "plan_id": plan_id,
        "signal_date": sig_d.isoformat(),
        "exec_date": ex_d.isoformat(),
        "target_weights": weights,
    }


def _reconcile_unresolved(
    store: ExecutionStateStore, broker: BrokerAdapter
) -> list[dict[str, Any]]:
    still_unresolved: list[dict[str, Any]] = []
    for order in store.unresolved_orders():
        cid = order["client_order_id"]
        remote = broker.get_order_by_client_id(cid)
        if remote is None:
            still_unresolved.append(order)
            continue
        store.update_order_status(
            cid,
            status=remote["status"],
            broker_order_id=remote["broker_order_id"],
            filled_qty=remote["filled_qty"],
            filled_avg_price=remote["filled_avg_price"],
        )
        if remote["status"] in ("SUBMITTED", "PARTIAL", "UNKNOWN"):
            still_unresolved.append(store.get_order(cid) or order)
    return still_unresolved


def _submit_and_poll(
    store: ExecutionStateStore,
    broker: BrokerAdapter,
    *,
    client_order_id: str,
    symbol: str,
    side: str,
    qty: int,
    limit_price: float,
    timeout_sec: int,
    poll_interval_sec: float = 1.0,
) -> dict[str, Any]:
    existing = store.get_order(client_order_id)
    assert existing is not None
    if existing["status"] in ("FILLED", "CANCELED", "REJECTED"):
        return existing
    if existing["status"] in ("SUBMITTED", "PARTIAL", "UNKNOWN"):
        raise RuntimeError(f"refusing duplicate submit for {client_order_id}")

    try:
        resp = broker.submit_limit_order(
            symbol=symbol,
            side=side,
            qty=qty,
            limit_price=limit_price,
            client_order_id=client_order_id,
        )
        store.update_order_status(
            client_order_id,
            status=resp["status"],
            broker_order_id=resp["broker_order_id"],
            filled_qty=resp["filled_qty"],
            filled_avg_price=resp["filled_avg_price"],
            submitted_at_utc=utc_now_iso(),
        )
    except Exception as exc:
        # Network/timeout errors leave order outcome uncertain -> UNKNOWN, never auto-resubmit!
        store.update_order_status(
            client_order_id,
            status="UNKNOWN",
            submitted_at_utc=utc_now_iso(),
            error=str(exc),
        )
        return store.get_order(client_order_id) or existing

    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        cur = store.get_order(client_order_id)
        if cur and cur["status"] in ("FILLED", "CANCELED", "REJECTED"):
            return cur
        time.sleep(min(poll_interval_sec, max(0.0, deadline - time.monotonic())))
        remote = broker.get_order_by_client_id(client_order_id)
        if remote is not None:
            store.update_order_status(
                client_order_id,
                status=remote["status"],
                broker_order_id=remote["broker_order_id"],
                filled_qty=remote["filled_qty"],
                filled_avg_price=remote["filled_avg_price"],
            )
            if remote["status"] in ("FILLED", "CANCELED", "REJECTED"):
                return store.get_order(client_order_id) or cur

    cur = store.get_order(client_order_id)
    if cur and cur["status"] in ("SUBMITTED", "PARTIAL"):
        store.update_order_status(
            client_order_id,
            status="UNKNOWN",
            error="poll timeout waiting for fill",
        )
    return store.get_order(client_order_id) or existing


def execute_open_window(
    plan_id: str,
    broker: BrokerAdapter,
    paper_dir: Path,
    *,
    submit: bool = False,
    risk: PaperRiskConfig = PaperRiskConfig(),
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Execute a saved plan in two stages (sells first, then buys within confirmed cash)."""
    enforce_paper_environment()
    store = ExecutionStateStore(paper_dir / "paper_state.sqlite")
    runs_path = paper_dir / "runs.jsonl"
    lock_owner = f"pid-{os.getpid()}-{utc_now_iso()}"
    if not store.acquire_lock("execute_open_window", lock_owner):
        raise RuntimeError("concurrent execution lock active; aborting")

    try:
        unresolved = _reconcile_unresolved(store, broker)
        if unresolved:
            _append_audit(
                runs_path,
                {
                    "stage": "execute_open_window",
                    "status": "HALTED_UNRESOLVED",
                    "plan_id": plan_id,
                    "unresolved": [u["client_order_id"] for u in unresolved],
                },
            )
            return {
                "status": "HALTED_UNRESOLVED",
                "unresolved": unresolved,
                "orders": [],
            }

        plan = store.get_plan(plan_id)
        if plan is None:
            raise ValueError(f"plan not found: {plan_id}")
        target_weights: dict[str, float] = {
            k: float(v) for k, v in plan["target_weights"].items()
        }
        if sum(target_weights.values()) > 1.0 + 1e-6:
            raise ValueError("target weight sum exceeds 1.0")

        account = broker.get_account()
        positions = broker.get_positions()
        symbols = sorted(set(target_weights.keys()) | set(positions.keys()))
        if not symbols:
            _append_audit(
                runs_path,
                {
                    "stage": "execute_open_window",
                    "status": "NOOP",
                    "plan_id": plan_id,
                },
            )
            return {"status": "NOOP", "orders": []}

        quotes = broker.get_latest_quotes(symbols)
        ref_now = now_utc or datetime.now(timezone.utc)
        for sym in symbols:
            q = quotes.get(sym)
            if q is None or q["mid"] <= 0:
                raise RuntimeError(f"missing or invalid quote for {sym}")
            age = (ref_now - q["timestamp_utc"]).total_seconds()
            if age > risk.max_quote_age_sec:
                raise RuntimeError(f"stale quote for {sym}: {age:.1f}s old")

        account_equity = float(account["equity"])
        if account_equity <= 0:
            raise RuntimeError("non-positive account equity")
        deploy_equity = min(account_equity, risk.budget_cap)

        # Stage 1: Compute and execute SELLS first (integer shares, no shorting).
        sell_legs: list[tuple[str, int, float, float]] = []
        for sym in sorted(positions):
            cur_qty = int(positions[sym]["qty"])
            if cur_qty <= 0:
                continue
            w = target_weights.get(sym, 0.0)
            q = quotes[sym]
            target_qty = int((deploy_equity * w) // q["mid"]) if w > 0 else 0
            sell_qty = cur_qty - target_qty
            if sell_qty > 0:
                notional = sell_qty * q["mid"]
                if notional > risk.max_order_notional:
                    raise RuntimeError(
                        f"sell notional {notional:.2f} exceeds cap {risk.max_order_notional:.2f}"
                    )
                bid = q["bid"] if q["bid"] > 0 else q["mid"]
                limit_px = round(bid * (1.0 - risk.limit_collar), 2)
                sell_legs.append((sym, sell_qty, limit_px, q["mid"]))

        total_turnover_notional = sum(qty * mid for _, qty, _, mid in sell_legs)
        results: list[dict[str, Any]] = []

        for sym, sell_qty, limit_px, ref_px in sell_legs:
            cid = f"{plan_id}-{sym}-sell"
            store.upsert_planned_order(
                client_order_id=cid,
                plan_id=plan_id,
                signal_date=plan["signal_date"],
                exec_date=plan["exec_date"],
                symbol=sym,
                side="sell",
                qty=sell_qty,
                limit_price=limit_px,
                ref_price=ref_px,
            )
            if submit:
                res = _submit_and_poll(
                    store,
                    broker,
                    client_order_id=cid,
                    symbol=sym,
                    side="sell",
                    qty=sell_qty,
                    limit_price=limit_px,
                    timeout_sec=risk.sell_timeout_sec,
                )
                results.append(res)
                if res["status"] == "UNKNOWN":
                    export_orders_parquet(store, paper_dir / "orders.parquet")
                    _append_audit(
                        runs_path,
                        {
                            "stage": "execute_open_window",
                            "status": "HALTED_UNKNOWN_SELL",
                            "plan_id": plan_id,
                            "client_order_id": cid,
                        },
                    )
                    return {"status": "HALTED_UNKNOWN_SELL", "orders": results}
            else:
                results.append(store.get_order(cid) or {})

        # Stage 2: Re-read confirmed broker cash (never shadow dividends, no margin).
        if submit:
            account = broker.get_account()
            positions = broker.get_positions()
        confirmed_cash = min(
            float(account["cash"]),
            float(account["non_marginable_buying_power"]),
            risk.budget_cap,
        )
        if not submit:
            # In dry-run, estimate freed cash from planned sells without mutating broker state.
            confirmed_cash += sum(qty * limit_px for _, qty, limit_px, _ in sell_legs)

        remaining_cash = max(0.0, confirmed_cash)
        buy_legs: list[tuple[str, int, float, float]] = []
        for sym in sorted(target_weights):
            w = target_weights[sym]
            if w <= 0:
                continue
            q = quotes[sym]
            cur_qty = int(positions.get(sym, {}).get("qty", 0))
            ask = q["ask"] if q["ask"] > 0 else q["mid"]
            limit_px = round(ask * (1.0 + risk.limit_collar), 2)
            target_qty = int((deploy_equity * w) // limit_px)
            buy_qty = target_qty - cur_qty
            if buy_qty <= 0:
                continue
            max_by_cash = int(remaining_cash // limit_px)
            buy_qty = min(buy_qty, max_by_cash)
            if buy_qty <= 0:
                continue
            notional = buy_qty * limit_px
            if notional > risk.max_order_notional:
                raise RuntimeError(
                    f"buy notional {notional:.2f} exceeds cap {risk.max_order_notional:.2f}"
                )
            remaining_cash -= notional
            total_turnover_notional += notional
            buy_legs.append((sym, buy_qty, limit_px, q["mid"]))

        if total_turnover_notional / account_equity > risk.max_daily_turnover + 1e-6:
            raise RuntimeError(
                f"daily turnover {(total_turnover_notional / account_equity):.2f} exceeds cap {risk.max_daily_turnover}"
            )

        for sym, buy_qty, limit_px, ref_px in buy_legs:
            cid = f"{plan_id}-{sym}-buy"
            store.upsert_planned_order(
                client_order_id=cid,
                plan_id=plan_id,
                signal_date=plan["signal_date"],
                exec_date=plan["exec_date"],
                symbol=sym,
                side="buy",
                qty=buy_qty,
                limit_price=limit_px,
                ref_price=ref_px,
            )
            if submit:
                res = _submit_and_poll(
                    store,
                    broker,
                    client_order_id=cid,
                    symbol=sym,
                    side="buy",
                    qty=buy_qty,
                    limit_price=limit_px,
                    timeout_sec=risk.buy_timeout_sec,
                )
                results.append(res)
            else:
                results.append(store.get_order(cid) or {})

        export_orders_parquet(store, paper_dir / "orders.parquet")
        status_out = "SUBMITTED" if submit else "DRY_RUN"
        _append_audit(
            runs_path,
            {
                "stage": "execute_open_window",
                "status": status_out,
                "plan_id": plan_id,
                "submit": submit,
                "order_count": len(results),
            },
        )
        return {"status": status_out, "orders": results}
    finally:
        store.release_lock("execute_open_window", lock_owner)


def reconcile_close(
    broker: BrokerAdapter,
    paper_dir: Path,
    *,
    initial_cash: float = 100000.0,
    as_of_date: date | None = None,
    corporate_actions: list[dict[str, Any]] | None = None,
    plan_id: str | None = None,
) -> dict[str, Any]:
    """Reconcile open orders, record corporate actions, and persist separated paper/shadow snapshots."""
    enforce_paper_environment()
    store = ExecutionStateStore(paper_dir / "paper_state.sqlite")
    runs_path = paper_dir / "runs.jsonl"
    d_str = (as_of_date or ny_today()).isoformat()

    unresolved = _reconcile_unresolved(store, broker)
    for ca in corporate_actions or []:
        store.record_corporate_action(
            str(ca["symbol"]),
            str(ca["ex_date"]),
            cash_dividend=float(ca.get("cash_dividend", 0.0)),
            split_ratio=float(ca.get("split_ratio", 1.0)),
        )

    account = broker.get_account()
    positions = broker.get_positions()
    symbols = sorted(set(positions.keys()) | {"SPY"})
    quotes = broker.get_latest_quotes(symbols)
    mark_prices = {s: float(q["mid"]) for s, q in quotes.items()}
    for s, p in positions.items():
        if s not in mark_prices or mark_prices[s] <= 0:
            mark_prices[s] = float(p["current_price"])

    shadow = rebuild_shadow_state(
        store,
        initial_cash=initial_cash,
        mark_prices=mark_prices,
        as_of_date=d_str,
    )
    plan = store.get_plan(plan_id) if plan_id else None
    target_weights = plan["target_weights"] if plan else {}

    snap = {
        "date": d_str,
        "paper_cash": float(account["cash"]),
        "paper_equity": float(account["equity"]),
        "shadow_cash": shadow["shadow_cash"],
        "shadow_dividend_accrued": shadow["shadow_dividend_accrued"],
        "shadow_equity": shadow["shadow_equity"],
        "benchmark_close": float(mark_prices.get("SPY", 0.0)),
        "positions_json": json.dumps(positions, sort_keys=True),
        "target_weights_json": json.dumps(target_weights, sort_keys=True),
        "recorded_at_utc": utc_now_iso(),
    }
    append_snapshot_parquet(paper_dir / "snapshots.parquet", snap)
    export_orders_parquet(store, paper_dir / "orders.parquet")
    _append_audit(
        runs_path,
        {
            "stage": "reconcile_close",
            "status": "OK" if not unresolved else "WARN_UNRESOLVED",
            "date": d_str,
            "paper_equity": snap["paper_equity"],
            "shadow_equity": snap["shadow_equity"],
        },
    )
    return snap
