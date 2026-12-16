"""Alpaca Paper-only two-stage ETF execution engine with strict risk and crash guardrails."""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, time as dt_time, timedelta, timezone
from pathlib import Path
from typing import Any, Protocol
from zoneinfo import ZoneInfo

import polars as pl
import yaml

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

TERMINAL_ORDER_STATUSES = ("FILLED", "CANCELED", "REJECTED")
UNRESOLVED_ORDER_STATUSES = (
    "SUBMITTING",
    "SUBMITTED",
    "PARTIAL",
    "CANCEL_PENDING",
    "UNKNOWN",
)


class BrokerQueryError(RuntimeError):
    """Raised when broker query fails (network/5xx/timeout) and must not imply not-found."""


@dataclass(frozen=True)
class PaperRiskConfig:
    budget_cap: float = 100000.0
    max_order_notional: float = 100000.0
    max_daily_turnover: float = 2.0
    limit_collar: float = 0.005
    max_quote_age_sec: int = 300
    sell_timeout_sec: int = 60
    buy_timeout_sec: int = 60
    open_window_minutes: int = 90
    enforce_market_window: bool = True


@dataclass(frozen=True)
class PaperDeployConfig:
    strategy_id: str = "us_etf_rotation"
    strategy_version: str = "v1"
    universe_symbols: tuple[str, ...] = (
        "SPY",
        "QQQ",
        "IWM",
        "EFA",
        "GLD",
        "TLT",
        "IEF",
        "SHY",
    )
    rotation: RotationConfig = field(default_factory=RotationConfig)
    risk: PaperRiskConfig = field(default_factory=PaperRiskConfig)
    retry_rejected: bool = True
    rebalance_anchor_date: str | None = None
    approved: bool = False

    def config_hash(self) -> str:
        payload = {
            "strategy_id": self.strategy_id,
            "strategy_version": self.strategy_version,
            "universe_symbols": list(self.universe_symbols),
            "rotation": asdict(self.rotation),
            "risk": asdict(self.risk),
            "retry_rejected": self.retry_rejected,
            "rebalance_anchor_date": self.rebalance_anchor_date,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf8")
        return hashlib.sha256(raw).hexdigest()[:16]


def save_deploy_config(cfg: PaperDeployConfig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "strategy_id": cfg.strategy_id,
        "strategy_version": cfg.strategy_version,
        "universe_symbols": list(cfg.universe_symbols),
        "rotation": asdict(cfg.rotation),
        "risk": asdict(cfg.risk),
        "retry_rejected": cfg.retry_rejected,
        "rebalance_anchor_date": cfg.rebalance_anchor_date,
        "approved": cfg.approved,
        "config_hash": cfg.config_hash(),
    }
    if path.suffix.lower() in (".yaml", ".yml"):
        path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf8")
    else:
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf8")


def load_deploy_config(path: Path) -> PaperDeployConfig:
    text = path.read_text(encoding="utf8")
    raw = yaml.safe_load(text) if path.suffix.lower() in (".yaml", ".yml") else json.loads(text)
    rot_raw = dict(raw.get("rotation", {}))
    risk_raw = dict(raw.get("risk", {}))
    return PaperDeployConfig(
        strategy_id=str(raw.get("strategy_id", "us_etf_rotation")),
        strategy_version=str(raw.get("strategy_version", "v1")),
        universe_symbols=tuple(str(s) for s in raw.get("universe_symbols", ())),
        rotation=RotationConfig(**rot_raw),
        risk=PaperRiskConfig(**risk_raw),
        retry_rejected=bool(raw.get("retry_rejected", True)),
        rebalance_anchor_date=raw.get("rebalance_anchor_date"),
        approved=bool(raw.get("approved", False)),
    )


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
        acct_id = getattr(acct, "id", None) or getattr(acct, "account_number", "alpaca-paper")
        return {
            "account_id": str(acct_id),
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
        except Exception as exc:
            status_code = getattr(exc, "status_code", None)
            msg = str(exc).lower()
            if status_code == 404 or "404" in msg or "order not found" in msg:
                return None
            raise BrokerQueryError(f"query failed for {client_order_id}: {exc}") from exc
        return _normalize_alpaca_order(o)

    def get_open_orders(self) -> list[dict[str, Any]]:
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest

        orders = self._trading.get_orders(
            GetOrdersRequest(status=QueryOrderStatus.OPEN)
        )
        return [_normalize_alpaca_order(o) for o in orders]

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
        "pending_cancel": "CANCEL_PENDING",
        "pending_replace": "SUBMITTED",
        "new": "SUBMITTED",
        "accepted": "SUBMITTED",
        "pending_new": "SUBMITTED",
        "accepted_for_bidding": "SUBMITTED",
        "done_for_day": "PARTIAL",
    }
    filled_at = getattr(o, "filled_at", None)
    filled_at_iso: str | None = None
    if filled_at is not None:
        if isinstance(filled_at, datetime):
            dt = filled_at if filled_at.tzinfo else filled_at.replace(tzinfo=timezone.utc)
            filled_at_iso = dt.astimezone(timezone.utc).isoformat()
        else:
            filled_at_iso = str(filled_at)
    return {
        "broker_order_id": str(o.id),
        "client_order_id": str(o.client_order_id),
        "symbol": str(getattr(o, "symbol", "")),
        "status": mapping.get(raw_status, "SUBMITTED"),
        "filled_qty": int(float(o.filled_qty or 0)),
        "filled_avg_price": (
            float(o.filled_avg_price) if o.filled_avg_price is not None else None
        ),
        "filled_at_utc": filled_at_iso,
    }


def _append_audit(runs_path: Path, event: dict[str, Any]) -> None:
    runs_path.parent.mkdir(parents=True, exist_ok=True)
    record = {"timestamp_utc": utc_now_iso(), **event}
    with runs_path.open("a", encoding="utf8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def ny_today(now_utc: datetime | None = None) -> date:
    ref = now_utc or datetime.now(timezone.utc)
    return ref.astimezone(NY_TZ).date()


def format_taipei(ts_utc: str | datetime) -> str:
    dt = datetime.fromisoformat(ts_utc) if isinstance(ts_utc, str) else ts_utc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(TAIPEI_TZ).strftime("%Y-%m-%d %H:%M:%S CST")


def _parse_ny_session_dt(session_date: date, hm_str: str) -> datetime:
    parts = [int(x) for x in str(hm_str).strip().split(":")[:2]]
    hh = parts[0]
    mm = parts[1] if len(parts) > 1 else 0
    return datetime.combine(session_date, dt_time(hh, mm), tzinfo=NY_TZ)


def _rotation_hash(cfg: RotationConfig, universe_symbols: set[str] | list[str]) -> str:
    payload = {"rotation": asdict(cfg), "universe": sorted(universe_symbols)}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf8")
    ).hexdigest()[:16]


def _fill_exec_date(remote: dict[str, Any], fallback_exec_date: str) -> str:
    ts = remote.get("filled_at_utc")
    if ts:
        dt = datetime.fromisoformat(str(ts))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(NY_TZ).date().isoformat()
    return fallback_exec_date


def _reconcile_unresolved(
    store: ExecutionStateStore,
    broker: BrokerAdapter,
    *,
    managed_symbols: set[str] | None = None,
) -> list[dict[str, Any]]:
    still_unresolved: list[dict[str, Any]] = []
    seen_cids: set[str] = set()
    for order in store.unresolved_orders():
        cid = str(order["client_order_id"])
        seen_cids.add(cid)
        try:
            remote = broker.get_order_by_client_id(cid)
        except Exception as exc:
            store.update_order_status(
                cid,
                status="UNKNOWN",
                error=f"broker query failed during reconciliation: {exc}",
            )
            still_unresolved.append(store.get_order(cid) or order)
            continue

        if remote is None:
            store.update_order_status(
                cid,
                status="UNKNOWN",
                error="not found at broker during reconciliation",
            )
            still_unresolved.append(store.get_order(cid) or order)
            continue

        store.update_order_status(
            cid,
            status=remote["status"],
            broker_order_id=remote["broker_order_id"],
            filled_qty=remote["filled_qty"],
            filled_avg_price=remote["filled_avg_price"],
            filled_at_utc=remote.get("filled_at_utc"),
            fill_exec_date=_fill_exec_date(remote, str(order["exec_date"])),
        )
        if remote["status"] not in TERMINAL_ORDER_STATUSES:
            still_unresolved.append(store.get_order(cid) or order)

    # Check broker open orders for any untracked active order on managed symbols
    if hasattr(broker, "get_open_orders"):
        try:
            open_orders = broker.get_open_orders()  # type: ignore[attr-defined]
        except Exception as exc:
            still_unresolved.append(
                {
                    "client_order_id": "__broker_open_orders_query__",
                    "status": "UNKNOWN",
                    "error": str(exc),
                }
            )
            open_orders = []
        for oo in open_orders:
            oo_sym = str(oo.get("symbol", ""))
            oo_cid = str(oo.get("client_order_id", ""))
            if managed_symbols is not None and oo_sym and oo_sym not in managed_symbols:
                continue
            if oo_cid and oo_cid not in seen_cids:
                existing = store.get_order(oo_cid)
                if existing is None or existing["status"] in TERMINAL_ORDER_STATUSES:
                    still_unresolved.append(
                        {
                            "client_order_id": oo_cid,
                            "symbol": oo_sym,
                            "status": oo.get("status", "SUBMITTED"),
                            "error": "untracked open order present at broker",
                        }
                    )
    return still_unresolved


def _latest_completed_session(
    broker: BrokerAdapter, ref_now: datetime
) -> date:
    ny_now = ref_now.astimezone(NY_TZ)
    cal = broker.get_calendar(
        ny_now.date() - timedelta(days=14), ny_now.date() + timedelta(days=1)
    )
    completed = []
    for entry in cal:
        c_date = entry["date"]
        if c_date < ny_now.date():
            completed.append(c_date)
        elif c_date == ny_now.date():
            close_dt = _parse_ny_session_dt(c_date, entry.get("close", "16:00"))
            if ny_now >= close_dt:
                completed.append(c_date)
    if not completed:
        raise RuntimeError(f"cannot determine latest completed US session as of {ny_now}")
    return max(completed)


def _check_managed_positions(
    positions: dict[str, dict[str, Any]],
    managed_symbols: set[str],
    runs_path: Path,
    *,
    stage: str,
    plan_id: str | None = None,
) -> dict[str, dict[str, Any]]:
    unknown = sorted(
        sym
        for sym, pos in positions.items()
        if int(pos.get("qty", 0)) != 0 and sym not in managed_symbols
    )
    if unknown:
        _append_audit(
            runs_path,
            {
                "stage": stage,
                "status": "HALTED_UNKNOWN_POSITIONS",
                "plan_id": plan_id,
                "unknown_positions": unknown,
            },
        )
        return {"unknown": unknown}
    return {}


def plan_after_close(
    bars: pl.DataFrame,
    cfg: RotationConfig,
    broker: BrokerAdapter,
    paper_dir: Path,
    *,
    signal_date: date | None = None,
    exec_date: date | None = None,
    universe_symbols: set[str] | list[str] | tuple[str, ...] | None = None,
    strategy_id: str = "us_etf_rotation",
    config_hash: str | None = None,
    rebalance_anchor_date: date | None = None,
    retry_rejected: bool = False,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Validate market freshness & universe completeness, align rebalance calendar, and persist T-close plan."""
    enforce_paper_environment()
    store = ExecutionStateStore(paper_dir / "paper_state.sqlite")
    runs_path = paper_dir / "runs.jsonl"
    ref_now = now_utc or datetime.now(timezone.utc)

    sorted_bars = bars.sort("date", "symbol")
    if sorted_bars.is_empty():
        raise ValueError("bars is empty")

    bars_syms = set(sorted_bars["symbol"].unique().to_list())
    expected_syms = set(universe_symbols) if universe_symbols else bars_syms
    missing_from_bars = sorted(expected_syms - bars_syms)
    if missing_from_bars:
        _append_audit(
            runs_path,
            {
                "stage": "plan_after_close",
                "status": "HALTED_DATA_INVALID",
                "reason": "missing_universe_symbols",
                "missing": missing_from_bars,
            },
        )
        raise RuntimeError(f"incomplete universe in bars: missing {missing_from_bars}")

    dates = sorted_bars["date"].unique().sort().to_list()
    latest_completed = _latest_completed_session(broker, ref_now)
    if signal_date is None:
        if dates[-1] < latest_completed:
            msg = f"stale market data: latest bar {dates[-1]} < latest completed session {latest_completed}"
            _append_audit(
                runs_path,
                {"stage": "plan_after_close", "status": "HALTED_DATA_INVALID", "reason": msg},
            )
            raise RuntimeError(msg)
        if dates[-1] > latest_completed:
            msg = f"unsettled intraday bar: latest bar {dates[-1]} > latest completed session {latest_completed}"
            _append_audit(
                runs_path,
                {"stage": "plan_after_close", "status": "HALTED_DATA_INVALID", "reason": msg},
            )
            raise RuntimeError(msg)
        sig_d = dates[-1]
    else:
        if signal_date not in dates:
            msg = f"requested signal_date {signal_date} missing from bars"
            _append_audit(
                runs_path,
                {"stage": "plan_after_close", "status": "HALTED_DATA_INVALID", "reason": msg},
            )
            raise RuntimeError(msg)
        if signal_date > latest_completed:
            msg = f"unsettled signal_date {signal_date} > latest completed session {latest_completed}"
            _append_audit(
                runs_path,
                {"stage": "plan_after_close", "status": "HALTED_DATA_INVALID", "reason": msg},
            )
            raise RuntimeError(msg)
        sig_d = signal_date

    day_df = sorted_bars.filter(
        (pl.col("date") == sig_d) & pl.col("symbol").is_in(sorted(expected_syms))
    )
    actual_syms = set(day_df["symbol"].unique().to_list())
    if actual_syms != expected_syms:
        missing = sorted(expected_syms - actual_syms)
        _append_audit(
            runs_path,
            {
                "stage": "plan_after_close",
                "status": "HALTED_DATA_INVALID",
                "reason": "missing_day_rows",
                "signal_date": sig_d.isoformat(),
                "missing": missing,
            },
        )
        raise RuntimeError(f"incomplete daily bars on {sig_d}: missing {missing}")

    bad_rows = day_df.filter(
        pl.col("close").is_null()
        | (pl.col("close") <= 0)
        | pl.col("hfq_close").is_null()
        | (pl.col("hfq_close") <= 0)
    )
    if not bad_rows.is_empty():
        bad_syms = sorted(bad_rows["symbol"].to_list())
        raise RuntimeError(f"invalid close/hfq_close on {sig_d} for {bad_syms}")

    account = broker.get_account()
    acct_id = str(account.get("account_id", "alpaca-paper"))
    positions = broker.get_positions()
    store.ensure_binding(
        acct_id,
        strategy_id,
        managed_symbols=sorted(expected_syms),
        initial_cash=float(account["cash"]),
        initial_positions={s: int(p["qty"]) for s, p in positions.items() if int(p["qty"]) > 0},
        baseline_date=sig_d.isoformat(),
    )

    pos_check = _check_managed_positions(
        positions, expected_syms, runs_path, stage="plan_after_close"
    )
    if pos_check:
        raise RuntimeError(
            f"unmanaged external positions present in account: {pos_check['unknown']}"
        )

    # Compute next trading day strictly > sig_d using broker calendar
    if exec_date is None:
        cal = broker.get_calendar(sig_d, date.fromordinal(sig_d.toordinal() + 14))
        next_days = [c["date"] for c in cal if c["date"] > sig_d]
        if not next_days:
            raise RuntimeError(f"cannot determine next trading day after {sig_d}")
        ex_d = next_days[0]
    else:
        ex_d = exec_date

    # Align rebalance calendar identically to PortfolioLedger (0-based trading-day offset from anchor)
    cfg_digest = config_hash or _rotation_hash(cfg, expected_syms)
    reb_state = store.get_rebalance_state() or {}
    anchor_str = (
        rebalance_anchor_date.isoformat()
        if rebalance_anchor_date is not None
        else reb_state.get("anchor_date") or dates[0].isoformat()
    )
    anchor_d = date.fromisoformat(anchor_str)
    session_count = sum(1 for d in dates if anchor_d <= d <= sig_d)
    if session_count <= 0:
        raise RuntimeError(
            f"signal_date {sig_d} precedes rebalance anchor_date {anchor_d}"
        )
    day_idx = session_count - 1
    is_rebalance = (day_idx % cfg.rebalance_days) == 0

    if not is_rebalance:
        active_weights = {
            k: float(v) for k, v in (reb_state.get("active_target_weights") or {}).items()
        }
        reb_state.update(
            {
                "anchor_date": anchor_str,
                "last_decision_date": sig_d.isoformat(),
                "trading_day_index": day_idx,
                "config_hash": cfg_digest,
            }
        )
        store.save_rebalance_state(reb_state)
        _append_audit(
            runs_path,
            {
                "stage": "plan_after_close",
                "status": "NO_REBALANCE",
                "account_id": acct_id,
                "strategy_id": strategy_id,
                "signal_date": sig_d.isoformat(),
                "exec_date": ex_d.isoformat(),
                "day_idx": day_idx,
                "rebalance_days": cfg.rebalance_days,
                "is_rebalance": False,
                "target_weights": active_weights,
            },
        )
        return {
            "plan_id": None,
            "status": "NO_REBALANCE",
            "signal_date": sig_d.isoformat(),
            "exec_date": ex_d.isoformat(),
            "day_idx": day_idx,
            "is_rebalance": False,
            "target_weights": active_weights,
        }

    scoped_bars = sorted_bars.filter(pl.col("symbol").is_in(sorted(expected_syms)))
    r_set, d_set = validate_roles(scoped_bars)
    history_df = scoped_bars.filter(pl.col("date") <= sig_d)
    dated_history: dict[str, list[tuple[date, float]]] = {}
    for row in history_df.select("date", "symbol", "hfq_close").iter_rows(named=True):
        dated_history.setdefault(row["symbol"], []).append(
            (row["date"], float(row["hfq_close"]))
        )

    day_rows = {row["symbol"]: row for row in day_df.iter_rows(named=True)}
    held_symbols = {
        s for s, p in positions.items() if s in expected_syms and int(p["qty"]) > 0
    }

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

    plan_id = f"{strategy_id}-{sig_d.isoformat()}"
    store.save_plan(
        plan_id,
        sig_d.isoformat(),
        ex_d.isoformat(),
        weights,
        account_id=acct_id,
        strategy_id=strategy_id,
        config_hash=cfg_digest,
        is_rebalance=True,
    )
    store.save_rebalance_state(
        {
            "anchor_date": anchor_str,
            "last_decision_date": sig_d.isoformat(),
            "last_rebalance_date": sig_d.isoformat(),
            "trading_day_index": day_idx,
            "active_target_weights": weights,
            "config_hash": cfg_digest,
            "retry_rejected": retry_rejected,
        }
    )
    _append_audit(
        runs_path,
        {
            "stage": "plan_after_close",
            "status": "OK",
            "account_id": acct_id,
            "strategy_id": strategy_id,
            "plan_id": plan_id,
            "signal_date": sig_d.isoformat(),
            "exec_date": ex_d.isoformat(),
            "day_idx": day_idx,
            "is_rebalance": True,
            "config_hash": cfg_digest,
            "target_weights": weights,
        },
    )
    return {
        "plan_id": plan_id,
        "status": "PLANNED",
        "signal_date": sig_d.isoformat(),
        "exec_date": ex_d.isoformat(),
        "day_idx": day_idx,
        "is_rebalance": True,
        "config_hash": cfg_digest,
        "target_weights": weights,
    }


def _submit_and_poll(
    store: ExecutionStateStore,
    broker: BrokerAdapter,
    *,
    client_order_id: str,
    plan_id: str,
    signal_date: str,
    exec_date: str,
    symbol: str,
    side: str,
    qty: int,
    limit_price: float,
    ref_price: float,
    account_id: str,
    strategy_id: str,
    timeout_sec: int,
    poll_interval_sec: float = 1.0,
) -> dict[str, Any]:
    prepared = store.prepare_order_for_submit(
        client_order_id=client_order_id,
        plan_id=plan_id,
        signal_date=signal_date,
        exec_date=exec_date,
        symbol=symbol,
        side=side,
        qty=qty,
        limit_price=limit_price,
        ref_price=ref_price,
        account_id=account_id,
        strategy_id=strategy_id,
    )
    if prepared["status"] in TERMINAL_ORDER_STATUSES:
        return prepared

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
            filled_at_utc=resp.get("filled_at_utc"),
            fill_exec_date=_fill_exec_date(resp, exec_date),
        )
    except Exception as exc:
        # Leave uncertain outcome as UNKNOWN; never auto-resubmit.
        store.update_order_status(
            client_order_id,
            status="UNKNOWN",
            error=str(exc),
        )
        return store.get_order(client_order_id) or prepared

    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        cur = store.get_order(client_order_id)
        if cur and cur["status"] in TERMINAL_ORDER_STATUSES:
            return cur
        time.sleep(min(poll_interval_sec, max(0.0, deadline - time.monotonic())))
        try:
            remote = broker.get_order_by_client_id(client_order_id)
        except Exception as exc:
            store.update_order_status(
                client_order_id,
                status="UNKNOWN",
                error=f"poll query error: {exc}",
            )
            return store.get_order(client_order_id) or prepared
        if remote is not None:
            store.update_order_status(
                client_order_id,
                status=remote["status"],
                broker_order_id=remote["broker_order_id"],
                filled_qty=remote["filled_qty"],
                filled_avg_price=remote["filled_avg_price"],
                filled_at_utc=remote.get("filled_at_utc"),
                fill_exec_date=_fill_exec_date(remote, exec_date),
            )
            if remote["status"] in TERMINAL_ORDER_STATUSES:
                return store.get_order(client_order_id) or cur

    cur = store.get_order(client_order_id)
    if cur and cur["status"] not in TERMINAL_ORDER_STATUSES:
        store.update_order_status(
            client_order_id,
            status="UNKNOWN",
            error=f"poll timeout waiting for terminal status (last={cur['status']})",
        )
    return store.get_order(client_order_id) or prepared


def _validate_quotes(
    quotes: dict[str, dict[str, Any]],
    symbols: list[str],
    ref_now: datetime,
    max_age_sec: int,
) -> None:
    for sym in symbols:
        q = quotes.get(sym)
        if q is None or float(q.get("mid", 0.0)) <= 0:
            raise RuntimeError(f"missing or invalid quote for {sym}")
        age = (ref_now - q["timestamp_utc"]).total_seconds()
        if age > max_age_sec:
            raise RuntimeError(f"stale quote for {sym}: {age:.1f}s old")


def execute_open_window(
    plan_id: str | None,
    broker: BrokerAdapter,
    paper_dir: Path,
    *,
    submit: bool = False,
    risk: PaperRiskConfig = PaperRiskConfig(),
    now_utc: datetime | None = None,
    strategy_id: str = "us_etf_rotation",
    universe_symbols: set[str] | list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Execute a valid single-day plan with whole-batch risk checks, crash recovery, and UNKNOWN circuit breakers."""
    enforce_paper_environment()
    store = ExecutionStateStore(paper_dir / "paper_state.sqlite")
    runs_path = paper_dir / "runs.jsonl"
    lock_owner = f"pid-{os.getpid()}-{utc_now_iso()}"
    if not store.acquire_lock("execute_open_window", lock_owner):
        raise RuntimeError("concurrent execution lock active; aborting")

    try:
        account = broker.get_account()
        acct_id = str(account.get("account_id", "alpaca-paper"))
        binding = store.ensure_binding(
            acct_id,
            strategy_id,
            managed_symbols=universe_symbols,
        )
        bound_syms = set(binding.get("managed_symbols") or [])

        # Reconcile unresolved/in-flight orders BEFORE touching any plan or order
        unresolved = _reconcile_unresolved(
            store, broker, managed_symbols=bound_syms or None
        )
        if unresolved:
            export_orders_parquet(store, paper_dir / "orders.parquet")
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

        ref_now = now_utc or datetime.now(timezone.utc)
        ny_now = ref_now.astimezone(NY_TZ)
        today_ny = ny_now.date()

        # Market calendar & open-window validation
        cal = broker.get_calendar(today_ny, today_ny)
        today_entries = [c for c in cal if c["date"] == today_ny]
        if not today_entries:
            _append_audit(
                runs_path,
                {
                    "stage": "execute_open_window",
                    "status": "HALTED_MARKET_CLOSED",
                    "date": today_ny.isoformat(),
                    "plan_id": plan_id,
                },
            )
            return {"status": "HALTED_MARKET_CLOSED", "orders": []}

        if risk.enforce_market_window:
            entry = today_entries[0]
            open_dt = _parse_ny_session_dt(today_ny, entry.get("open", "09:30"))
            close_dt = _parse_ny_session_dt(today_ny, entry.get("close", "16:00"))
            window_end = min(
                close_dt, open_dt + timedelta(minutes=risk.open_window_minutes)
            )
            if ny_now < open_dt or ny_now > window_end:
                _append_audit(
                    runs_path,
                    {
                        "stage": "execute_open_window",
                        "status": "HALTED_OUTSIDE_WINDOW",
                        "date": today_ny.isoformat(),
                        "ny_time": ny_now.isoformat(),
                        "window_open": open_dt.isoformat(),
                        "window_end": window_end.isoformat(),
                        "plan_id": plan_id,
                    },
                )
                return {"status": "HALTED_OUTSIDE_WINDOW", "orders": []}

        # Plan lookup and strict validity checks
        if plan_id is None:
            candidates = store.find_plans_by_exec_date(
                today_ny.isoformat(), account_id=acct_id, strategy_id=strategy_id
            )
            if not candidates:
                _append_audit(
                    runs_path,
                    {
                        "stage": "execute_open_window",
                        "status": "NO_PLAN",
                        "exec_date": today_ny.isoformat(),
                    },
                )
                return {"status": "NO_PLAN", "orders": []}
            if len(candidates) > 1:
                _append_audit(
                    runs_path,
                    {
                        "stage": "execute_open_window",
                        "status": "HALTED_PLAN_CONFLICT",
                        "exec_date": today_ny.isoformat(),
                        "candidates": [c["plan_id"] for c in candidates],
                    },
                )
                return {"status": "HALTED_PLAN_CONFLICT", "orders": []}
            plan = candidates[0]
        else:
            plan = store.get_plan(plan_id)
            if plan is None:
                raise ValueError(f"plan not found: {plan_id}")
            if plan.get("account_id") and plan["account_id"] != acct_id:
                raise RuntimeError(
                    f"plan {plan_id} belongs to account '{plan['account_id']}', not '{acct_id}'"
                )
            if plan.get("strategy_id") and plan["strategy_id"] != strategy_id:
                raise RuntimeError(
                    f"plan {plan_id} belongs to strategy '{plan['strategy_id']}', not '{strategy_id}'"
                )

        resolved_plan_id = str(plan["plan_id"])
        if not plan.get("is_rebalance", True):
            _append_audit(
                runs_path,
                {
                    "stage": "execute_open_window",
                    "status": "NO_REBALANCE",
                    "plan_id": resolved_plan_id,
                },
            )
            return {"status": "NO_REBALANCE", "plan_id": resolved_plan_id, "orders": []}

        if plan["status"] == "COMPLETED":
            _append_audit(
                runs_path,
                {
                    "stage": "execute_open_window",
                    "status": "ALREADY_COMPLETED",
                    "plan_id": resolved_plan_id,
                },
            )
            return {
                "status": "ALREADY_COMPLETED",
                "plan_id": resolved_plan_id,
                "orders": [],
            }

        plan_exec_d = date.fromisoformat(str(plan["exec_date"]))
        if plan_exec_d < today_ny:
            store.update_plan_status(resolved_plan_id, "EXPIRED", notes="expired past exec_date")
            _append_audit(
                runs_path,
                {
                    "stage": "execute_open_window",
                    "status": "HALTED_EXPIRED_PLAN",
                    "plan_id": resolved_plan_id,
                    "plan_exec_date": plan["exec_date"],
                    "today_ny": today_ny.isoformat(),
                },
            )
            return {
                "status": "HALTED_EXPIRED_PLAN",
                "plan_id": resolved_plan_id,
                "orders": [],
            }
        if plan_exec_d > today_ny:
            _append_audit(
                runs_path,
                {
                    "stage": "execute_open_window",
                    "status": "HALTED_EARLY_PLAN",
                    "plan_id": resolved_plan_id,
                    "plan_exec_date": plan["exec_date"],
                    "today_ny": today_ny.isoformat(),
                },
            )
            return {
                "status": "HALTED_EARLY_PLAN",
                "plan_id": resolved_plan_id,
                "orders": [],
            }

        target_weights: dict[str, float] = {
            k: float(v) for k, v in plan["target_weights"].items()
        }
        if sum(target_weights.values()) > 1.0 + 1e-6:
            raise ValueError("target weight sum exceeds 1.0")

        positions = broker.get_positions()
        known_order_syms = {str(o["symbol"]) for o in store.all_orders()}
        managed_symbols = (
            set(universe_symbols)
            if universe_symbols
            else (bound_syms or (set(target_weights.keys()) | known_order_syms))
        )
        if not binding.get("managed_symbols") and managed_symbols:
            store.ensure_binding(
                acct_id, strategy_id, managed_symbols=sorted(managed_symbols)
            )

        # P0-04: Never liquidate unknown/external holdings; halt and alert
        pos_check = _check_managed_positions(
            positions,
            managed_symbols,
            runs_path,
            stage="execute_open_window",
            plan_id=resolved_plan_id,
        )
        if pos_check:
            return {
                "status": "HALTED_UNKNOWN_POSITIONS",
                "plan_id": resolved_plan_id,
                "unknown_positions": pos_check["unknown"],
                "orders": [],
            }

        outside_targets = sorted(set(target_weights.keys()) - managed_symbols)
        if outside_targets:
            raise RuntimeError(f"target contains unmanaged symbols: {outside_targets}")

        managed_positions = {
            s: p for s, p in positions.items() if s in managed_symbols and int(p["qty"]) > 0
        }
        symbols = sorted(set(target_weights.keys()) | set(managed_positions.keys()))
        if not symbols:
            store.update_plan_status(resolved_plan_id, "COMPLETED")
            _append_audit(
                runs_path,
                {
                    "stage": "execute_open_window",
                    "status": "NOOP",
                    "plan_id": resolved_plan_id,
                },
            )
            return {"status": "NOOP", "plan_id": resolved_plan_id, "orders": []}

        quotes = broker.get_latest_quotes(symbols)
        _validate_quotes(quotes, symbols, ref_now, risk.max_quote_age_sec)

        account_equity = float(account["equity"])
        if account_equity <= 0:
            raise RuntimeError("non-positive account equity")

        # Stage 0: Whole-batch pre-trade calculation & risk gate BEFORE any sell
        managed_mv = sum(
            int(managed_positions[s]["qty"]) * float(quotes[s]["mid"])
            for s in managed_positions
        )
        # Budget usable by this strategy within account equity and configured budget_cap
        deploy_equity = min(account_equity, risk.budget_cap)

        sell_legs: list[tuple[str, int, float, float]] = []
        est_freed_cash = 0.0
        est_post_sell_mv = managed_mv
        for sym in sorted(managed_positions):
            cur_qty = int(managed_positions[sym]["qty"])
            w = target_weights.get(sym, 0.0)
            q = quotes[sym]
            target_qty = int((deploy_equity * w) // q["mid"]) if w > 0 else 0
            sell_qty = cur_qty - target_qty
            if sell_qty > 0:
                bid = q["bid"] if q["bid"] > 0 else q["mid"]
                limit_px = round(bid * (1.0 - risk.limit_collar), 2)
                sell_legs.append((sym, sell_qty, limit_px, float(q["mid"])))
                est_freed_cash += sell_qty * limit_px
                est_post_sell_mv -= sell_qty * float(q["mid"])

        # Pre-check estimated buy legs against expected available cash and budget cap
        base_cash = min(
            float(account["cash"]),
            float(account["non_marginable_buying_power"]),
        )
        budget_headroom = max(0.0, risk.budget_cap - est_post_sell_mv)
        est_remaining_cash = max(0.0, min(base_cash + est_freed_cash, budget_headroom))

        est_buy_legs: list[tuple[str, int, float, float]] = []
        for sym in sorted(target_weights):
            w = target_weights[sym]
            if w <= 0:
                continue
            q = quotes[sym]
            cur_qty = int(managed_positions.get(sym, {}).get("qty", 0))
            ask = q["ask"] if q["ask"] > 0 else q["mid"]
            limit_px = round(ask * (1.0 + risk.limit_collar), 2)
            target_qty = int((deploy_equity * w) // limit_px)
            buy_qty = min(target_qty - cur_qty, int(est_remaining_cash // limit_px))
            if buy_qty > 0:
                est_remaining_cash -= buy_qty * limit_px
                est_buy_legs.append((sym, buy_qty, limit_px, float(q["mid"])))

        # Validate per-order notional & cumulative daily turnover BEFORE submitting anything
        prior_daily_notional = store.daily_executed_notional(
            today_ny.isoformat(), account_id=acct_id, strategy_id=strategy_id
        )
        est_sell_notional = sum(qty * ref_px for _, qty, _, ref_px in sell_legs)
        est_buy_notional = sum(qty * limit_px for _, qty, limit_px, _ in est_buy_legs)
        for sym, qty, _, ref_px in sell_legs:
            if qty * ref_px > risk.max_order_notional:
                raise RuntimeError(
                    f"pre-trade sell notional {qty * ref_px:.2f} for {sym} exceeds cap {risk.max_order_notional:.2f}"
                )
        for sym, qty, limit_px, _ in est_buy_legs:
            if qty * limit_px > risk.max_order_notional:
                raise RuntimeError(
                    f"pre-trade buy notional {qty * limit_px:.2f} for {sym} exceeds cap {risk.max_order_notional:.2f}"
                )
        est_cum_turnover = (
            prior_daily_notional + est_sell_notional + est_buy_notional
        ) / deploy_equity
        if est_cum_turnover > risk.max_daily_turnover + 1e-6:
            _append_audit(
                runs_path,
                {
                    "stage": "execute_open_window",
                    "status": "HALTED_RISK_LIMIT",
                    "plan_id": resolved_plan_id,
                    "est_daily_turnover": round(est_cum_turnover, 4),
                    "cap": risk.max_daily_turnover,
                },
            )
            raise RuntimeError(
                f"pre-trade daily turnover {est_cum_turnover:.2f} exceeds cap {risk.max_daily_turnover}"
            )

        # Dry run never mutates SQLite `orders` table
        if not submit:
            previews = [
                {
                    "client_order_id": f"{resolved_plan_id}-{sym}-sell",
                    "plan_id": resolved_plan_id,
                    "symbol": sym,
                    "side": "sell",
                    "qty": qty,
                    "limit_price": limit_px,
                    "ref_price": ref_px,
                    "status": "DRY_RUN_PREVIEW",
                }
                for sym, qty, limit_px, ref_px in sell_legs
            ] + [
                {
                    "client_order_id": f"{resolved_plan_id}-{sym}-buy",
                    "plan_id": resolved_plan_id,
                    "symbol": sym,
                    "side": "buy",
                    "qty": qty,
                    "limit_price": limit_px,
                    "ref_price": ref_px,
                    "status": "DRY_RUN_PREVIEW",
                }
                for sym, qty, limit_px, ref_px in est_buy_legs
            ]
            store.save_dry_run_previews(resolved_plan_id, plan["exec_date"], previews)
            _append_audit(
                runs_path,
                {
                    "stage": "execute_open_window",
                    "status": "DRY_RUN",
                    "plan_id": resolved_plan_id,
                    "submit": False,
                    "order_count": len(previews),
                },
            )
            return {
                "status": "DRY_RUN",
                "plan_id": resolved_plan_id,
                "orders": previews,
            }

        # Stage 1 (Live Paper): Execute SELLS first
        store.update_plan_status(resolved_plan_id, "EXECUTING")
        results: list[dict[str, Any]] = []
        had_non_filled_terminal = False

        for sym, sell_qty, limit_px, ref_px in sell_legs:
            cid = f"{resolved_plan_id}-{sym}-sell"
            res = _submit_and_poll(
                store,
                broker,
                client_order_id=cid,
                plan_id=resolved_plan_id,
                signal_date=plan["signal_date"],
                exec_date=plan["exec_date"],
                symbol=sym,
                side="sell",
                qty=sell_qty,
                limit_price=limit_px,
                ref_price=ref_px,
                account_id=acct_id,
                strategy_id=strategy_id,
                timeout_sec=risk.sell_timeout_sec,
            )
            results.append(res)
            if res["status"] not in TERMINAL_ORDER_STATUSES:
                export_orders_parquet(store, paper_dir / "orders.parquet")
                _append_audit(
                    runs_path,
                    {
                        "stage": "execute_open_window",
                        "status": "HALTED_UNKNOWN_SELL",
                        "plan_id": resolved_plan_id,
                        "client_order_id": cid,
                        "order_status": res["status"],
                    },
                )
                return {
                    "status": "HALTED_UNKNOWN_SELL",
                    "plan_id": resolved_plan_id,
                    "orders": results,
                }
            if res["status"] in ("CANCELED", "REJECTED"):
                had_non_filled_terminal = True

        # Stage 2 (Live Paper): Re-fetch account, positions, and fresh quotes before BUYS
        account = broker.get_account()
        positions = broker.get_positions()
        pos_check2 = _check_managed_positions(
            positions,
            managed_symbols,
            runs_path,
            stage="execute_open_window",
            plan_id=resolved_plan_id,
        )
        if pos_check2:
            return {
                "status": "HALTED_UNKNOWN_POSITIONS",
                "plan_id": resolved_plan_id,
                "unknown_positions": pos_check2["unknown"],
                "orders": results,
            }

        buy_symbols = sorted(s for s, w in target_weights.items() if w > 0)
        if buy_symbols:
            quotes = broker.get_latest_quotes(buy_symbols)
            _validate_quotes(quotes, buy_symbols, ref_now, risk.max_quote_age_sec)

        account_equity = float(account["equity"])
        deploy_equity = min(account_equity, risk.budget_cap)
        current_managed_mv = sum(
            int(positions[s]["qty"]) * float(quotes[s]["mid"])
            for s in positions
            if s in managed_symbols and int(positions[s]["qty"]) > 0 and s in quotes
        )
        # Include any non-buy held managed positions valued from broker current_price
        for s, p in positions.items():
            if s in managed_symbols and int(p["qty"]) > 0 and s not in quotes:
                current_managed_mv += float(p.get("market_value", 0.0))

        confirmed_cash = min(
            float(account["cash"]),
            float(account["non_marginable_buying_power"]),
            max(0.0, risk.budget_cap - current_managed_mv),
        )
        remaining_cash = max(0.0, confirmed_cash)

        buy_legs: list[tuple[str, int, float, float]] = []
        for sym in buy_symbols:
            w = target_weights[sym]
            q = quotes[sym]
            cur_qty = int(positions.get(sym, {}).get("qty", 0))
            ask = q["ask"] if q["ask"] > 0 else q["mid"]
            limit_px = round(ask * (1.0 + risk.limit_collar), 2)
            target_qty = int((deploy_equity * w) // limit_px)
            buy_qty = min(target_qty - cur_qty, int(remaining_cash // limit_px))
            if buy_qty <= 0:
                continue
            notional = buy_qty * limit_px
            if notional > risk.max_order_notional:
                raise RuntimeError(
                    f"buy notional {notional:.2f} exceeds cap {risk.max_order_notional:.2f}"
                )
            remaining_cash -= notional
            buy_legs.append((sym, buy_qty, limit_px, float(q["mid"])))

        # Re-check cumulative daily turnover after stage-1 sells
        prior_after_sells = store.daily_executed_notional(
            today_ny.isoformat(), account_id=acct_id, strategy_id=strategy_id
        )
        stage2_buy_notional = sum(qty * limit_px for _, qty, limit_px, _ in buy_legs)
        if (prior_after_sells + stage2_buy_notional) / deploy_equity > risk.max_daily_turnover + 1e-6:
            export_orders_parquet(store, paper_dir / "orders.parquet")
            _append_audit(
                runs_path,
                {
                    "stage": "execute_open_window",
                    "status": "HALTED_RISK_LIMIT",
                    "plan_id": resolved_plan_id,
                    "daily_turnover": round((prior_after_sells + stage2_buy_notional) / deploy_equity, 4),
                    "cap": risk.max_daily_turnover,
                },
            )
            raise RuntimeError(
                f"post-sell daily turnover {(prior_after_sells + stage2_buy_notional) / deploy_equity:.2f} exceeds cap {risk.max_daily_turnover}"
            )

        for sym, buy_qty, limit_px, ref_px in buy_legs:
            cid = f"{resolved_plan_id}-{sym}-buy"
            res = _submit_and_poll(
                store,
                broker,
                client_order_id=cid,
                plan_id=resolved_plan_id,
                signal_date=plan["signal_date"],
                exec_date=plan["exec_date"],
                symbol=sym,
                side="buy",
                qty=buy_qty,
                limit_price=limit_px,
                ref_price=ref_px,
                account_id=acct_id,
                strategy_id=strategy_id,
                timeout_sec=risk.buy_timeout_sec,
            )
            results.append(res)
            if res["status"] not in TERMINAL_ORDER_STATUSES:
                export_orders_parquet(store, paper_dir / "orders.parquet")
                _append_audit(
                    runs_path,
                    {
                        "stage": "execute_open_window",
                        "status": "HALTED_UNKNOWN_BUY",
                        "plan_id": resolved_plan_id,
                        "client_order_id": cid,
                        "order_status": res["status"],
                    },
                )
                return {
                    "status": "HALTED_UNKNOWN_BUY",
                    "plan_id": resolved_plan_id,
                    "orders": results,
                }
            if res["status"] in ("CANCELED", "REJECTED"):
                had_non_filled_terminal = True

        store.update_plan_status(
            resolved_plan_id, "PARTIAL" if had_non_filled_terminal else "COMPLETED"
        )
        export_orders_parquet(store, paper_dir / "orders.parquet")
        _append_audit(
            runs_path,
            {
                "stage": "execute_open_window",
                "status": "SUBMITTED",
                "plan_id": resolved_plan_id,
                "submit": True,
                "order_count": len(results),
            },
        )
        return {
            "status": "SUBMITTED",
            "plan_id": resolved_plan_id,
            "orders": results,
        }
    finally:
        store.release_lock("execute_open_window", lock_owner)


def reconcile_close(
    broker: BrokerAdapter,
    paper_dir: Path,
    *,
    bars: pl.DataFrame | None = None,
    initial_cash: float | None = None,
    initial_positions: dict[str, int] | None = None,
    as_of_date: date | None = None,
    corporate_actions: list[dict[str, Any]] | None = None,
    plan_id: str | None = None,
    strategy_id: str = "us_etf_rotation",
) -> dict[str, Any]:
    """Reconcile orders, ingest bars corporate actions + baseline state, and persist EOD snapshots."""
    enforce_paper_environment()
    store = ExecutionStateStore(paper_dir / "paper_state.sqlite")
    runs_path = paper_dir / "runs.jsonl"
    d_obj = as_of_date or ny_today()
    d_str = d_obj.isoformat()

    account = broker.get_account()
    acct_id = str(account.get("account_id", "alpaca-paper"))
    positions = broker.get_positions()

    binding = store.ensure_binding(
        acct_id,
        strategy_id,
        managed_symbols=list(bars["symbol"].unique().to_list()) if bars is not None else None,
        initial_cash=float(initial_cash) if initial_cash is not None else float(account["cash"]),
        initial_positions=(
            initial_positions
            if initial_positions is not None
            else (
                {s: int(p["qty"]) for s, p in positions.items() if int(p["qty"]) > 0}
                if not store.list_fills()
                else {}
            )
        ),
        baseline_date=d_str,
    )
    eff_init_cash = (
        float(initial_cash)
        if initial_cash is not None
        else float(binding.get("initial_cash", account["cash"]))
    )
    eff_init_positions = (
        initial_positions
        if initial_positions is not None
        else (binding.get("initial_positions") or {})
    )

    bound_syms = set(binding.get("managed_symbols") or [])
    unresolved = _reconcile_unresolved(
        store, broker, managed_symbols=bound_syms or None
    )

    # Extract corporate actions from bars (<= as_of_date) and explicit overrides
    if bars is not None:
        ca_df = bars.filter(
            (pl.col("date") <= d_obj)
            & ((pl.col("cash_dividend") > 0) | (pl.col("split_ratio") != 1.0))
        )
        for r in ca_df.select(
            "symbol", "date", "cash_dividend", "split_ratio"
        ).iter_rows(named=True):
            store.record_corporate_action(
                str(r["symbol"]),
                r["date"].isoformat(),
                cash_dividend=float(r["cash_dividend"]),
                split_ratio=float(r["split_ratio"]),
            )
    for ca in corporate_actions or []:
        store.record_corporate_action(
            str(ca["symbol"]),
            str(ca["ex_date"]),
            cash_dividend=float(ca.get("cash_dividend", 0.0)),
            split_ratio=float(ca.get("split_ratio", 1.0)),
            pay_date=str(ca["pay_date"]) if ca.get("pay_date") else None,
        )

    # Consistent EOD valuation: prefer bars close on as_of_date, fall back to broker quotes
    mark_prices: dict[str, float] = {}
    valuation_source = "broker_quote_fallback"
    if bars is not None:
        bar_day = bars.filter(pl.col("date") == d_obj)
        if not bar_day.is_empty():
            valuation_source = "eod_bars"
            for r in bar_day.select("symbol", "close").iter_rows(named=True):
                if r["close"] is not None and float(r["close"]) > 0:
                    mark_prices[str(r["symbol"])] = float(r["close"])

    needed_syms = sorted(
        set(positions.keys()) | set(eff_init_positions.keys()) | {"SPY"}
    )
    missing_for_quotes = [s for s in needed_syms if s not in mark_prices]
    if missing_for_quotes:
        quotes = broker.get_latest_quotes(missing_for_quotes)
        for s in missing_for_quotes:
            q = quotes.get(s)
            if q and float(q.get("mid", 0.0)) > 0:
                mark_prices[s] = float(q["mid"])
            elif s in positions and float(positions[s].get("current_price", 0.0)) > 0:
                mark_prices[s] = float(positions[s]["current_price"])

    shadow = rebuild_shadow_state(
        store,
        initial_cash=eff_init_cash,
        mark_prices=mark_prices,
        as_of_date=d_str,
        initial_positions=eff_init_positions,
        strict_prices=False,
    )

    plan = (
        store.get_plan(plan_id)
        if plan_id
        else store.latest_effective_plan(
            d_str, account_id=acct_id, strategy_id=strategy_id
        )
    )
    target_plan_id = str(plan["plan_id"]) if plan is not None else None
    target_weights_json = (
        json.dumps(plan["target_weights"], sort_keys=True) if plan is not None else None
    )

    warnings_list = list(shadow.get("warnings") or [])
    if unresolved:
        warnings_list.append(f"unresolved_orders:{len(unresolved)}")
    warnings_str = ";".join(warnings_list)

    snap = {
        "date": d_str,
        "paper_cash": float(account["cash"]),
        "paper_equity": float(account["equity"]),
        "shadow_cash": shadow["shadow_cash"],
        "shadow_dividend_accrued": shadow["shadow_dividend_accrued"],
        "shadow_dividend_receivable": shadow["shadow_dividend_receivable"],
        "shadow_equity": shadow["shadow_equity"],
        "benchmark_close": float(mark_prices.get("SPY", 0.0)),
        "positions_json": json.dumps(positions, sort_keys=True),
        "target_weights_json": target_weights_json,
        "target_plan_id": target_plan_id,
        "valuation_source": valuation_source,
        "valuation_warnings": warnings_str,
        "recorded_at_utc": utc_now_iso(),
    }
    append_snapshot_parquet(paper_dir / "snapshots.parquet", snap)
    export_orders_parquet(store, paper_dir / "orders.parquet")

    audit_status = "OK"
    if unresolved:
        audit_status = "WARN_UNRESOLVED"
    elif shadow["missing_price_symbols"]:
        audit_status = "WARN_VALUATION"

    _append_audit(
        runs_path,
        {
            "stage": "reconcile_close",
            "status": audit_status,
            "account_id": acct_id,
            "strategy_id": strategy_id,
            "date": d_str,
            "target_plan_id": target_plan_id,
            "valuation_source": valuation_source,
            "warnings": warnings_list,
            "paper_equity": snap["paper_equity"],
            "shadow_equity": snap["shadow_equity"],
        },
    )
    return snap
