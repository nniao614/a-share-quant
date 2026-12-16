"""Independent Shadow Ledger reconciling time-filtered paper fills and corporate actions."""

from __future__ import annotations

import os
import uuid
from decimal import Decimal
from pathlib import Path
from typing import Any

import polars as pl

from src.backtest_event.engine import money
from src.execution.state_store import ExecutionStateStore

SNAPSHOT_SCHEMA = {
    "date": pl.String,
    "paper_cash": pl.Float64,
    "paper_equity": pl.Float64,
    "shadow_cash": pl.Float64,
    "shadow_dividend_accrued": pl.Float64,
    "shadow_dividend_receivable": pl.Float64,
    "shadow_equity": pl.Float64,
    "benchmark_close": pl.Float64,
    "positions_json": pl.String,
    "target_weights_json": pl.String,
    "target_plan_id": pl.String,
    "valuation_source": pl.String,
    "valuation_warnings": pl.String,
    "recorded_at_utc": pl.String,
}


def _atomic_write_parquet(df: pl.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.{uuid.uuid4().hex}.tmp")
    df.write_parquet(tmp_path)
    os.replace(tmp_path, out_path)


def rebuild_shadow_state(
    store: ExecutionStateStore,
    *,
    initial_cash: float,
    mark_prices: dict[str, float],
    as_of_date: str,
    as_of_utc: str | None = None,
    initial_positions: dict[str, int] | None = None,
    strict_prices: bool = False,
) -> dict[str, Any]:
    """Reconstruct shadow cash, receivables, positions, and equity strictly up to as_of_date/utc."""
    cash = money(Decimal(str(initial_cash)))
    dividend_accrued = Decimal("0.00")
    dividend_receivable = Decimal("0.00")
    dividend_paid = Decimal("0.00")
    positions: dict[str, int] = {
        str(s): int(q) for s, q in (initial_positions or {}).items() if int(q) > 0
    }
    warnings: list[str] = []

    events: list[tuple[str, int, str, str, dict[str, Any]]] = []
    for fill in store.list_fills(as_of_date=as_of_date, as_of_utc=as_of_utc):
        events.append(
            (
                str(fill["exec_date"]),
                1,
                str(fill["filled_at_utc"]),
                str(fill["fill_id"]),
                fill,
            )
        )
    for ca in store.list_corporate_actions():
        if str(ca["ex_date"]) <= as_of_date:
            events.append((str(ca["ex_date"]), 0, "", str(ca["symbol"]), ca))

    events.sort(key=lambda item: (item[0], item[1], item[2], item[3]))

    for ev_date, kind, _, _, payload in events:
        if kind == 0:
            sym = str(payload["symbol"])
            qty = positions.get(sym, 0)
            if qty <= 0:
                continue
            div = Decimal(str(payload["cash_dividend"]))
            split = Decimal(str(payload["split_ratio"]))
            pay_date = payload.get("pay_date")
            if div > 0:
                div_cash = money(Decimal(qty) * div)
                dividend_accrued += div_cash
                if pay_date is not None and str(pay_date) <= as_of_date:
                    cash += div_cash
                    dividend_paid += div_cash
                else:
                    dividend_receivable += div_cash
            if split != 1:
                new_qty_dec = Decimal(qty) * split
                new_qty = int(new_qty_dec)
                frac = new_qty_dec - new_qty
                if frac > 0:
                    if sym in mark_prices and mark_prices[sym] > 0:
                        cash += money(frac * Decimal(str(mark_prices[sym])))
                    else:
                        warnings.append(f"missing_split_cash_in_lieu_price:{sym}:{ev_date}")
                if new_qty > 0:
                    positions[sym] = new_qty
                else:
                    positions.pop(sym, None)
        else:
            sym = str(payload["symbol"])
            qty = int(payload["qty"])
            px = Decimal(str(payload["price"]))
            gross = money(Decimal(qty) * px)
            if str(payload["side"]).lower() == "buy":
                cash -= gross
                positions[sym] = positions.get(sym, 0) + qty
            else:
                cash += gross
                rem = positions.get(sym, 0) - qty
                if rem > 0:
                    positions[sym] = rem
                else:
                    positions.pop(sym, None)

    missing_price_symbols: list[str] = []
    market_value = Decimal("0.00")
    for sym, qty in sorted(positions.items()):
        if qty <= 0:
            continue
        px = mark_prices.get(sym)
        if px is None or px <= 0:
            missing_price_symbols.append(sym)
            continue
        market_value += Decimal(qty) * Decimal(str(px))

    if missing_price_symbols:
        warnings.append(f"missing_mark_prices:{','.join(missing_price_symbols)}")
        if strict_prices:
            raise ValueError(
                f"missing mark prices for shadow positions on {as_of_date}: {missing_price_symbols}"
            )

    shadow_equity = money(cash + dividend_receivable + market_value)
    return {
        "shadow_cash": float(cash),
        "shadow_dividend_accrued": float(money(dividend_accrued)),
        "shadow_dividend_receivable": float(money(dividend_receivable)),
        "shadow_dividend_paid": float(money(dividend_paid)),
        "shadow_market_value": float(money(market_value)),
        "shadow_equity": float(shadow_equity),
        "shadow_positions": dict(positions),
        "missing_price_symbols": missing_price_symbols,
        "warnings": warnings,
    }


def export_orders_parquet(store: ExecutionStateStore, out_path: Path) -> pl.DataFrame:
    rows = store.all_orders()
    schema = {
        "client_order_id": pl.String,
        "plan_id": pl.String,
        "signal_date": pl.String,
        "exec_date": pl.String,
        "symbol": pl.String,
        "side": pl.String,
        "qty": pl.Int64,
        "limit_price": pl.Float64,
        "ref_price": pl.Float64,
        "status": pl.String,
        "broker_order_id": pl.String,
        "filled_qty": pl.Int64,
        "filled_avg_price": pl.Float64,
        "slippage_bps": pl.Float64,
        "submitted_at_utc": pl.String,
        "updated_at_utc": pl.String,
        "error": pl.String,
    }
    formatted = []
    for r in rows:
        slip_bps = None
        if r["filled_avg_price"] is not None and r["ref_price"]:
            sign = 1.0 if str(r["side"]).lower() == "buy" else -1.0
            slip_bps = round(
                sign * (float(r["filled_avg_price"]) / float(r["ref_price"]) - 1.0) * 10000.0,
                2,
            )
        formatted.append(
            (
                r["client_order_id"],
                r["plan_id"],
                r["signal_date"],
                r["exec_date"],
                r["symbol"],
                r["side"],
                int(r["qty"]),
                float(r["limit_price"]),
                float(r["ref_price"]),
                r["status"],
                r["broker_order_id"],
                int(r["filled_qty"] or 0),
                float(r["filled_avg_price"]) if r["filled_avg_price"] is not None else None,
                slip_bps,
                r["submitted_at_utc"],
                r["updated_at_utc"],
                r["error"] or "",
            )
        )
    df = pl.DataFrame(formatted, schema=schema, orient="row")
    _atomic_write_parquet(df, out_path)
    return df


def append_snapshot_parquet(
    snapshots_path: Path, row: dict[str, Any]
) -> pl.DataFrame:
    normalized = {
        "date": str(row["date"]),
        "paper_cash": float(row["paper_cash"]),
        "paper_equity": float(row["paper_equity"]),
        "shadow_cash": float(row["shadow_cash"]),
        "shadow_dividend_accrued": float(row["shadow_dividend_accrued"]),
        "shadow_dividend_receivable": float(row.get("shadow_dividend_receivable", 0.0)),
        "shadow_equity": float(row["shadow_equity"]),
        "benchmark_close": float(row.get("benchmark_close", 0.0)),
        "positions_json": str(row["positions_json"]),
        "target_weights_json": (
            str(row["target_weights_json"])
            if row.get("target_weights_json") is not None
            else None
        ),
        "target_plan_id": row.get("target_plan_id"),
        "valuation_source": str(row.get("valuation_source", "broker_quote_fallback")),
        "valuation_warnings": str(row.get("valuation_warnings", "")),
        "recorded_at_utc": str(row["recorded_at_utc"]),
    }
    new_df = pl.DataFrame([normalized], schema=SNAPSHOT_SCHEMA, orient="row")
    if snapshots_path.exists():
        old_df = pl.read_parquet(snapshots_path).filter(pl.col("date") != normalized["date"])
        for col, dtype in SNAPSHOT_SCHEMA.items():
            if col not in old_df.columns:
                default_val: Any = 0.0 if dtype == pl.Float64 else ("" if col == "valuation_warnings" else None)
                old_df = old_df.with_columns(pl.lit(default_val).cast(dtype).alias(col))
        old_df = old_df.select(list(SNAPSHOT_SCHEMA.keys()))
        df = pl.concat([old_df, new_df]).sort("date")
    else:
        df = new_df
    _atomic_write_parquet(df, snapshots_path)
    return df
