"""Independent Shadow Ledger reconciling confirmed paper fills + corporate actions."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any

import polars as pl

from src.backtest_event.engine import money
from src.execution.state_store import ExecutionStateStore


def rebuild_shadow_state(
    store: ExecutionStateStore,
    *,
    initial_cash: float,
    mark_prices: dict[str, float],
    as_of_date: str,
) -> dict[str, Any]:
    """Reconstruct shadow cash, positions, accrued dividends, and equity independently of broker buying power."""
    cash = money(Decimal(str(initial_cash)))
    dividend_accrued = Decimal("0.00")
    positions: dict[str, int] = {}

    events: list[tuple[str, int, str, dict[str, Any]]] = []
    for o in store.all_orders():
        if int(o["filled_qty"] or 0) > 0 and o["filled_avg_price"] is not None:
            events.append((str(o["exec_date"]), 1, str(o["client_order_id"]), o))
    for ca in store.list_corporate_actions():
        if str(ca["ex_date"]) <= as_of_date:
            events.append((str(ca["ex_date"]), 0, str(ca["symbol"]), ca))

    events.sort(key=lambda item: (item[0], item[1], item[2]))

    for _, kind, _, payload in events:
        if kind == 0:
            sym = str(payload["symbol"])
            qty = positions.get(sym, 0)
            if qty <= 0:
                continue
            div = Decimal(str(payload["cash_dividend"]))
            split = Decimal(str(payload["split_ratio"]))
            if div > 0:
                div_cash = money(Decimal(qty) * div)
                dividend_accrued += div_cash
                cash += div_cash
            if split != 1:
                new_qty_dec = Decimal(qty) * split
                new_qty = int(new_qty_dec)
                frac = new_qty_dec - new_qty
                if frac > 0 and sym in mark_prices:
                    cash += money(frac * Decimal(str(mark_prices[sym])))
                if new_qty > 0:
                    positions[sym] = new_qty
                else:
                    positions.pop(sym, None)
        else:
            sym = str(payload["symbol"])
            qty = int(payload["filled_qty"])
            px = Decimal(str(payload["filled_avg_price"]))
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

    market_value = sum(
        Decimal(qty) * Decimal(str(mark_prices.get(sym, 0.0)))
        for sym, qty in positions.items()
        if qty > 0
    )
    shadow_equity = money(cash + market_value)
    return {
        "shadow_cash": float(cash),
        "shadow_dividend_accrued": float(money(dividend_accrued)),
        "shadow_market_value": float(money(market_value)),
        "shadow_equity": float(shadow_equity),
        "shadow_positions": dict(positions),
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
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out_path)
    return df


def append_snapshot_parquet(
    snapshots_path: Path, row: dict[str, Any]
) -> pl.DataFrame:
    schema = {
        "date": pl.String,
        "paper_cash": pl.Float64,
        "paper_equity": pl.Float64,
        "shadow_cash": pl.Float64,
        "shadow_dividend_accrued": pl.Float64,
        "shadow_equity": pl.Float64,
        "benchmark_close": pl.Float64,
        "positions_json": pl.String,
        "target_weights_json": pl.String,
        "recorded_at_utc": pl.String,
    }
    new_df = pl.DataFrame([row], schema=schema, orient="row")
    if snapshots_path.exists():
        old_df = pl.read_parquet(snapshots_path).filter(pl.col("date") != row["date"])
        df = pl.concat([old_df, new_df]).sort("date")
    else:
        df = new_df
    snapshots_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(snapshots_path)
    return df
