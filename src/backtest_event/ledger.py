"""Stateful daily event-driven ledger shared by US ETF backtests and continuous WFO."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Any

import polars as pl

from src.backtest_event.engine import Costs, _max_affordable_lots, money
from src.data_pipeline.bars import validate
from src.factors.us_etf_strategy import RotationConfig, decide_weights, validate_roles


class PortfolioLedger:
    """Day-by-day execution and decision ledger: open auction -> MTM -> close decision."""

    def __init__(
        self,
        costs: Costs,
        *,
        retry_rejected: bool = False,
        day_offset: int = 0,
        risk_symbols: set[str] | None = None,
        defensive_symbols: set[str] | None = None,
    ) -> None:
        self.costs = costs
        self.retry_rejected = retry_rejected
        self.day_idx = day_offset
        self.risk_symbols = risk_symbols
        self.defensive_symbols = defensive_symbols

        self.cash = money(costs.initial_cash)
        self.positions: dict[str, int] = {}
        self.rebalance = False
        self.pending_weights: dict[str, float] = {}
        self.retries: dict[str, tuple[float, bool]] = {}
        self.previous_factor: dict[str, float] = {}
        self.last_close: dict[str, Decimal] = {}
        self.dated_history: dict[str, list[tuple[date, float]]] = {}

        self.equity_rows: list[tuple[date, float, float]] = []
        self.order_rows: list[tuple[Any, ...]] = []
        self.decision_rows: list[tuple[Any, ...]] = []

    @property
    def held_symbols(self) -> set[str]:
        return {s for s, qty in self.positions.items() if qty > 0}

    def warm_history(self, d: date, rows: dict[str, dict[str, Any]]) -> None:
        """Record causal close data during warm-up without trading."""
        for s, row in rows.items():
            self.dated_history.setdefault(s, []).append((d, float(row["hfq_close"])))
            self.last_close[s] = Decimal(str(row["close"]))
            factor = (
                float(row["adj_factor"])
                if "adj_factor" in row
                else float(row["hfq_close"] / row["close"])
            )
            self.previous_factor[s] = factor

    def step_day(
        self,
        d: date,
        rows: dict[str, dict[str, Any]],
        cfg: RotationConfig,
        *,
        record_equity: bool = True,
        make_decision: bool = True,
        fold_id: int = 0,
        config_hash: str = "",
    ) -> None:
        """Execute one full trading session: corporate actions -> open auction -> close decision."""
        missing = self.held_symbols - rows.keys()
        if missing:
            raise ValueError(
                f"{d}: missing held ETF bars {sorted(missing)}; supply suspension or settlement"
            )

        for symbol, row in rows.items():
            factor = (
                float(row["adj_factor"])
                if "adj_factor" in row
                else float(row["hfq_close"] / row["close"])
            )
            qty = self.positions.get(symbol, 0)
            if qty:
                prev_factor = self.previous_factor[symbol]
                adj_ratio = factor / prev_factor
                if row["delisted"]:
                    raise ValueError(
                        f"{d} {symbol}: held through delisting; explicit settlement required"
                    )
                dividend = Decimal(str(row.get("cash_dividend", 0.0)))
                split = Decimal(str(row.get("split_ratio", 1.0)))
                if dividend or split != 1:
                    self.cash += money(Decimal(qty) * dividend)
                    new_qty_dec = Decimal(qty) * split
                    new_qty = int(new_qty_dec)
                    self.cash += money(
                        (new_qty_dec - new_qty) * Decimal(str(row["open"]))
                    )
                    if new_qty > 0:
                        self.positions[symbol] = new_qty
                    else:
                        self.positions.pop(symbol, None)
                elif abs(adj_ratio - 1.0) > (1e-9 if "adj_factor" in row else 1e-4):
                    raise ValueError(
                        f"{d} {symbol}: provide cash_dividend or split_ratio for adjustment"
                    )
            self.previous_factor[symbol] = factor

        if self.rebalance:
            self.retries.clear()

        if not self.rebalance and not self.retries:
            pending_targets: dict[str, int] = {}
        else:
            open_equity = self.cash + sum(
                Decimal(qty) * Decimal(str(rows[s]["open"]))
                for s, qty in self.positions.items()
                if qty > 0
            )
            pending_targets = {}
            for s, row in rows.items():
                if not self.rebalance and s not in self.retries:
                    continue
                w = self.pending_weights.get(s, 0.0) if self.rebalance else self.retries[s][0]
                if w <= 0.0:
                    pending_targets[s] = 0
                else:
                    est_buy_price = (
                        Decimal(str(row["open"]))
                        * (Decimal(1) + self.costs.slippage)
                        * (Decimal(1) + self.costs.commission)
                    )
                    lots = int(
                        (open_equity * Decimal(str(w)))
                        // (est_buy_price * self.costs.lot_size)
                    )
                    pending_targets[s] = max(0, lots) * self.costs.lot_size

        for symbol in list(self.retries):
            if symbol not in rows:
                continue
            delta = pending_targets[symbol] - self.positions.get(symbol, 0)
            if not delta or (delta > 0) != self.retries[symbol][1]:
                del pending_targets[symbol]
                del self.retries[symbol]

        blocked_sale = False
        changes = [
            (qty - self.positions.get(s, 0), s)
            for s, qty in pending_targets.items()
            if qty != self.positions.get(s, 0) and s in rows
        ]
        for delta, s in sorted(changes, key=lambda pair: (pair[0] > 0, pair[1])):
            weight = (
                self.retries.pop(s)[0]
                if s in self.retries
                else self.pending_weights.get(s, 0.0)
            )
            if delta > 0:
                delta = (delta // self.costs.lot_size) * self.costs.lot_size
                if not delta:
                    continue
            requested = delta
            row = rows[s]
            buy = delta > 0
            opening = Decimal(str(row["open"]))
            limit_raw = row["upper" if buy else "lower"]
            limit = Decimal(str(limit_raw)) if limit_raw is not None else None
            price = opening * (
                1 + self.costs.slippage if buy else 1 - self.costs.slippage
            )
            if limit is not None:
                price = min(price, limit) if buy else max(price, limit)
            gross = money(price * abs(delta))
            fee = money(max(self.costs.minimum_fee, gross * self.costs.commission))
            tax = Decimal(0) if buy else money(gross * self.costs.sell_tax)
            balance = self.cash + (-gross if buy else gross) - fee - tax

            if row["delisted"] or row["suspended"]:
                status = "unavailable"
            elif limit is not None and (opening >= limit if buy else opening <= limit):
                status = "limit"
            elif balance < 0:
                if buy:
                    lots = _max_affordable_lots(
                        self.cash,
                        price,
                        self.costs.commission,
                        self.costs.minimum_fee,
                        self.costs.lot_size,
                        delta // self.costs.lot_size,
                    )
                    if lots >= 1:
                        delta = lots * self.costs.lot_size
                        gross = money(price * delta)
                        fee = money(
                            max(self.costs.minimum_fee, gross * self.costs.commission)
                        )
                        balance = self.cash - gross - fee
                        status = "filled"
                    else:
                        status = "cash"
                else:
                    status = "cash"
            else:
                status = "filled"

            if self.retry_rejected and not row["delisted"]:
                blocked = status in ("limit", "unavailable")
                if blocked and not buy:
                    blocked_sale = True
                if blocked or (
                    blocked_sale and buy and (status == "cash" or delta < requested)
                ):
                    self.retries[s] = (weight, buy)

            filled = status == "filled"
            if filled:
                new_pos = self.positions.get(s, 0) + delta
                if new_pos > 0:
                    self.positions[s] = new_pos
                else:
                    self.positions.pop(s, None)
                self.cash = balance

            if record_equity:
                self.order_rows.append(
                    (
                        d,
                        s,
                        delta,
                        status,
                        float(price) if filled else None,
                        float(fee) if filled else 0.0,
                        float(tax) if filled else 0.0,
                    )
                )

        # End-of-day mark-to-market & causal history update
        for s, r in rows.items():
            self.last_close[s] = Decimal(str(r["close"]))
            self.dated_history.setdefault(s, []).append((d, float(r["hfq_close"])))
        value = sum(
            self.last_close[s] * qty for s, qty in self.positions.items() if qty > 0
        )
        if record_equity:
            self.equity_rows.append(
                (d, float(self.cash), float(money(self.cash + value)))
            )

        if make_decision:
            self._record_close_decision(
                d,
                rows,
                cfg,
                fold_id=fold_id,
                config_hash=config_hash,
            )

        self.day_idx += 1

    def _record_close_decision(
        self,
        d: date,
        rows: dict[str, dict[str, Any]],
        cfg: RotationConfig,
        *,
        fold_id: int = 0,
        config_hash: str = "",
    ) -> None:
        is_reb = (self.day_idx % cfg.rebalance_days) == 0
        if is_reb:
            weights, scores = decide_weights(
                rows,
                self.dated_history,
                self.held_symbols,
                cfg,
                risk_symbols=self.risk_symbols,
                defensive_symbols=self.defensive_symbols,
            )
            self.pending_weights = {s: weights.get(s, 0.0) for s in rows}
            self.rebalance = True
        else:
            # Recompute scores only for logging; preserve existing target weights.
            _, scores = decide_weights(
                rows,
                self.dated_history,
                self.held_symbols,
                cfg,
                risk_symbols=self.risk_symbols,
                defensive_symbols=self.defensive_symbols,
            )
            self.rebalance = False

        for s in sorted(rows):
            self.decision_rows.append(
                (
                    d,
                    s,
                    scores.get(s),
                    self.pending_weights.get(s, 0.0),
                    is_reb,
                    fold_id,
                    config_hash,
                )
            )

    def override_day_decision(
        self,
        d: date,
        rows: dict[str, dict[str, Any]],
        cfg: RotationConfig,
        *,
        fold_id: int,
        config_hash: str = "",
    ) -> None:
        """Replace boundary close decision cleanly when WFO transitions to a new fold config."""
        self.decision_rows = [r for r in self.decision_rows if r[0] != d]
        self.day_idx -= 1
        self._record_close_decision(
            d,
            rows,
            cfg,
            fold_id=fold_id,
            config_hash=config_hash,
        )
        self.day_idx += 1

    def to_frames(self) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
        eq_df = pl.DataFrame(
            self.equity_rows,
            schema={"date": pl.Date, "cash": pl.Float64, "equity": pl.Float64},
            orient="row",
        )
        ord_df = pl.DataFrame(
            self.order_rows,
            schema={
                "date": pl.Date,
                "symbol": pl.String,
                "delta": pl.Int64,
                "status": pl.String,
                "price": pl.Float64,
                "commission": pl.Float64,
                "tax": pl.Float64,
            },
            orient="row",
        )
        dec_df = pl.DataFrame(
            self.decision_rows,
            schema={
                "date": pl.Date,
                "symbol": pl.String,
                "score": pl.Float64,
                "target_weight": pl.Float64,
                "rebalance": pl.Boolean,
                "fold": pl.Int64,
                "config_hash": pl.String,
            },
            orient="row",
        )
        return eq_df, ord_df, dec_df


def run_stateful_backtest(
    bars: pl.DataFrame,
    costs: Costs,
    cfg: RotationConfig,
    *,
    retry_rejected: bool = False,
    day_offset: int = 0,
    risk_symbols: set[str] | None = None,
    defensive_symbols: set[str] | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Run a full causal stateful daily backtest over validated bars."""
    validated = validate(bars, price_decimals=costs.price_decimals, require_dense=False)
    r_set, d_set = validate_roles(validated)
    ledger = PortfolioLedger(
        costs,
        retry_rejected=retry_rejected,
        day_offset=day_offset,
        risk_symbols=risk_symbols if risk_symbols is not None else r_set,
        defensive_symbols=defensive_symbols if defensive_symbols is not None else d_set,
    )
    for group in validated.partition_by("date", maintain_order=True):
        d = group["date"][0]
        rows = {row["symbol"]: row for row in group.iter_rows(named=True)}
        ledger.step_day(d, rows, cfg)
    return ledger.to_frames()
