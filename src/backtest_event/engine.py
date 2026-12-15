"""One opening auction per session. Supports whole-lot share targets or weights."""

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

import polars as pl

from src.data_pipeline.bars import validate


def money(value: Decimal) -> Decimal:
    return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class Costs:
    initial_cash: Decimal
    commission: Decimal
    minimum_fee: Decimal
    sell_tax: Decimal
    slippage: Decimal
    lot_size: int = 100
    price_decimals: int = 2
    benchmark: str = "510300"

    def __post_init__(self) -> None:
        for field in (
            "initial_cash",
            "commission",
            "minimum_fee",
            "sell_tax",
            "slippage",
        ):
            number = Decimal(str(getattr(self, field)))
            if not number.is_finite() or number < 0:
                raise ValueError(field)
            object.__setattr__(self, field, number)
        lot = int(self.lot_size)
        decimals = int(self.price_decimals)
        if lot < 1 or decimals < 0:
            raise ValueError("invalid lot_size or price_decimals")
        object.__setattr__(self, "lot_size", lot)
        object.__setattr__(self, "price_decimals", decimals)
        object.__setattr__(self, "benchmark", str(self.benchmark))
        if (
            self.initial_cash <= 0
            or not Decimal("0.001") <= self.slippage < 1
            or self.commission + self.sell_tax >= 1
        ):
            raise ValueError("invalid cash or rates")


def _max_affordable_lots(
    cash: Decimal,
    price: Decimal,
    commission: Decimal,
    minimum_fee: Decimal,
    lot_size: int,
    max_lots: int,
) -> int:
    lot_cost = price * lot_size
    if lot_cost <= 0 or cash <= minimum_fee:
        return 0
    upper = min(max_lots, int(cash // lot_cost))
    for lots in range(upper, 0, -1):
        gross = money(price * (lots * lot_size))
        fee = money(max(minimum_fee, gross * commission))
        if cash - gross - fee >= 0:
            return lots
    return 0


def replay(
    frame: pl.DataFrame,
    costs: Costs,
    *,
    price_decimals: int | None = None,
    require_dense: bool | None = None,
    corporate_action_mode: str | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    has_target = "target" in frame.columns
    has_weights = "target_weight" in frame.columns
    weight_mode = has_weights and not has_target

    decimals = costs.price_decimals if price_decimals is None else price_decimals
    dense = (not weight_mode) if require_dense is None else require_dense
    ca_mode = (
        ("adjust" if weight_mode else "strict")
        if corporate_action_mode is None
        else corporate_action_mode
    )
    if ca_mode not in ("strict", "adjust"):
        raise ValueError("corporate_action_mode must be 'strict' or 'adjust'")

    bars = validate(
        frame,
        with_target=not weight_mode,
        with_weights=weight_mode,
        price_decimals=decimals,
        require_dense=dense,
    )
    if not weight_mode:
        target = bars["target"]
        if (
            target.min() < 0
            or target.max() > 2**63 - 1
            or (target % costs.lot_size != 0).any()
        ):
            raise ValueError("targets must be nonnegative whole lots")

    cash = money(costs.initial_cash)
    positions: dict[str, int] = {}
    pending_shares: dict[str, int] = {}
    pending_weights: dict[str, float] = {}
    previous_factor: dict[str, float] = {}
    last_close: dict[str, Decimal] = {}
    equity, orders = [], []

    for group in bars.partition_by("date", maintain_order=True):
        date = group["date"][0]
        rows = {row["symbol"]: row for row in group.iter_rows(named=True)}

        for symbol, row in rows.items():
            factor = (
                float(row["adj_factor"])
                if "adj_factor" in row
                else float(row["hfq_close"] / row["close"])
            )
            qty = positions.get(symbol, 0)
            if qty:
                prev_factor = previous_factor[symbol]
                adj_ratio = factor / prev_factor
                if ca_mode == "strict":
                    if row["delisted"] or abs(adj_ratio - 1.0) > 1e-6:
                        raise ValueError(
                            f"{date} {symbol}: held through delisting or adjustment; explicit settlement required"
                        )
                else:
                    if row["delisted"]:
                        raise ValueError(
                            f"{date} {symbol}: held through delisting; explicit settlement required"
                        )
                    if abs(adj_ratio - 1.0) > 1e-4:
                        if adj_ratio >= 1.2 or adj_ratio <= 0.85:
                            new_qty_dec = Decimal(qty) * Decimal(str(adj_ratio))
                            new_qty = int(new_qty_dec)
                            frac = new_qty_dec - Decimal(new_qty)
                            cash += money(frac * Decimal(str(row["open"])))
                            if new_qty > 0:
                                positions[symbol] = new_qty
                            else:
                                positions.pop(symbol, None)
                        else:
                            ref_price = last_close.get(
                                symbol, Decimal(str(row["open"]))
                            )
                            div_cash = money(
                                Decimal(qty)
                                * ref_price
                                * (Decimal(1) - Decimal(1) / Decimal(str(adj_ratio)))
                            )
                            if div_cash != 0:
                                cash += div_cash
            previous_factor[symbol] = factor

        if not weight_mode:
            pending_targets = pending_shares
        else:
            open_equity = cash + sum(
                Decimal(qty)
                * Decimal(str(rows[s]["open"] if s in rows else last_close[s]))
                for s, qty in positions.items()
                if qty > 0
            )
            pending_targets = {}
            for s, row in rows.items():
                w = pending_weights.get(s, 0.0)
                if w <= 0.0:
                    pending_targets[s] = 0
                else:
                    est_buy_price = (
                        Decimal(str(row["open"]))
                        * (Decimal(1) + costs.slippage)
                        * (Decimal(1) + costs.commission)
                    )
                    lots = int(
                        (open_equity * Decimal(str(w)))
                        // (est_buy_price * costs.lot_size)
                    )
                    pending_targets[s] = max(0, lots) * costs.lot_size
            for s, qty in positions.items():
                if qty > 0 and s in rows and s not in pending_targets:
                    pending_targets[s] = 0

        # Net once per symbol, sell existing holdings first. No intraday resale.
        changes = [
            (qty - positions.get(s, 0), s)
            for s, qty in pending_targets.items()
            if qty != positions.get(s, 0) and s in rows
        ]
        for delta, s in sorted(changes, key=lambda pair: (pair[0] > 0, pair[1])):
            row = rows[s]
            buy = delta > 0
            opening = Decimal(str(row["open"]))
            limit_raw = row["upper" if buy else "lower"]
            limit = Decimal(str(limit_raw)) if limit_raw is not None else None
            price = opening * (1 + costs.slippage if buy else 1 - costs.slippage)
            if limit is not None:
                price = min(price, limit) if buy else max(price, limit)
            gross = money(price * abs(delta))
            fee = money(max(costs.minimum_fee, gross * costs.commission))
            tax = Decimal(0) if buy else money(gross * costs.sell_tax)
            balance = cash + (-gross if buy else gross) - fee - tax

            if row["delisted"] or row["suspended"]:
                status = "unavailable"
            elif limit is not None and (opening >= limit if buy else opening <= limit):
                status = "limit"
            elif balance < 0:
                if weight_mode and buy:
                    lots = _max_affordable_lots(
                        cash,
                        price,
                        costs.commission,
                        costs.minimum_fee,
                        costs.lot_size,
                        delta // costs.lot_size,
                    )
                    if lots >= 1:
                        delta = lots * costs.lot_size
                        gross = money(price * delta)
                        fee = money(max(costs.minimum_fee, gross * costs.commission))
                        balance = cash - gross - fee
                        status = "filled"
                    else:
                        status = "cash"
                else:
                    status = "cash"
            else:
                status = "filled"

            filled = status == "filled"
            if filled:
                new_pos = positions.get(s, 0) + delta
                if new_pos > 0:
                    positions[s] = new_pos
                else:
                    positions.pop(s, None)
                cash = balance

            orders.append(
                (
                    date,
                    s,
                    delta,
                    status,
                    float(price) if filled else None,
                    float(fee) if filled else 0.0,
                    float(tax) if filled else 0.0,
                )
            )

        for s, r in rows.items():
            last_close[s] = Decimal(str(r["close"]))
        value = sum(
            last_close[s] * qty for s, qty in positions.items() if qty > 0
        )
        equity.append((date, float(cash), float(money(cash + value))))

        if not weight_mode:
            pending_shares = {s: r["target"] for s, r in rows.items()}
        else:
            pending_weights = {s: float(r["target_weight"]) for s, r in rows.items()}

    schema = {
        "date": pl.Date,
        "symbol": pl.String,
        "delta": pl.Int64,
        "status": pl.String,
        "price": pl.Float64,
        "commission": pl.Float64,
        "tax": pl.Float64,
    }
    return pl.DataFrame(
        equity, schema=["date", "cash", "equity"], orient="row"
    ), pl.DataFrame(orders, schema=schema, orient="row")
