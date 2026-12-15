"""One opening auction per session. Targets are absolute share counts."""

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

    def __post_init__(self) -> None:
        for field, value in vars(self).items():
            number = Decimal(str(value))
            if not number.is_finite() or number < 0:
                raise ValueError(field)
            object.__setattr__(self, field, number)
        if (
            self.initial_cash <= 0
            or not Decimal("0.001") <= self.slippage < 1
            or self.commission + self.sell_tax >= 1
        ):
            raise ValueError("invalid cash or rates")


def replay(frame: pl.DataFrame, costs: Costs) -> tuple[pl.DataFrame, pl.DataFrame]:
    bars = validate(frame)
    target = frame["target"]
    if (
        not target.dtype.is_integer()
        or target.null_count()
        or target.min() < 0
        or (target % 100 != 0).any()
    ):
        raise ValueError("targets must be nonnegative whole lots")
    bars = bars.with_columns(frame.sort("date", "symbol")["target"])
    cash = money(costs.initial_cash)
    positions = {}
    pending = {}
    previous_factor = {}
    equity, orders = [], []
    width = bars["symbol"].n_unique()
    for group in bars.iter_slices(width):
        date = group["date"][0]
        rows = {row["symbol"]: row for row in group.iter_rows(named=True)}
        for symbol, row in rows.items():
            factor = row["hfq_close"] / row["close"]
            if positions.get(symbol, 0) and (
                row["delisted"] or abs(factor / previous_factor[symbol] - 1) > 1e-6
            ):
                raise ValueError(
                    f"{date} {symbol}: held through delisting or adjustment; explicit settlement required"
                )
            previous_factor[symbol] = factor
        # Net once per symbol, sell existing holdings first. No intraday resale.
        changes = [
            (qty - positions.get(s, 0), s)
            for s, qty in pending.items()
            if qty != positions.get(s, 0)
        ]
        for delta, s in sorted(changes, key=lambda pair: (pair[0] > 0, pair[1])):
            row = rows[s]
            buy = delta > 0
            opening = Decimal(str(row["open"]))
            limit = Decimal(str(row["upper" if buy else "lower"]))
            price = opening * (1 + costs.slippage if buy else 1 - costs.slippage)
            price = min(price, limit) if buy else max(price, limit)
            gross = money(price * abs(delta))
            fee = money(max(costs.minimum_fee, gross * costs.commission))
            tax = Decimal(0) if buy else money(gross * costs.sell_tax)
            balance = cash + (-gross if buy else gross) - fee - tax
            if row["delisted"] or row["suspended"]:
                status = "unavailable"
            elif opening == limit:
                status = "limit"
            elif balance < 0:
                status = "cash"
            else:
                status = "filled"
                positions[s] = pending[s]
                cash = balance
            filled = status == "filled"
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
        value = sum(
            Decimal(str(rows[s]["close"])) * qty for s, qty in positions.items()
        )
        equity.append((date, float(cash), float(money(cash + value))))
        pending = {s: r["target"] for s, r in rows.items()}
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
