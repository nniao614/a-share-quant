"""Single-index research curves, without simulated share execution."""

from math import isfinite, sqrt

import polars as pl


def index_bars(frame: pl.DataFrame) -> pl.DataFrame:
    if {"hfq_close", "target", "is_st", "delisted"} & set(frame.columns):
        raise ValueError(
            "stock or signal data detected; supply index bars or use src.run_stocks"
        )
    if frame.schema.get("date") != pl.Date or frame.height < 2:
        raise ValueError("need at least two sessions with Date dates")
    for key in ("symbol", "index_code", "code"):
        if key in frame.columns and (
            frame[key].null_count() or frame[key].n_unique() != 1
        ):
            raise ValueError("supply one index per file")
    for name in ("open", "close"):
        if name not in frame.columns or not frame.schema[name].is_numeric():
            raise ValueError(f"missing or nonnumeric {name}")
    df = frame.select("date", pl.col("open", "close").cast(pl.Float64))
    if any(df.null_count().row(0)) or df["date"].n_unique() != df.height:
        raise ValueError("nulls or duplicate dates")
    for name in ("open", "close"):
        if not df[name].is_finite().all() or df[name].min() <= 0:
            raise ValueError(f"invalid {name}")
    return df.sort("date")


def replay_index(
    frame: pl.DataFrame, window: int = 20, cost_bps: float = 0
) -> pl.DataFrame:
    """Long or flat at the next open. Preserve prior exposure across gaps."""
    bars = index_bars(frame)
    if not 1 <= window <= bars.height - 2:
        raise ValueError("need a positive window and at least window + 2 rows")
    if not isfinite(cost_bps) or not 0 <= cost_bps < 10000:
        raise ValueError("cost_bps must be in [0,10000)")
    opening, close = pl.col("open"), pl.col("close")
    weight = pl.col("weight")
    prior = weight.shift(1, fill_value=0.0)
    overnight = pl.when(prior > 0).then(opening / close.shift(1)).otherwise(1.0)
    intraday = pl.when(weight > 0).then(close / opening).otherwise(1.0)
    fee = pl.col("turnover") * (cost_bps / 10000)
    return (
        bars.with_columns(momentum=close / close.shift(window) - 1)
        .with_columns(target=(pl.col("momentum") > 0).fill_null(False).cast(pl.Float64))
        .with_columns(weight=pl.col("target").shift(1, fill_value=0.0))
        .with_columns(turnover=(weight - prior).abs())
        .with_columns(
            net_return=overnight * (1 - fee) * intraday - 1,
            benchmark=close / close.first(),
        )
        .with_columns(nav=(1 + pl.col("net_return")).cum_prod())
        .with_columns(drawdown=pl.col("nav") / pl.col("nav").cum_max() - 1)
    )


def metrics(curve: pl.DataFrame, sessions: int = 252) -> pl.DataFrame:
    """Calendar convention: sessions per year, zero risk-free rate."""
    if sessions <= 0:
        raise ValueError("sessions must be positive")
    rows = []
    for name in ("nav", "benchmark"):
        nav = curve[name]
        daily = nav.pct_change().slice(1)
        annual = nav[-1] ** (sessions / len(daily)) - 1
        dd = (nav / nav.cum_max() - 1).min()
        sigma = daily.std()
        rows.append(
            (
                name,
                nav[-1] - 1,
                annual,
                daily.mean() * sqrt(sessions) / sigma
                if sigma and sigma > 1e-12
                else None,
                dd,
                annual / abs(dd) if dd < 0 else None,
                curve["turnover"].sum() if name == "nav" else None,
            )
        )
    return pl.DataFrame(
        rows,
        schema={
            "series": pl.String,
            **dict.fromkeys(
                [
                    "total_return",
                    "annual_return",
                    "sharpe",
                    "max_drawdown",
                    "calmar",
                    "total_turnover",
                ],
                pl.Float64,
            ),
        },
        orient="row",
    )
