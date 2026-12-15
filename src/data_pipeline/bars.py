"""Validate a dense session panel before generating or executing orders."""

import polars as pl

KEY = ["date", "symbol"]
PRICES = ["open", "close", "hfq_close", "upper", "lower"]
FLAGS = ["suspended", "is_st", "delisted"]


def validate(frame: pl.DataFrame, *, with_target: bool = False) -> pl.DataFrame:
    schema = {"date": pl.Date, "symbol": pl.String, **dict.fromkeys(FLAGS, pl.Boolean)}
    for name, dtype in schema.items():
        if frame.schema.get(name) != dtype:
            raise ValueError(f"{name} must be {dtype}")
    for name in PRICES:
        if name not in frame.columns or not frame.schema[name].is_numeric():
            raise ValueError(f"missing or nonnumeric {name}")
    extra = []
    if with_target:
        if "target" not in frame.columns or not frame.schema["target"].is_integer():
            raise ValueError("target must be an integer column")
        extra.append("target")
    df = frame.select(*KEY, *FLAGS, pl.col(PRICES).cast(pl.Float64), *extra)
    if df.is_empty() or any(df.null_count().row(0)):
        raise ValueError("empty panel or missing values")
    if (
        df.select(KEY).is_duplicated().any()
        or df.height != df["date"].n_unique() * df["symbol"].n_unique()
    ):
        raise ValueError("need one row per symbol per session, including suspensions")
    # Normalize raw prices before limit checks. Float32 and Float64 may
    # represent the same exchange quote differently. Keep HFQ unrounded.
    raw = ["open", "close", "upper", "lower"]
    if df.filter(
        pl.any_horizontal(
            *[(pl.col(p) - pl.col(p).round(2)).abs() > 0.0005 for p in raw]
        )
    ).height:
        raise ValueError("raw prices and limits must be quoted in cents")
    df = df.with_columns(pl.col(raw).round(2))
    invalid = [~pl.col(p).is_finite() | (pl.col(p) <= 0) for p in PRICES]
    invalid += [
        ~pl.col(p).is_between(pl.col("lower"), pl.col("upper"))
        for p in ["open", "close"]
    ]
    if df.filter(
        pl.any_horizontal(
            *invalid,
            pl.col("lower") >= pl.col("upper"),
            pl.col("symbol").str.strip_chars() == "",
            pl.col("symbol").str.strip_chars() != pl.col("symbol"),
        )
    ).height:
        raise ValueError("invalid price, limit or symbol")
    df = df.sort(KEY)
    if df.filter(
        pl.col("delisted").shift(1).over("symbol") & ~pl.col("delisted")
    ).height:
        raise ValueError("delisting must be permanent")
    return df
