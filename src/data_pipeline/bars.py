"""Validate a daily OHLCV panel before generating signals or executing orders."""

import polars as pl

KEY = ["date", "symbol"]
PRICES = ["open", "close", "hfq_close", "upper", "lower"]
FLAGS = ["suspended", "is_st", "delisted"]
OPTIONAL_NUMERIC = [
    "high",
    "low",
    "volume",
    "amount",
    "adj_factor",
    "cash_dividend",
    "split_ratio",
]
OPTIONAL_STRING = ["role", "category"]


def validate(
    frame: pl.DataFrame,
    *,
    with_target: bool = False,
    with_weights: bool = False,
    price_decimals: int = 2,
    require_dense: bool = True,
) -> pl.DataFrame:
    if price_decimals < 0:
        raise ValueError("price_decimals must be non-negative")
    schema = {"date": pl.Date, "symbol": pl.String, **dict.fromkeys(FLAGS, pl.Boolean)}
    for name, dtype in schema.items():
        if frame.schema.get(name) != dtype:
            raise ValueError(f"{name} must be {dtype}")
    for name in PRICES:
        if name not in frame.columns or not frame.schema[name].is_numeric():
            raise ValueError(f"missing or nonnumeric {name}")

    exprs: list[pl.Expr] = [
        *[pl.col(k) for k in KEY],
        *[pl.col(f) for f in FLAGS],
        pl.col(PRICES).cast(pl.Float64),
    ]
    non_null_cols = [*KEY, *FLAGS, "open", "close", "hfq_close"]
    if require_dense:
        non_null_cols.extend(["upper", "lower"])

    for col in OPTIONAL_NUMERIC:
        if col in frame.columns:
            if not frame.schema[col].is_numeric():
                raise ValueError(f"nonnumeric optional column {col}")
            exprs.append(pl.col(col).cast(pl.Float64))
            if col in ("adj_factor", "cash_dividend", "split_ratio"):
                non_null_cols.append(col)

    for col in OPTIONAL_STRING:
        if col in frame.columns:
            if frame.schema[col] != pl.String:
                raise ValueError(f"{col} must be String")
            exprs.append(pl.col(col))

    if "no_quote" in frame.columns:
        if (
            frame.schema["no_quote"] != pl.Boolean
            or frame.filter(pl.col("no_quote") & ~pl.col("suspended")).height
        ):
            raise ValueError("no_quote rows must be suspended")
        exprs.append(pl.col("no_quote"))
        non_null_cols.append("no_quote")
    if with_target:
        if "target" not in frame.columns or not frame.schema["target"].is_integer():
            raise ValueError("target must be an integer column")
        exprs.append(pl.col("target"))
        non_null_cols.append("target")

    if with_weights:
        if "rebalance" in frame.columns:
            if frame.schema["rebalance"] != pl.Boolean:
                raise ValueError("rebalance must be boolean")
            exprs.append(pl.col("rebalance"))
            non_null_cols.append("rebalance")
        if (
            "target_weight" not in frame.columns
            or not frame.schema["target_weight"].is_numeric()
        ):
            raise ValueError("target_weight must be numeric")
        exprs.append(pl.col("target_weight").cast(pl.Float64))
        non_null_cols.append("target_weight")

    df = frame.select(*exprs)
    if df.is_empty():
        raise ValueError("empty panel or missing values")
    if any(df.select(non_null_cols).null_count().row(0)):
        raise ValueError("empty panel or missing values")
    if df.filter(pl.col("upper").is_null() != pl.col("lower").is_null()).height:
        raise ValueError("upper and lower must both be null or both be non-null")

    for col in ("cash_dividend", "split_ratio"):
        if (
            col in df.columns
            and df.filter(
                ~pl.col(col).is_finite()
                | (pl.col(col) < 0)
                | ((pl.col(col) == 0) & pl.lit(col == "split_ratio"))
            ).height
        ):
            raise ValueError(f"invalid {col}")
    if (
        "adj_factor" in df.columns
        and df.filter(
            ~pl.col("adj_factor").is_finite() | (pl.col("adj_factor") <= 0)
        ).height
    ):
        raise ValueError("adj_factor must be positive and finite")
    if (
        "rebalance" in df.columns
        and df.group_by("date")
        .agg(pl.col("rebalance").n_unique())
        .filter(pl.col("rebalance") != 1)
        .height
    ):
        raise ValueError("inconsistent rebalance flag on same date")
    if df.select(KEY).is_duplicated().any():
        raise ValueError("need one row per symbol per session, including suspensions")
    if require_dense and df.height != df["date"].n_unique() * df["symbol"].n_unique():
        raise ValueError("need one row per symbol per session, including suspensions")

    # Normalize raw prices before limit checks. Float32 and Float64 may
    # represent the same exchange quote differently. Keep HFQ unrounded.
    raw = ["open", "close", "upper", "lower"]
    for col in ("high", "low"):
        if col in df.columns:
            raw.append(col)
    tol = 0.05 * (10.0 ** (-price_decimals))
    if df.filter(
        pl.any_horizontal(
            *[
                ((pl.col(p) - pl.col(p).round(price_decimals)).abs() > tol).fill_null(
                    False
                )
                for p in raw
            ]
        )
    ).height:
        if price_decimals == 2:
            raise ValueError("raw prices and limits must be quoted in cents")
        raise ValueError(
            f"raw prices and limits must be quoted to {price_decimals} decimals"
        )
    df = df.with_columns(pl.col(raw).round(price_decimals))

    positive_checks = [
        (~pl.col(p).is_finite() | (pl.col(p) <= 0)).fill_null(False)
        for p in ("open", "close", "hfq_close")
    ]
    limit_checks = [
        (
            pl.col(p).is_not_null() & (~pl.col(p).is_finite() | (pl.col(p) <= 0))
        ).fill_null(False)
        for p in ("upper", "lower")
    ]
    bound_checks = [
        (
            ~pl.col("suspended")
            & pl.col("lower").is_not_null()
            & ~pl.col(p).is_between(pl.col("lower"), pl.col("upper"))
        ).fill_null(False)
        for p in ("open", "close")
    ]
    limit_order_check = (
        pl.col("lower").is_not_null() & (pl.col("lower") >= pl.col("upper"))
    ).fill_null(False)

    if df.filter(
        pl.any_horizontal(
            *positive_checks,
            *limit_checks,
            *bound_checks,
            limit_order_check,
            pl.col("symbol").str.strip_chars() == "",
            pl.col("symbol").str.strip_chars() != pl.col("symbol"),
        )
    ).height:
        raise ValueError("invalid price, limit or symbol")

    if with_weights:
        if df.filter(
            ~pl.col("target_weight").is_finite()
            | (pl.col("target_weight") < 0.0)
            | (pl.col("target_weight") > 1.0)
        ).height:
            raise ValueError("target_weight must be finite and in [0, 1]")
        bad_sums = df.group_by("date").agg(pl.col("target_weight").sum().alias("w_sum"))
        if bad_sums.filter(pl.col("w_sum") > 1.0 + 1e-6).height:
            raise ValueError("daily target_weight sum cannot exceed 1.0")

    df = df.sort(KEY)
    if "adj_factor" in df.columns:
        _check_adjustments(df)
    if df.filter(
        pl.col("delisted").shift(1).over("symbol") & ~pl.col("delisted")
    ).height:
        raise ValueError("delisting must be permanent")
    return df


def _check_adjustments(df: pl.DataFrame) -> None:
    # The first observation can inherit an arbitrary pre-window factor.
    prev = pl.col("close").shift(1).over("symbol")
    factor = pl.col("adj_factor")
    ratio = factor / factor.shift(1).over("symbol")
    dividend = pl.col("cash_dividend") if "cash_dividend" in df.columns else pl.lit(0.0)
    split = pl.col("split_ratio") if "split_ratio" in df.columns else pl.lit(1.0)
    expected = split * prev / (prev - dividend)
    mismatch = (prev <= dividend) | ((ratio / expected - 1).abs() > 1e-6)
    invalid = df.filter(mismatch).head(1)
    if invalid.height:
        raise ValueError(
            f"{invalid['date'][0]} {invalid['symbol'][0]}: adj_factor inconsistent with cash_dividend/split_ratio; refresh ETF data or verify events"
        )
