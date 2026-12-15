import polars as pl


def momentum_targets(bars: pl.DataFrame, window: int = 5, top: int = 2) -> pl.DataFrame:
    """Example close signal on a validated panel. Break ties by symbol."""
    if window < 1 or top < 1:
        raise ValueError("window and top must be positive")
    price = pl.col("hfq_close")
    eligible = ~(pl.col("suspended") | pl.col("is_st") | pl.col("delisted"))
    score = price / price.shift(window).over("symbol") - 1
    return (
        bars.sort("date", "symbol")
        .with_columns(score=pl.when(eligible).then(score))
        .with_columns(
            target=pl.when(
                (pl.col("score") > 0)
                & (pl.col("score").rank("ordinal", descending=True).over("date") <= top)
            )
            .then(100)
            .otherwise(0)
        )
    )
