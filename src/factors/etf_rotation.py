"""Causal ETF momentum + trend rotation weights with defensive fallback."""

import polars as pl


def etf_rotation_weights(
    bars: pl.DataFrame,
    *,
    momentum_window: int = 20,
    ma_window: int = 20,
    top_k: int = 1,
    rebalance_days: int = 5,
    day_offset: int = 0,
    risk_symbols: set[str] | None = None,
    defensive_symbols: set[str] | None = None,
) -> pl.DataFrame:
    """Assign daily causal target weights for risk/defensive ETF rotation."""
    if momentum_window < 1 or ma_window < 0 or top_k < 1 or rebalance_days < 1:
        raise ValueError("invalid rotation parameters")

    df = bars.sort("date", "symbol")
    if "role" in df.columns and (
        df["role"].null_count()
        or not df["role"].is_in(["risk", "defensive"]).all()
        or df.group_by("symbol")
        .agg(pl.col("role").n_unique())
        .filter(pl.col("role") > 1)
        .height
    ):
        raise ValueError("each ETF must have one stable risk or defensive role")
    all_symbols = set(df["symbol"].unique().to_list())
    if risk_symbols is None or defensive_symbols is None:
        if "role" in df.columns:
            inferred_risk = set(
                df.filter(pl.col("role") == "risk")["symbol"].unique().to_list()
            )
            inferred_def = set(
                df.filter(pl.col("role") == "defensive")["symbol"].unique().to_list()
            )
            risk_set = inferred_risk if risk_symbols is None else risk_symbols
            def_set = inferred_def if defensive_symbols is None else defensive_symbols
        else:
            risk_set = all_symbols if risk_symbols is None else risk_symbols
            def_set = set() if defensive_symbols is None else defensive_symbols
    else:
        risk_set = risk_symbols
        def_set = defensive_symbols

    price = pl.col("hfq_close")
    exprs: list[pl.Expr] = [
        (price / price.shift(momentum_window).over("symbol") - 1.0).alias("score")
    ]
    if ma_window > 0:
        exprs.append(
            price.rolling_mean(window_size=ma_window).over("symbol").alias("ma")
        )
    else:
        exprs.append(pl.lit(None, dtype=pl.Float64).alias("ma"))

    enriched = df.with_columns(exprs)

    current_weights: dict[str, float] = {}
    decisions: list[bool] = []
    weights_out: list[float] = []
    for day_idx, group in enumerate(enriched.partition_by("date", maintain_order=True)):
        rows = list(group.iter_rows(named=True))
        decision = (day_idx + day_offset) % rebalance_days == 0
        decisions.extend([decision] * len(rows))
        if decision:
            risk_candidates: list[tuple[float, str]] = []
            def_candidates: list[tuple[float, str]] = []
            for row in rows:
                sym = row["symbol"]
                if row["suspended"] or row["delisted"]:
                    continue
                score = row["score"]
                if score is None or score <= 0.0:
                    continue
                if sym in risk_set:
                    ma_val = row["ma"]
                    if ma_window > 0 and (ma_val is None or row["hfq_close"] <= ma_val):
                        continue
                    risk_candidates.append((float(score), sym))
                elif sym in def_set:
                    def_candidates.append((float(score), sym))

            risk_candidates.sort(key=lambda item: (-item[0], item[1]))
            def_candidates.sort(key=lambda item: (-item[0], item[1]))

            new_weights: dict[str, float] = {}
            for _, sym in risk_candidates[:top_k]:
                new_weights[sym] = 1.0 / top_k

            remaining = max(0.0, 1.0 - sum(new_weights.values()))
            if remaining > 1e-9 and def_candidates:
                best_def = def_candidates[0][1]
                new_weights[best_def] = remaining
            current_weights = new_weights

        for row in rows:
            weights_out.append(current_weights.get(row["symbol"], 0.0))

    return enriched.drop("ma").with_columns(
        pl.Series("rebalance", decisions, dtype=pl.Boolean),
        pl.Series("target_weight", weights_out, dtype=pl.Float64),
    )
