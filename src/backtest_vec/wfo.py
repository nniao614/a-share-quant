"""Walk-Forward Optimization (WFO) with out-of-sample equity stitching."""

from dataclasses import replace
from decimal import Decimal
from itertools import product
from typing import Any

import polars as pl

from src.backtest_event.engine import Costs, replay
from src.backtest_event.metrics import compute_metrics
from src.factors.etf_rotation import etf_rotation_weights


def run_wfo(
    bars: pl.DataFrame,
    costs: Costs,
    *,
    train_days: int = 504,
    test_days: int = 126,
    momentum_windows: tuple[int, ...] = (15, 20, 30, 40, 60),
    ma_windows: tuple[int, ...] = (20, 60),
    top_ks: tuple[int, ...] = (1, 2),
    rebalance_days: int = 5,
    risk_symbols: set[str] | None = None,
    defensive_symbols: set[str] | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, list[dict[str, Any]]]:
    """Optimize on rolling IS windows and stitch strictly OOS event replays."""
    if train_days < 20 or test_days < 5:
        raise ValueError("train_days >= 20 and test_days >= 5 required")

    sorted_bars = bars.sort("date", "symbol")
    dates = sorted_bars["date"].unique().sort().to_list()
    if len(dates) < train_days + 2:
        raise ValueError(
            f"need at least {train_days + 2} trading days for WFO, got {len(dates)}"
        )

    grid = sorted(product(momentum_windows, ma_windows, top_ks))
    if not grid:
        raise ValueError("parameter grid cannot be empty")

    current_capital = costs.initial_cash
    oos_equities: list[pl.DataFrame] = []
    oos_orders: list[pl.DataFrame] = []
    fold_summaries: list[dict[str, Any]] = []

    fold_idx = 0
    start_idx = 0
    while start_idx + train_days < len(dates):
        fold_idx += 1
        train_start = dates[start_idx]
        train_end = dates[start_idx + train_days - 1]
        test_start = dates[start_idx + train_days]
        test_end = dates[min(len(dates) - 1, start_idx + train_days + test_days - 1)]

        train_slice = sorted_bars.filter(
            (pl.col("date") >= train_start) & (pl.col("date") <= train_end)
        )

        best_params: tuple[int, int, int] | None = None
        best_score: tuple[float, float, float] | None = None
        best_is_metrics: dict[str, Any] = {}

        for mw, maw, tk in grid:
            sig = etf_rotation_weights(
                train_slice,
                momentum_window=mw,
                ma_window=maw,
                top_k=tk,
                rebalance_days=rebalance_days,
                risk_symbols=risk_symbols,
                defensive_symbols=defensive_symbols,
            )
            eq, ords = replay(sig, costs)
            m = compute_metrics(eq, ords)
            calmar = m["calmar"] if m["calmar"] is not None else -1e9
            sharpe = m["sharpe"] if m["sharpe"] is not None else -1e9
            rank_key = (float(calmar), float(sharpe), float(m["total_return"]))
            if best_score is None or rank_key > best_score:
                best_score = rank_key
                best_params = (mw, maw, tk)
                best_is_metrics = m

        assert best_params is not None
        best_mw, best_maw, best_tk = best_params

        window_slice = sorted_bars.filter(
            (pl.col("date") >= train_start) & (pl.col("date") <= test_end)
        )
        full_sig = etf_rotation_weights(
            window_slice,
            momentum_window=best_mw,
            ma_window=best_maw,
            top_k=best_tk,
            rebalance_days=rebalance_days,
            risk_symbols=risk_symbols,
            defensive_symbols=defensive_symbols,
        )
        oos_sig = full_sig.filter(pl.col("date") >= test_start)

        fold_costs = replace(costs, initial_cash=current_capital)
        oos_eq, oos_ords = replay(oos_sig, fold_costs)
        oos_m = compute_metrics(oos_eq, oos_ords)
        current_capital = Decimal(str(oos_eq["equity"][-1]))

        oos_equities.append(oos_eq)
        if not oos_ords.is_empty():
            oos_orders.append(oos_ords)

        fold_summaries.append(
            {
                "fold": fold_idx,
                "train_start": train_start.isoformat(),
                "train_end": train_end.isoformat(),
                "test_start": test_start.isoformat(),
                "test_end": test_end.isoformat(),
                "momentum_window": best_mw,
                "ma_window": best_maw,
                "top_k": best_tk,
                "is_sharpe": best_is_metrics["sharpe"],
                "is_calmar": best_is_metrics["calmar"],
                "oos_total_return": oos_m["total_return"],
                "oos_sharpe": oos_m["sharpe"],
                "oos_max_drawdown": oos_m["max_drawdown"],
            }
        )
        start_idx += test_days

    stitched_eq = pl.concat(oos_equities).sort("date")
    if oos_orders:
        stitched_orders = pl.concat(oos_orders).sort("date", "symbol")
    else:
        stitched_orders = pl.DataFrame(
            schema={
                "date": pl.Date,
                "symbol": pl.String,
                "delta": pl.Int64,
                "status": pl.String,
                "price": pl.Float64,
                "commission": pl.Float64,
                "tax": pl.Float64,
            }
        )
    return stitched_eq, stitched_orders, fold_summaries
