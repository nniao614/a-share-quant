"""Walk-Forward Optimization (WFO) with out-of-sample equity stitching."""

from itertools import product
from typing import Any

import polars as pl

from src.backtest_event.engine import Costs, replay
from src.backtest_event.metrics import compute_metrics
from src.factors.etf_rotation import etf_rotation_weights


def _training_rank(metrics: dict[str, Any]) -> tuple[float, float, float]:
    """Extend the Calmar ordering at zero drawdown without changing reports."""
    ret = float(metrics["total_return"])
    calmar = metrics["calmar"]
    if calmar is None:
        calmar = float("inf") if ret > 0 else (0.0 if ret == 0 else float("-inf"))
    sharpe = metrics["sharpe"]
    return (calmar, sharpe if sharpe is not None else float("-inf"), ret)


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
    retry_rejected: bool = False,
    risk_symbols: set[str] | None = None,
    defensive_symbols: set[str] | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, list[dict[str, Any]]]:
    """Optimize on rolling IS windows and stitch strictly OOS event replays."""
    if rebalance_days < 1:
        raise ValueError("rebalance_days must be positive")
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

    decisions: list[pl.DataFrame] = []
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

        offset = start_idx - (train_days - 1)
        for mw, maw, tk in grid:
            warmup = max(mw, maw - 1)
            first_decision = warmup + (-(warmup + offset)) % rebalance_days
            if first_decision > train_days - 2:
                continue
            sig = etf_rotation_weights(
                train_slice,
                momentum_window=mw,
                day_offset=offset,
                ma_window=maw,
                top_k=tk,
                rebalance_days=rebalance_days,
                risk_symbols=risk_symbols,
                defensive_symbols=defensive_symbols,
            )
            eq, ords = replay(sig, costs, retry_rejected=retry_rejected)
            m = compute_metrics(eq, ords)
            rank_key = _training_rank(m)
            if best_score is None or rank_key > best_score:
                best_score = rank_key
                best_params = (mw, maw, tk)
                best_is_metrics = m

        if best_params is None:
            raise ValueError("training window too short for parameter grid")
        best_mw, best_maw, best_tk = best_params

        window_slice = sorted_bars.filter(
            (pl.col("date") >= train_start) & (pl.col("date") <= test_end)
        )
        full_sig = etf_rotation_weights(
            window_slice,
            momentum_window=best_mw,
            day_offset=offset,
            ma_window=best_maw,
            top_k=best_tk,
            rebalance_days=rebalance_days,
            risk_symbols=risk_symbols,
            defensive_symbols=defensive_symbols,
        )
        # A decision at the final training close can trade at the first
        # test open. The next fold owns the shared boundary close.
        end = (
            pl.col("date") <= test_end
            if test_end == dates[-1]
            else pl.col("date") < test_end
        )
        decisions.append(full_sig.filter((pl.col("date") >= train_end) & end))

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
            }
        )
        start_idx += test_days

    # Carry the ledger across folds. Retain the previous close as a metric
    # baseline without counting it as an OOS session.
    ledger, orders = replay(pl.concat(decisions), costs, retry_rejected=retry_rejected)
    equity = ledger.with_columns(
        prior_equity=pl.col("equity").shift(1),
        prior_date=pl.col("date").shift(1),
    ).slice(1)
    for i, fold in enumerate(fold_summaries):
        part = equity.slice(i * test_days, test_days)
        trades = orders.filter(
            pl.col("date").is_between(part["date"][0], part["date"][-1])
        )
        m = compute_metrics(part, trades)
        fold.update(
            oos_total_return=m["total_return"],
            oos_sharpe=m["sharpe"],
            oos_max_drawdown=m["max_drawdown"],
        )
    return equity, orders, fold_summaries
