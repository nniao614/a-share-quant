"""Continuous stateful WFO, single-factor ablation, and capital-size stress tests."""

from __future__ import annotations

from dataclasses import asdict, replace
from datetime import date
from decimal import Decimal
import hashlib
import json
from typing import Any

import polars as pl

from src.backtest_event.engine import Costs
from src.backtest_event.ledger import PortfolioLedger, run_stateful_backtest
from src.backtest_event.metrics import compute_metrics
from src.backtest_vec.wfo import _training_rank
from src.data_pipeline.bars import validate
from src.factors.us_etf_strategy import RotationConfig, validate_roles


def _cfg_hash(cfg: RotationConfig) -> str:
    return hashlib.sha256(
        json.dumps(asdict(cfg), sort_keys=True, separators=(",", ":")).encode("utf8")
    ).hexdigest()[:12]


def run_stateful_wfo_with_ledger(
    bars: pl.DataFrame,
    costs: Costs,
    param_grid: list[RotationConfig],
    *,
    train_days: int = 504,
    test_days: int = 126,
    retry_rejected: bool = False,
    risk_symbols: set[str] | None = None,
    defensive_symbols: set[str] | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, list[dict[str, Any]], PortfolioLedger]:
    """Run stateful WFO carrying cash, positions, and rank-buffer state across folds."""
    if train_days < 20 or test_days < 5:
        raise ValueError("train_days >= 20 and test_days >= 5 required")
    if not param_grid:
        raise ValueError("param_grid cannot be empty")

    validated = validate(bars, price_decimals=costs.price_decimals, require_dense=False)
    r_set, d_set = validate_roles(validated)
    r_final = risk_symbols if risk_symbols is not None else r_set
    d_final = defensive_symbols if defensive_symbols is not None else d_set

    day_groups: list[tuple[date, dict[str, dict[str, Any]]]] = [
        (g["date"][0], {row["symbol"]: row for row in g.iter_rows(named=True)})
        for g in validated.partition_by("date", maintain_order=True)
    ]
    dates = [d for d, _ in day_groups]
    if len(dates) < train_days + 2:
        raise ValueError(
            f"need at least {train_days + 2} trading days for WFO, got {len(dates)}"
        )

    oos_ledger = PortfolioLedger(
        costs,
        retry_rejected=retry_rejected,
        day_offset=0,
        risk_symbols=r_final,
        defensive_symbols=d_final,
    )
    # Warm up initial training window without trading so Fold 1 starts at train_end close.
    for i in range(train_days - 1):
        d, rows = day_groups[i]
        oos_ledger.warm_history(d, rows)
        oos_ledger.day_idx += 1

    fold_summaries: list[dict[str, Any]] = []
    start_idx = 0
    fold_idx = 0

    while start_idx + train_days < len(dates):
        fold_idx += 1
        train_start = dates[start_idx]
        train_end = dates[start_idx + train_days - 1]
        test_start = dates[start_idx + train_days]
        test_end_idx = min(len(dates) - 1, start_idx + train_days + test_days - 1)
        test_end = dates[test_end_idx]

        train_slice = validated.filter(
            (pl.col("date") >= train_start) & (pl.col("date") <= train_end)
        )
        best_cfg: RotationConfig | None = None
        best_rank: tuple[float, float, float] | None = None
        best_is_metrics: dict[str, Any] = {}

        for cfg in param_grid:
            eq, ords, _ = run_stateful_backtest(
                train_slice,
                costs,
                cfg,
                retry_rejected=retry_rejected,
                day_offset=start_idx,
                risk_symbols=r_final,
                defensive_symbols=d_final,
            )
            m = compute_metrics(eq, ords)
            rank = _training_rank(m)
            if best_rank is None or rank > best_rank:
                best_rank = rank
                best_cfg = cfg
                best_is_metrics = m

        assert best_cfg is not None
        cfg_h = _cfg_hash(best_cfg)
        # Decision at train_end close uses the newly selected fold parameters.
        if fold_idx == 1:
            d_base, rows_base = day_groups[train_days - 1]
            oos_ledger.step_day(
                d_base,
                rows_base,
                best_cfg,
                record_equity=True,
                make_decision=True,
                fold_id=fold_idx,
                config_hash=cfg_h,
            )
        else:
            d_bnd, rows_bnd = day_groups[start_idx + train_days - 1]
            oos_ledger.override_day_decision(
                d_bnd,
                rows_bnd,
                best_cfg,
                fold_id=fold_idx,
                config_hash=cfg_h,
            )

        # Step continuously through OOS fold [start_idx + train_days .. test_end_idx]
        for j in range(start_idx + train_days, test_end_idx + 1):
            d_j, rows_j = day_groups[j]
            oos_ledger.step_day(
                d_j,
                rows_j,
                best_cfg,
                record_equity=True,
                make_decision=True,
                fold_id=fold_idx,
                config_hash=cfg_h,
            )

        fold_summaries.append(
            {
                "fold": fold_idx,
                "train_start": train_start.isoformat(),
                "train_end": train_end.isoformat(),
                "test_start": test_start.isoformat(),
                "test_end": test_end.isoformat(),
                "config_hash": cfg_h,
                "momentum_window": best_cfg.momentum_window,
                "ma_window": best_cfg.ma_window,
                "top_k": best_cfg.top_k,
                "rebalance_days": best_cfg.rebalance_days,
                "rank_buffer": best_cfg.rank_buffer,
                "score_mode": best_cfg.score_mode,
                "weighting_mode": best_cfg.weighting_mode,
                "target_vol": best_cfg.target_vol,
                "is_sharpe": best_is_metrics["sharpe"],
                "is_calmar": best_is_metrics["calmar"],
            }
        )
        start_idx += test_days

    ledger_eq, oos_orders, decisions = oos_ledger.to_frames()
    oos_equity = ledger_eq.with_columns(
        prior_equity=pl.col("equity").shift(1),
        prior_date=pl.col("date").shift(1),
    ).slice(1)

    for fold in fold_summaries:
        t_start = date.fromisoformat(fold["test_start"])
        t_end = date.fromisoformat(fold["test_end"])
        part = oos_equity.filter(pl.col("date").is_between(t_start, t_end))
        trades = oos_orders.filter(pl.col("date").is_between(t_start, t_end))
        m = compute_metrics(part, trades)
        fold.update(
            oos_total_return=m["total_return"],
            oos_sharpe=m["sharpe"],
            oos_max_drawdown=m["max_drawdown"],
        )

    return oos_equity, oos_orders, decisions, fold_summaries, oos_ledger


def run_stateful_wfo(
    bars: pl.DataFrame,
    costs: Costs,
    param_grid: list[RotationConfig],
    *,
    train_days: int = 504,
    test_days: int = 126,
    retry_rejected: bool = False,
    risk_symbols: set[str] | None = None,
    defensive_symbols: set[str] | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, list[dict[str, Any]]]:
    """Run stateful WFO carrying cash, positions, and rank-buffer state across folds."""
    eq, ords, decs, folds, _ = run_stateful_wfo_with_ledger(
        bars,
        costs,
        param_grid,
        train_days=train_days,
        test_days=test_days,
        retry_rejected=retry_rejected,
        risk_symbols=risk_symbols,
        defensive_symbols=defensive_symbols,
    )
    return eq, ords, decs, folds


def run_ablation(
    bars: pl.DataFrame,
    costs: Costs,
    *,
    retry_rejected: bool = True,
) -> list[dict[str, Any]]:
    """Single-factor sequential ablation comparing strategy enhancements cleanly."""
    variants: list[tuple[str, RotationConfig]] = [
        (
            "1_baseline_5d_top1",
            RotationConfig(
                momentum_window=20,
                ma_window=20,
                top_k=1,
                rebalance_days=5,
                rank_buffer=0,
                score_mode="return",
                weighting_mode="equal",
                target_vol=None,
            ),
        ),
        (
            "2_low_freq_20d",
            RotationConfig(
                momentum_window=20,
                ma_window=60,
                top_k=2,
                rebalance_days=20,
                rank_buffer=0,
                score_mode="return",
                weighting_mode="equal",
                target_vol=None,
            ),
        ),
        (
            "3_rank_buffer_1",
            RotationConfig(
                momentum_window=20,
                ma_window=60,
                top_k=2,
                rebalance_days=20,
                rank_buffer=1,
                score_mode="return",
                weighting_mode="equal",
                target_vol=None,
            ),
        ),
        (
            "4_score_slope_r2",
            RotationConfig(
                momentum_window=20,
                ma_window=60,
                top_k=2,
                rebalance_days=20,
                rank_buffer=1,
                score_mode="slope_r2",
                weighting_mode="equal",
                target_vol=None,
            ),
        ),
        (
            "5_inv_vol_weight",
            RotationConfig(
                momentum_window=20,
                ma_window=60,
                top_k=2,
                rebalance_days=20,
                rank_buffer=1,
                score_mode="slope_r2",
                weighting_mode="inv_vol",
                vol_window=20,
                target_vol=None,
            ),
        ),
        (
            "6_target_vol_12pct",
            RotationConfig(
                momentum_window=20,
                ma_window=60,
                top_k=2,
                rebalance_days=20,
                rank_buffer=1,
                score_mode="slope_r2",
                weighting_mode="inv_vol",
                vol_window=20,
                target_vol=0.12,
                excess_to="cash",
            ),
        ),
    ]
    rows: list[dict[str, Any]] = []
    for name, cfg in variants:
        eq, ords, _ = run_stateful_backtest(
            bars, costs, cfg, retry_rejected=retry_rejected
        )
        m = compute_metrics(
            eq, ords, benchmark_bars=bars, benchmark_symbol=costs.benchmark
        )
        rows.append(
            {
                "variant": name,
                "total_return": m["total_return"],
                "cagr": m["cagr"],
                "sharpe": m["sharpe"],
                "max_drawdown": m["max_drawdown"],
                "calmar": m["calmar"],
                "annual_turnover": m["annual_turnover"],
                "filled_orders": m["filled_orders"],
                "benchmark_cagr": m["benchmark_cagr"],
                "excess_cagr": m["excess_cagr"],
            }
        )
    return rows


def run_capital_stress(
    bars: pl.DataFrame,
    costs: Costs,
    cfg: RotationConfig,
    *,
    capitals: tuple[int, ...] = (500, 1000, 5000, 10000, 100000),
    retry_rejected: bool = True,
) -> list[dict[str, Any]]:
    """Test whole-share executability, cash utilization, and return across capital sizes."""
    results: list[dict[str, Any]] = []
    for cap in capitals:
        c = replace(costs, initial_cash=Decimal(str(cap)))
        eq, ords, decs = run_stateful_backtest(
            bars, c, cfg, retry_rejected=retry_rejected
        )
        m = compute_metrics(eq, ords)
        invested_ratio = (
            eq.with_columns(
                invested=(pl.col("equity") - pl.col("cash")) / pl.col("equity")
            )["invested"].mean()
        )
        target_invested = (
            decs.group_by("date")
            .agg(pl.col("target_weight").sum().alias("tw"))["tw"]
            .mean()
        )
        results.append(
            {
                "initial_cash": cap,
                "final_equity": m["final_equity"],
                "total_return": m["total_return"],
                "cagr": m["cagr"],
                "sharpe": m["sharpe"],
                "max_drawdown": m["max_drawdown"],
                "filled_orders": m["filled_orders"],
                "avg_invested_pct": float(invested_ratio or 0.0),
                "avg_target_pct": float(target_invested or 0.0),
                "avg_cash_drag_pct": float(
                    max(0.0, float(target_invested or 0.0) - float(invested_ratio or 0.0))
                ),
            }
        )
    return results
