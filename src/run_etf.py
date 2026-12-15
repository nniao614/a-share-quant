"""Run A-share exchange-traded ETF fetch, rotation baseline, or WFO backtest."""

import argparse
import json
from datetime import date, timedelta
from math import sin
from pathlib import Path

import polars as pl
import yaml

from src.backtest_event.engine import Costs, replay
from src.backtest_event.metrics import compute_metrics, format_metrics
from src.backtest_vec.wfo import run_wfo
from src.data_pipeline.bars import validate
from src.data_pipeline.etf_fetcher import fetch_etf_universe
from src.factors.etf_rotation import etf_rotation_weights

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/etf_settings.yaml"
DEFAULT_UNIVERSE = ROOT / "configs/universe_etf.yaml"


def demo() -> pl.DataFrame:
    """Offline 3-ETF sparse panel (2 risk + 1 defensive, 3-decimal ticks, dividend)."""
    start = date(2023, 1, 2)
    days = [start + timedelta(days=i) for i in range(180) if i % 7 < 5]
    rows: list[tuple] = []
    specs = [
        ("510300", "risk", "broad", 0, 0.0012, 0.02, 40),
        ("510500", "risk", "broad", 25, -0.0005, 0.03, None),
        ("518880", "defensive", "commodity", 0, 0.0006, 0.005, None),
    ]
    for symbol, role, category, start_idx, drift, amp, div_idx in specs:
        prev_close = 3.500
        adj = 1.0
        for idx in range(start_idx, len(days)):
            d = days[idx]
            is_first = idx == start_idx
            prev_adj = adj
            ex_div = 0.050 if (div_idx is not None and idx == div_idx) else 0.0
            if ex_div > 0:
                ex_ref = max(prev_close - ex_div, 0.1)
                adj *= prev_close / ex_ref
            ref_prev = prev_close * (prev_adj / adj)
            step = 1.0 + drift + amp * sin(idx / 6.0)
            open_px = round(ref_prev * (1.0 + 0.001 * sin(idx)), 3)
            close_px = round(max(0.500, ref_prev * step), 3)
            upper = None if is_first else round(ref_prev * 1.10, 3)
            lower = None if is_first else round(ref_prev * 0.90, 3)
            if upper is not None and lower is not None:
                open_px = min(max(open_px, lower), upper)
                close_px = min(max(close_px, lower), upper)
            rows.append(
                (
                    d,
                    symbol,
                    False,
                    False,
                    False,
                    open_px,
                    close_px,
                    close_px * adj,
                    upper,
                    lower,
                    adj,
                    ex_div,
                    role,
                    category,
                )
            )
            prev_close = close_px
    return pl.DataFrame(
        rows,
        schema={
            "date": pl.Date,
            "symbol": pl.String,
            "suspended": pl.Boolean,
            "is_st": pl.Boolean,
            "delisted": pl.Boolean,
            "open": pl.Float64,
            "close": pl.Float64,
            "hfq_close": pl.Float64,
            "upper": pl.Float64,
            "lower": pl.Float64,
            "adj_factor": pl.Float64,
            "cash_dividend": pl.Float64,
            "role": pl.String,
            "category": pl.String,
        },
        orient="row",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true")
    mode.add_argument("--fetch", action="store_true")
    mode.add_argument("--input", type=Path)

    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--universe", type=Path, default=DEFAULT_UNIVERSE)
    parser.add_argument("--start", type=str, default=None)
    parser.add_argument("--end", type=str, default=None)

    parser.add_argument("--window", type=int, default=20)
    parser.add_argument("--ma-window", type=int, default=20)
    parser.add_argument("--top", type=int, default=1)
    parser.add_argument("--rebalance-days", type=int, default=5)
    parser.add_argument(
        "--retry-rejected",
        action="store_true",
        help="Retry blocked ETF orders until filled or replaced",
    )
    parser.add_argument("--wfo", action="store_true")
    parser.add_argument("--train-days", type=int, default=504)
    parser.add_argument("--test-days", type=int, default=126)
    args = parser.parse_args()

    if args.fetch:
        panel = fetch_etf_universe(
            args.universe, start_date=args.start, end_date=args.end
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        panel.write_parquet(args.out)
        summary = (
            panel.group_by("symbol", "role")
            .agg(
                pl.len().alias("rows"),
                pl.col("date").min().alias("start"),
                pl.col("date").max().alias("end"),
                pl.col("upper").null_count().alias("null_limits"),
            )
            .sort("symbol")
        )
        print(f"Saved {panel.height} rows -> {args.out}")
        print(summary)
        return

    costs = Costs(**yaml.safe_load(args.config.read_text(encoding="utf8")))
    bars = validate(
        demo() if args.demo else pl.read_parquet(args.input),
        price_decimals=costs.price_decimals,
        require_dense=False,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    if args.wfo:
        equity, orders, folds = run_wfo(
            bars,
            costs,
            train_days=args.train_days,
            retry_rejected=args.retry_rejected,
            test_days=args.test_days,
            rebalance_days=args.rebalance_days,
        )
        (args.out / "wfo_folds.json").write_text(
            json.dumps(folds, indent=2, ensure_ascii=False), encoding="utf8"
        )
        print(f"WFO completed ({len(folds)} OOS folds):")
        for f in folds:
            print(
                f"  Fold {f['fold']}: {f['test_start']}..{f['test_end']} "
                f"params=(mw={f['momentum_window']}, ma={f['ma_window']}, k={f['top_k']}) "
                f"OOS Ret={f['oos_total_return'] * 100:.2f}% MaxDD={f['oos_max_drawdown'] * 100:.2f}%"
            )
    else:
        signals = etf_rotation_weights(
            bars,
            momentum_window=args.window,
            ma_window=args.ma_window,
            top_k=args.top,
            rebalance_days=args.rebalance_days,
        )
        equity, orders = replay(signals, costs, retry_rejected=args.retry_rejected)
        signals.write_parquet(args.out / "signals.parquet")

    metrics = compute_metrics(
        equity,
        orders,
        benchmark_bars=bars,
        benchmark_symbol=costs.benchmark,
    )
    metrics["retry_rejected"] = args.retry_rejected
    metrics["rebalance_days"] = args.rebalance_days
    equity.write_parquet(args.out / "equity.parquet")
    orders.write_parquet(args.out / "orders.parquet")
    (args.out / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf8"
    )
    print(format_metrics(metrics))


if __name__ == "__main__":
    main()
