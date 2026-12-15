"""Run a single index timing experiment. See src.run_stocks for share replay."""

import argparse
from datetime import date, timedelta
from math import sin
from pathlib import Path

import polars as pl

from src.backtest_vec.index import metrics, replay_index


def demo() -> pl.DataFrame:
    start = date(2024, 1, 1)
    days = [start + timedelta(days=i) for i in range(420) if i % 7 < 5]
    close = [3000 + 0.5 * i + 100 * sin(i / 10) for i in range(len(days))]
    return pl.DataFrame({"date": days, "open": [close[0], *close[:-1]], "close": close})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true")
    source.add_argument("--input", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--window", type=int, default=20)
    parser.add_argument("--cost-bps", type=float, default=0)
    parser.add_argument("--sessions", type=int, default=252)
    args = parser.parse_args()
    bars = demo() if args.demo else pl.read_parquet(args.input)
    curve = replay_index(bars, args.window, args.cost_bps)
    summary = metrics(curve, args.sessions).with_columns(
        window=pl.lit(args.window),
        cost_bps=pl.lit(float(args.cost_bps)),
        sessions=pl.lit(args.sessions),
        demo_mode=pl.lit(args.demo),
    )
    args.out.mkdir(parents=True, exist_ok=False)
    curve.write_parquet(args.out / "equity.parquet")
    summary.write_parquet(args.out / "metrics.parquet")
    print(
        summary.select(
            "series",
            "total_return",
            "annual_return",
            "sharpe",
            "max_drawdown",
            "calmar",
            "total_turnover",
        )
    )


if __name__ == "__main__":
    main()
