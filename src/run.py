import argparse
from datetime import date, timedelta
from pathlib import Path

import polars as pl
import yaml

from src.backtest_event.engine import Costs, replay
from src.data_pipeline.bars import validate
from src.factors.momentum import momentum_targets

CONFIG = Path(__file__).resolve().parents[1] / "configs/settings.yaml"


def demo() -> pl.DataFrame:
    start = date(2025, 3, 3)
    days = [start + timedelta(days=i) for i in range(19) if i % 7 < 5]
    rows = []
    for symbol, sign in [("A", 1), ("B", -1)]:
        prev = 10.0
        for i, d in enumerate(days):
            close = round(10 + sign * min(i, 14 - i) * 0.2, 2)
            rows.append(
                (
                    d,
                    symbol,
                    False,
                    False,
                    False,
                    prev,
                    close,
                    close * 2,
                    round(prev * 1.1, 2),
                    round(prev * 0.9, 2),
                )
            )
            prev = close
    return pl.DataFrame(
        rows,
        schema=[
            "date",
            "symbol",
            "suspended",
            "is_st",
            "delisted",
            "open",
            "close",
            "hfq_close",
            "upper",
            "lower",
        ],
        orient="row",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true")
    source.add_argument("--input", type=Path)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--top", type=int, default=2)
    args = parser.parse_args()
    costs = Costs(**yaml.safe_load(args.config.read_text(encoding="utf8")))
    bars = validate(demo() if args.demo else pl.read_parquet(args.input))
    signals = momentum_targets(bars, args.window, args.top)
    equity, orders = replay(signals, costs)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, df in [("signals", signals), ("equity", equity), ("orders", orders)]:
        df.write_parquet(args.out / f"{name}.parquet")
    print(equity.tail(1), orders.group_by("status").len())


if __name__ == "__main__":
    main()
