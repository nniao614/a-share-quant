"""Run US ETF data fetch, ablation, stateful WFO, capital stress, or Alpaca Paper sync."""

from __future__ import annotations

import argparse
import json
from datetime import date, timedelta
from math import sin
from pathlib import Path

import polars as pl
import yaml

from src.backtest_event.engine import Costs
from src.backtest_event.ledger import PortfolioLedger, run_stateful_backtest
from src.backtest_event.metrics import compute_metrics, format_metrics, yearly_breakdown
from src.backtest_vec.stateful_wfo import (
    run_ablation,
    run_capital_stress,
    run_stateful_wfo_with_ledger,
)
from src.data_pipeline.bars import validate
from src.data_pipeline.us_etf_fetcher import fetch_us_etf_universe
from src.factors.us_etf_strategy import RotationConfig, validate_roles

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/us_etf_settings.yaml"
DEFAULT_UNIVERSE = ROOT / "configs/universe_us_etf.yaml"


def _attach_benchmark(
    eq_df: pl.DataFrame, bars: pl.DataFrame, benchmark_symbol: str
) -> pl.DataFrame:
    bench = (
        bars.filter(pl.col("symbol") == benchmark_symbol)
        .select(
            "date",
            pl.col("close").alias("benchmark_close"),
            pl.col("hfq_close").alias("benchmark_hfq_close"),
        )
        .sort("date")
    )
    if bench.is_empty():
        return eq_df
    return eq_df.join(bench, on="date", how="left")


def _load_universe_symbols(universe_path: Path) -> list[str]:
    if not universe_path.exists():
        return []
    raw = yaml.safe_load(universe_path.read_text(encoding="utf8"))
    return [str(item["symbol"]) for item in raw.get("etfs", [])]


def demo() -> pl.DataFrame:
    """Offline 4-ETF sparse synthetic panel (2-decimal ticks, null limits, dividends)."""
    start = date(2023, 1, 2)
    days = [start + timedelta(days=i) for i in range(210) if i % 7 < 5]
    rows: list[tuple] = []
    specs = [
        ("SPY", "risk", "us_large", 0, 0.0008, 0.012, 40),
        ("QQQ", "risk", "us_tech", 20, 0.0012, 0.018, None),
        ("GLD", "defensive", "commodity", 0, 0.0005, 0.006, None),
        ("SHY", "defensive", "short_bond", 0, 0.0002, 0.001, 50),
    ]
    for symbol, role, category, offset, drift, amp, div_idx in specs:
        prev_close = 100.00
        adj = 1.0
        for idx in range(offset, len(days)):
            d = days[idx]
            ex_div = 0.50 if (div_idx is not None and idx == div_idx) else 0.0
            if ex_div > 0.0:
                adj *= prev_close / max(prev_close - ex_div, 0.1)
            open_px = round(prev_close * (1.0 + 0.001 * sin(idx)), 2)
            close_px = round(max(10.0, prev_close * (1.0 + drift + amp * sin(idx / 6.0))), 2)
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
                    None,
                    None,
                    adj,
                    ex_div,
                    1.0,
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
            "split_ratio": pl.Float64,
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
    mode.add_argument("--paper-plan", action="store_true")
    mode.add_argument("--paper-execute", action="store_true")
    mode.add_argument("--paper-reconcile", action="store_true")

    parser.add_argument("--out", type=Path, default=Path("data/us_out"))
    parser.add_argument("--bars", type=Path, default=Path("data/us_etf_bars.parquet"))
    parser.add_argument("--paper-dir", type=Path, default=Path("data/paper"))
    parser.add_argument("--plan-id", type=str, default=None)
    parser.add_argument("--submit", action="store_true", help="Actually submit Alpaca paper orders")
    parser.add_argument("--deploy-config", type=Path, default=None, help="Frozen deploy YAML/JSON")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--universe", type=Path, default=DEFAULT_UNIVERSE)
    parser.add_argument("--start", type=str, default=None)
    parser.add_argument("--end", type=str, default=None)

    parser.add_argument("--window", type=int, default=20)
    parser.add_argument("--ma-window", type=int, default=60)
    parser.add_argument("--top", type=int, default=2)
    parser.add_argument("--rebalance-days", type=int, default=20)
    parser.add_argument("--rank-buffer", type=int, default=1)
    parser.add_argument("--score-mode", type=str, default="slope_r2")
    parser.add_argument("--weighting-mode", type=str, default="inv_vol")
    parser.add_argument("--vol-window", type=int, default=20)
    parser.add_argument("--target-vol", type=float, default=None)
    parser.add_argument("--retry-rejected", action="store_true")

    parser.add_argument("--ablation", action="store_true")
    parser.add_argument("--wfo", action="store_true")
    parser.add_argument("--capital-stress", action="store_true")
    parser.add_argument("--holdout-start", type=str, default="2024-01-01")
    parser.add_argument("--train-days", type=int, default=504)
    parser.add_argument("--test-days", type=int, default=126)
    args = parser.parse_args()

    if args.fetch:
        meta_path = Path(f"{args.out}.meta.json")
        panel, prov = fetch_us_etf_universe(
            args.universe,
            start_date=args.start,
            end_date=args.end,
            meta_out=meta_path,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        panel.write_parquet(args.out)
        print(f"Saved {panel.height} rows -> {args.out} (meta -> {meta_path})")
        for sym, info in prov["per_symbol"].items():
            print(
                f"  {sym}: rows={info['rows']} {info['start']}..{info['end']} "
                f"basis={info['price_basis']} divs={info['dividends_count']} "
                f"splits={info['splits_count']} max_ret_diff={info['max_adj_close_ret_diff']}"
            )
        return

    cfg = RotationConfig(
        momentum_window=args.window,
        ma_window=args.ma_window,
        top_k=args.top,
        rebalance_days=args.rebalance_days,
        rank_buffer=args.rank_buffer,
        score_mode=args.score_mode,
        weighting_mode=args.weighting_mode,
        vol_window=args.vol_window,
        target_vol=args.target_vol,
    )

    if args.paper_plan or args.paper_execute or args.paper_reconcile:
        from dotenv import load_dotenv

        from src.execution.alpaca_paper import (
            AlpacaPaperBroker,
            PaperDeployConfig,
            PaperRiskConfig,
            execute_open_window,
            load_deploy_config,
            plan_after_close,
            reconcile_close,
        )

        load_dotenv()
        deploy_cfg: PaperDeployConfig | None = None
        if args.deploy_config is not None:
            deploy_cfg = load_deploy_config(args.deploy_config)
            if args.paper_execute and args.submit and not deploy_cfg.approved:
                raise RuntimeError(
                    f"deploy config {args.deploy_config} has approved=false; refusing --submit"
                )
            cfg = deploy_cfg.rotation

        universe_syms = (
            list(deploy_cfg.universe_symbols)
            if deploy_cfg and deploy_cfg.universe_symbols
            else _load_universe_symbols(args.universe)
        )
        strategy_id = deploy_cfg.strategy_id if deploy_cfg else "us_etf_rotation"
        risk_cfg = deploy_cfg.risk if deploy_cfg else PaperRiskConfig()

        broker = AlpacaPaperBroker()
        if args.paper_plan:
            bars = validate(pl.read_parquet(args.bars), price_decimals=2, require_dense=False)
            anchor = (
                date.fromisoformat(deploy_cfg.rebalance_anchor_date)
                if deploy_cfg and deploy_cfg.rebalance_anchor_date
                else None
            )
            res = plan_after_close(
                bars,
                cfg,
                broker,
                args.paper_dir,
                universe_symbols=universe_syms or None,
                strategy_id=strategy_id,
                config_hash=deploy_cfg.config_hash() if deploy_cfg else None,
                rebalance_anchor_date=anchor,
                retry_rejected=deploy_cfg.retry_rejected if deploy_cfg else args.retry_rejected,
            )
        elif args.paper_execute:
            res = execute_open_window(
                args.plan_id,
                broker,
                args.paper_dir,
                submit=args.submit,
                risk=risk_cfg,
                strategy_id=strategy_id,
                universe_symbols=universe_syms or None,
            )
        else:
            bars_opt = (
                validate(pl.read_parquet(args.bars), price_decimals=2, require_dense=False)
                if args.bars.exists()
                else None
            )
            res = reconcile_close(
                broker,
                args.paper_dir,
                bars=bars_opt,
                plan_id=args.plan_id,
                strategy_id=strategy_id,
            )
        print(json.dumps(res, indent=2, ensure_ascii=False, default=str))
        return

    costs = Costs(**yaml.safe_load(args.config.read_text(encoding="utf8")))
    bars = validate(
        demo() if args.demo else pl.read_parquet(args.input),
        price_decimals=costs.price_decimals,
        require_dense=False,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    holdout_d = date.fromisoformat(args.holdout_start) if args.holdout_start else None

    if args.ablation:
        pre_bars = (
            bars.filter(pl.col("date") < holdout_d) if holdout_d is not None else bars
        )
        rows = run_ablation(pre_bars, costs, retry_rejected=True)
        (args.out / "ablation.json").write_text(
            json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf8"
        )
        for r in rows:
            sh = f"{r['sharpe']:.2f}" if r["sharpe"] is not None else "N/A"
            cal = f"{r['calmar']:.2f}" if r["calmar"] is not None else "N/A"
            print(
                f"{r['variant']:20s} | Ret={r['total_return']*100:6.2f}% | "
                f"CAGR={r['cagr']*100:5.2f}% | MaxDD={r['max_drawdown']*100:6.2f}% | "
                f"Sharpe={sh} | Calmar={cal} | Turn={r['annual_turnover']:.2f}x"
            )
        return

    if args.capital_stress:
        pre_bars = (
            bars.filter(pl.col("date") < holdout_d) if holdout_d is not None else bars
        )
        rows = run_capital_stress(pre_bars, costs, cfg, retry_rejected=True)
        (args.out / "capital_stress.json").write_text(
            json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf8"
        )
        for r in rows:
            print(
                f"Cap=${r['initial_cash']:6d} | Final=${r['final_equity']:10,.2f} | "
                f"CAGR={r['cagr']*100:5.2f}% | Invested={r['avg_invested_pct']*100:5.1f}% | "
                f"Drag={r['avg_cash_drag_pct']*100:4.1f}% | Orders={r['filled_orders']}"
            )
        return

    if args.wfo:
        pre_bars = (
            bars.filter(pl.col("date") < holdout_d) if holdout_d is not None else bars
        )
        # Small disciplined grid: only window & target_vol, keeping structure fixed.
        grid = [
            RotationConfig(
                momentum_window=mw,
                ma_window=args.ma_window,
                top_k=args.top,
                rebalance_days=args.rebalance_days,
                rank_buffer=args.rank_buffer,
                score_mode=args.score_mode,
                weighting_mode=args.weighting_mode,
                vol_window=args.vol_window,
                target_vol=tv,
            )
            for mw in (20, 40, 60)
            for tv in (None, 0.12)
        ]
        equity, orders, decisions, folds, oos_ledger = run_stateful_wfo_with_ledger(
            pre_bars,
            costs,
            grid,
            train_days=args.train_days,
            test_days=args.test_days,
            retry_rejected=True,
        )
        equity = _attach_benchmark(equity, pre_bars, costs.benchmark)
        metrics = compute_metrics(
            equity, orders, benchmark_bars=pre_bars, benchmark_symbol=costs.benchmark
        )
        yr_rows = yearly_breakdown(
            equity, benchmark_bars=pre_bars, benchmark_symbol=costs.benchmark
        )
        equity.write_parquet(args.out / "equity.parquet")
        orders.write_parquet(args.out / "orders.parquet")
        decisions.write_parquet(args.out / "decisions.parquet")
        (args.out / "wfo_folds.json").write_text(
            json.dumps(folds, indent=2, ensure_ascii=False), encoding="utf8"
        )
        (args.out / "yearly_breakdown.json").write_text(
            json.dumps(yr_rows, indent=2, ensure_ascii=False), encoding="utf8"
        )
        (args.out / "metrics.json").write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf8"
        )

        last_fold = folds[-1]
        final_cfg = RotationConfig(
            momentum_window=last_fold["momentum_window"],
            ma_window=last_fold["ma_window"],
            top_k=last_fold["top_k"],
            rebalance_days=last_fold["rebalance_days"],
            rank_buffer=last_fold["rank_buffer"],
            score_mode=last_fold["score_mode"],
            weighting_mode=last_fold["weighting_mode"],
            vol_window=args.vol_window,
            target_vol=last_fold["target_vol"],
        )
        from src.execution.alpaca_paper import PaperDeployConfig, PaperRiskConfig, save_deploy_config

        universe_syms = sorted(bars["symbol"].unique().to_list())
        save_deploy_config(
            PaperDeployConfig(
                strategy_id="us_etf_rotation",
                strategy_version="wfo_candidate",
                universe_symbols=tuple(universe_syms),
                rotation=final_cfg,
                risk=PaperRiskConfig(budget_cap=float(costs.initial_cash)),
                retry_rejected=True,
                rebalance_anchor_date=last_fold["test_start"],
                approved=False,
            ),
            args.out / "frozen_deploy_candidate.json",
        )

        print(f"=== WFO OOS ({len(folds)} folds) ===")
        print(format_metrics(metrics))

        if holdout_d is not None and bars.filter(pl.col("date") >= holdout_d).height > 0:
            r_set, d_set = validate_roles(bars)
            hold_bars = bars.filter(pl.col("date") >= holdout_d).sort("date", "symbol")

            # Mode 1: Cold-start holdout (warm history pre-holdout, start from 100% cash)
            cold_ledger = PortfolioLedger(
                costs,
                retry_rejected=True,
                risk_symbols=r_set,
                defensive_symbols=d_set,
            )
            for group in bars.sort("date", "symbol").partition_by("date", maintain_order=True):
                d = group["date"][0]
                rows = {row["symbol"]: row for row in group.iter_rows(named=True)}
                if d < holdout_d:
                    cold_ledger.warm_history(d, rows)
                    cold_ledger.day_idx += 1
                else:
                    cold_ledger.step_day(
                        d,
                        rows,
                        final_cfg,
                        fold_id=last_fold["fold"],
                        config_hash=last_fold.get("config_hash", ""),
                    )
            h_eq, h_ord, _ = cold_ledger.to_frames()
            h_eq = _attach_benchmark(h_eq, hold_bars, costs.benchmark)
            h_m = compute_metrics(
                h_eq,
                h_ord,
                benchmark_bars=hold_bars,
                benchmark_symbol=costs.benchmark,
            )
            h_m["startup_mode"] = "cold_start"
            h_eq.write_parquet(args.out / "holdout_equity.parquet")
            h_ord.write_parquet(args.out / "holdout_orders.parquet")
            (args.out / "holdout_metrics.json").write_text(
                json.dumps(h_m, indent=2, ensure_ascii=False), encoding="utf8"
            )
            print("\n=== UNTOUCHED HOLDOUT (cold_start) ===")
            print(format_metrics(h_m))

            # Mode 2: Carryover holdout inheriting final WFO OOS ledger cash, positions, and rank buffer
            n_eq_before = len(oos_ledger.equity_rows)
            n_ord_before = len(oos_ledger.order_rows)
            for group in hold_bars.partition_by("date", maintain_order=True):
                d = group["date"][0]
                rows = {row["symbol"]: row for row in group.iter_rows(named=True)}
                oos_ledger.step_day(
                    d,
                    rows,
                    final_cfg,
                    fold_id=last_fold["fold"],
                    config_hash=last_fold.get("config_hash", ""),
                )
            full_eq, full_ord, _ = oos_ledger.to_frames()
            carry_eq = (
                full_eq.slice(max(0, n_eq_before - 1))
                .with_columns(
                    prior_equity=pl.col("equity").shift(1),
                    prior_date=pl.col("date").shift(1),
                )
                .slice(1)
            )
            carry_eq = _attach_benchmark(carry_eq, hold_bars, costs.benchmark)
            carry_ord = full_ord.slice(n_ord_before)
            carry_m = compute_metrics(
                carry_eq,
                carry_ord,
                benchmark_bars=hold_bars,
                benchmark_symbol=costs.benchmark,
            )
            carry_m["startup_mode"] = "carryover"
            carry_eq.write_parquet(args.out / "holdout_carryover_equity.parquet")
            carry_ord.write_parquet(args.out / "holdout_carryover_orders.parquet")
            (args.out / "holdout_carryover_metrics.json").write_text(
                json.dumps(carry_m, indent=2, ensure_ascii=False), encoding="utf8"
            )
            print("\n=== UNTOUCHED HOLDOUT (carryover from WFO) ===")
            print(format_metrics(carry_m))
        return

    equity, orders, decisions = run_stateful_backtest(
        bars, costs, cfg, retry_rejected=args.retry_rejected
    )
    metrics = compute_metrics(
        equity, orders, benchmark_bars=bars, benchmark_symbol=costs.benchmark
    )
    equity.write_parquet(args.out / "equity.parquet")
    orders.write_parquet(args.out / "orders.parquet")
    decisions.write_parquet(args.out / "decisions.parquet")
    (args.out / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf8"
    )
    print(format_metrics(metrics))


if __name__ == "__main__":
    main()
