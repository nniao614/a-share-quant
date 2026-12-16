"""Performance and benchmark metrics for event-driven backtest results."""

from math import sqrt
from typing import Any

import polars as pl


def _max_drawdown(nav: pl.Series) -> float:
    if nav.is_empty():
        return 0.0
    return float((nav / nav.cum_max() - 1.0).min())


def compute_metrics(
    equity: pl.DataFrame,
    orders: pl.DataFrame,
    *,
    benchmark_bars: pl.DataFrame | None = None,
    benchmark_symbol: str = "510300",
    sessions: int = 252,
    rf: float = 0.02,
) -> dict[str, Any]:
    """Compute portfolio return, risk, cost, and benchmark excess metrics."""
    if equity.is_empty():
        raise ValueError("equity curve is empty")
    eq = equity.sort("date")
    dates = eq["date"].to_list()
    nav = eq["equity"].cast(pl.Float64)
    n = len(nav)
    baseline_date = dates[0]
    if "prior_equity" in eq.columns:
        baseline_date = eq["prior_date"][0]
        nav = pl.concat([eq["prior_equity"].head(1).cast(pl.Float64), nav])
    if sessions <= 0 or nav.min() <= 0 or not nav.is_finite().all():
        raise ValueError("invalid sessions or equity")
    total_return = float(nav[-1] / nav[0] - 1.0)
    years = max((len(nav) - 1) / sessions, 1.0 / sessions)
    cagr = float((nav[-1] / nav[0]) ** (1.0 / years) - 1.0) if nav[0] > 0 else 0.0
    max_dd = _max_drawdown(nav)

    daily = nav.pct_change().slice(1)
    if len(daily) > 1:
        vol = float(daily.std() * sqrt(sessions))
        daily_rf = rf / sessions
        excess_daily_mean = float(daily.mean()) - daily_rf
        std_daily = float(daily.std())
        sharpe = (
            float(excess_daily_mean * sqrt(sessions) / std_daily)
            if std_daily > 1e-12
            else None
        )
        win_rate = float((daily > 0).mean())
    else:
        vol = 0.0
        sharpe = None
        win_rate = 0.0

    calmar = float(cagr / abs(max_dd)) if max_dd < -1e-12 else None

    filled = orders.filter(pl.col("status") == "filled")
    rejected = orders.filter(pl.col("status") != "filled")
    total_commission = float(filled["commission"].sum()) if filled.height else 0.0
    total_tax = float(filled["tax"].sum()) if filled.height else 0.0

    if filled.height:
        traded_notional = float((filled["price"].abs() * filled["delta"].abs()).sum())
        avg_equity = float(nav.mean())
        annual_turnover = (
            float(traded_notional / avg_equity / years) if avg_equity > 0 else 0.0
        )
    else:
        annual_turnover = 0.0

    result: dict[str, Any] = {
        "start_date": dates[0].isoformat(),
        "end_date": dates[-1].isoformat(),
        "trading_days": n,
        "initial_equity": float(nav[0]),
        "final_equity": float(nav[-1]),
        "total_return": total_return,
        "cagr": cagr,
        "annual_volatility": vol,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "calmar": calmar,
        "daily_win_rate": win_rate,
        "filled_orders": int(filled.height),
        "rejected_orders": int(rejected.height),
        "total_commission": round(total_commission, 2),
        "total_tax": round(total_tax, 2),
        "annual_turnover": annual_turnover,
        "benchmark_symbol": None,
        "benchmark_total_return": None,
        "benchmark_cagr": None,
        "benchmark_max_drawdown": None,
        "excess_return": None,
        "excess_cagr": None,
    }

    if benchmark_bars is not None and not benchmark_bars.is_empty():
        bench = (
            benchmark_bars.filter(
                (pl.col("symbol") == benchmark_symbol)
                & (pl.col("date") >= baseline_date)
                & (pl.col("date") <= dates[-1])
            )
            .sort("date")
            .select("date", "hfq_close")
        )
        expected = [baseline_date, *dates] if "prior_equity" in eq.columns else dates
        if bench.height >= 2 and bench["date"].to_list() == expected:
            b_nav = bench["hfq_close"].cast(pl.Float64)
            b_years = max((bench.height - 1) / sessions, 1.0 / sessions)
            b_ret = float(b_nav[-1] / b_nav[0] - 1.0)
            b_cagr = float((b_nav[-1] / b_nav[0]) ** (1.0 / b_years) - 1.0)
            b_dd = _max_drawdown(b_nav)
            result["benchmark_symbol"] = benchmark_symbol
            result["benchmark_total_return"] = b_ret
            result["benchmark_cagr"] = b_cagr
            result["benchmark_max_drawdown"] = b_dd
            result["excess_return"] = total_return - b_ret
            result["excess_cagr"] = cagr - b_cagr

    return result


def format_metrics(metrics: dict[str, Any]) -> str:
    """Format a metrics dictionary into a readable CLI summary table."""

    def pct(v: float | None) -> str:
        return "N/A" if v is None else f"{v * 100:.2f}%"

    def num(v: float | None) -> str:
        return "N/A" if v is None else f"{v:.2f}"

    lines = [
        f"Period          : {metrics['start_date']} -> {metrics['end_date']} ({metrics['trading_days']} days)",
        f"Equity          : {metrics['initial_equity']:,.2f} -> {metrics['final_equity']:,.2f}",
        f"Total Return    : {pct(metrics['total_return'])}",
        f"CAGR            : {pct(metrics['cagr'])}",
        f"Annual Vol      : {pct(metrics['annual_volatility'])}",
        f"Sharpe (rf=2%)  : {num(metrics['sharpe'])}",
        f"Max Drawdown    : {pct(metrics['max_drawdown'])}",
        f"Calmar          : {num(metrics['calmar'])}",
        f"Daily Win Rate  : {pct(metrics['daily_win_rate'])}",
        f"Orders          : {metrics['filled_orders']} filled, {metrics['rejected_orders']} rejected",
        f"Costs           : comm={metrics['total_commission']:.2f}, tax={metrics['total_tax']:.2f}",
        f"Annual Turnover : {metrics['annual_turnover']:.2f}x",
    ]
    if metrics.get("benchmark_symbol"):
        lines.extend(
            [
                (
                    f"Benchmark ({metrics['benchmark_symbol']}): "
                    f"Ret={pct(metrics['benchmark_total_return'])}, "
                    f"CAGR={pct(metrics['benchmark_cagr'])}, "
                    f"MaxDD={pct(metrics['benchmark_max_drawdown'])}"
                ),
                f"Excess vs Bench : Ret={pct(metrics['excess_return'])}, CAGR={pct(metrics['excess_cagr'])}",
            ]
        )
    return "\n".join(lines)


def yearly_breakdown(
    equity: pl.DataFrame,
    *,
    benchmark_bars: pl.DataFrame | None = None,
    benchmark_symbol: str = "SPY",
) -> list[dict[str, Any]]:
    """Compute per-calendar-year return and max drawdown vs aligned benchmark."""
    if equity.is_empty():
        return []
    eq = equity.sort("date").with_columns(year=pl.col("date").dt.year())
    years = eq["year"].unique().sort().to_list()
    rows: list[dict[str, Any]] = []
    prev_end_equity: float | None = (
        float(eq["prior_equity"][0]) if "prior_equity" in eq.columns else None
    )
    prev_end_date = eq["prior_date"][0] if "prior_date" in eq.columns else None

    for yr in years:
        sub = eq.filter(pl.col("year") == yr)
        nav = sub["equity"].cast(pl.Float64)
        base_eq = prev_end_equity if prev_end_equity is not None else float(nav[0])
        full_nav = (
            pl.concat([pl.Series([base_eq], dtype=pl.Float64), nav])
            if prev_end_equity is not None
            else nav
        )
        ret = float(full_nav[-1] / full_nav[0] - 1.0)
        dd = _max_drawdown(full_nav)

        bench_ret: float | None = None
        bench_dd: float | None = None
        if benchmark_bars is not None and not benchmark_bars.is_empty():
            b_start = prev_end_date if prev_end_date is not None else sub["date"][0]
            b_end = sub["date"][-1]
            bench = (
                benchmark_bars.filter(
                    (pl.col("symbol") == benchmark_symbol)
                    & pl.col("date").is_between(b_start, b_end)
                )
                .sort("date")
                .select("hfq_close")
            )
            if bench.height >= 2:
                b_nav = bench["hfq_close"].cast(pl.Float64)
                bench_ret = float(b_nav[-1] / b_nav[0] - 1.0)
                bench_dd = _max_drawdown(b_nav)

        rows.append(
            {
                "year": int(yr),
                "days": sub.height,
                "return": ret,
                "max_drawdown": dd,
                "benchmark_return": bench_ret,
                "benchmark_max_drawdown": bench_dd,
                "excess_return": (
                    (ret - bench_ret) if bench_ret is not None else None
                ),
            }
        )
        prev_end_equity = float(nav[-1])
        prev_end_date = sub["date"][-1]
    return rows

