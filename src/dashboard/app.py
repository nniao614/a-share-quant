"""Read-only Streamlit + Plotly Quant Data Dashboard for US ETF & Alpaca Paper."""

from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go
import polars as pl
import streamlit as st

from src.dashboard.loader import load_dashboard_data


def _drawdown_series(values: list[float]) -> list[float]:
    peak = values[0] if values else 1.0
    out = []
    for v in values:
        if v > peak:
            peak = v
        out.append((v / peak - 1.0) * 100.0 if peak > 0 else 0.0)
    return out


def _plot_nav_and_dd(
    dates: list,
    curves: list[tuple[str, list[float], str]],
    title: str,
) -> tuple[go.Figure, go.Figure]:
    nav_fig = go.Figure()
    dd_fig = go.Figure()
    for label, vals, color in curves:
        clean = [v for v in vals if v is not None]
        if not clean or len(clean) != len(vals) or vals[0] <= 0:
            continue
        norm = [v / vals[0] for v in vals]
        dd = _drawdown_series(norm)
        nav_fig.add_trace(
            go.Scatter(x=dates, y=norm, mode="lines", name=label, line=dict(color=color, width=2))
        )
        dd_fig.add_trace(
            go.Scatter(
                x=dates,
                y=dd,
                mode="lines",
                name=label,
                fill="tozeroy",
                line=dict(color=color, width=1.5),
            )
        )
    nav_fig.update_layout(
        title=title,
        template="plotly_dark",
        yaxis_title="Normalized NAV",
        height=360,
        margin=dict(l=20, r=20, t=45, b=20),
    )
    dd_fig.update_layout(
        title="Underwater Drawdown (%)",
        template="plotly_dark",
        yaxis_title="Drawdown (%)",
        height=240,
        margin=dict(l=20, r=20, t=40, b=20),
    )
    return nav_fig, dd_fig


def main() -> None:
    st.set_page_config(
        page_title="US ETF Quant & Paper Monitor",
        layout="wide",
    )
    st.title("US ETF Quant & Alpaca Paper Monitor (Read-Only)")

    with st.sidebar:
        st.header("Data Paths (Read-Only)")
        wfo_dir = Path(st.text_input("WFO Output Dir", "data/us_wfo"))
        paper_dir = Path(st.text_input("Paper Output Dir", "data/paper"))
        meta_path = Path(st.text_input("Bars Metadata", "data/us_etf_bars.parquet.meta.json"))

    data = load_dashboard_data(wfo_dir, paper_dir, meta_path)

    # Separated alerts: Execution/Orders vs Data Freshness vs Scheduler Heartbeat vs Valuation
    if data["execution_alert"]:
        st.error(
            f"EXECUTION ALERT: status={data['last_run_status']} | "
            f"unresolved_orders={data['unresolved_orders_count']}"
        )
    if data["valuation_warnings"]:
        st.warning(f"VALUATION WARNING: {data['valuation_warnings']}")
    if data["data_stale_alert"]:
        st.warning(f"DATA FRESHNESS ALERT: market bars updated at {data['data_updated_taipei']} (>36 business hrs).")
    if data["scheduler_stale_alert"]:
        st.warning(f"SCHEDULER HEARTBEAT ALERT: last run at {data['last_run_taipei']} (>36 business hrs).")

    latest = data["latest_paper"]
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "Paper Equity",
        f"${latest['paper_equity']:,.2f}" if latest else "No Live Data",
    )
    k2.metric(
        "Shadow Equity (Total Return)",
        f"${latest['shadow_equity']:,.2f}" if latest else "No Live Data",
        delta=(
            f"Div +${latest['shadow_dividend_accrued']:,.2f}"
            if latest and latest["shadow_dividend_accrued"] > 0
            else None
        ),
    )
    k3.metric(
        "Paper Cash",
        f"${latest['paper_cash']:,.2f}" if latest else "—",
    )
    k4.metric(
        "Market Data Updated (Taipei)",
        data["data_updated_taipei"] or "N/A",
        delta="STALE" if data["data_stale_alert"] else "Fresh",
    )
    k5.metric(
        "Scheduler / Orders Health",
        "ALERT" if data["execution_alert"] else (data["last_run_status"] or "Idle"),
        delta=data["last_run_taipei"],
    )

    tab_live, tab_wfo, tab_holdout = st.tabs(
        ["Live Paper & Shadow", "Historical WFO OOS", "Untouched Holdout"]
    )

    with tab_live:
        snaps = data["snapshots"]
        if snaps is None or snaps.is_empty():
            st.info("No live Paper snapshots yet. Run `--paper-plan` / `--paper-execute` / `--paper-reconcile` to populate `data/paper/`.")
        else:
            curves = [
                ("Paper Equity (Broker)", snaps["paper_equity"].to_list(), "#38bdf8"),
                ("Shadow Equity (Total Return)", snaps["shadow_equity"].to_list(), "#34d399"),
            ]
            if (snaps["benchmark_close"] > 0).all():
                curves.append(("SPY Benchmark (Price Return)", snaps["benchmark_close"].to_list(), "#94a3b8"))
            nav_f, dd_f = _plot_nav_and_dd(snaps["date"].to_list(), curves, "Live Paper vs Shadow vs SPY (Segmented)")
            st.plotly_chart(nav_f, use_container_width=True)
            st.plotly_chart(dd_f, use_container_width=True)
            c1, c2 = st.columns(2)
            c1.json({"live_paper_metrics": data["live_paper_metrics"]})
            c2.json({"live_shadow_metrics": data["live_shadow_metrics"]})

    with tab_wfo:
        wfo_eq = data["wfo_equity"]
        wfo_m = data["wfo_metrics"]
        if wfo_eq is None or wfo_eq.is_empty():
            st.info("No historical WFO output found in `data/us_wfo`.")
        else:
            curves = [("WFO OOS Strategy (Total Return)", wfo_eq["equity"].to_list(), "#60a5fa")]
            if "benchmark_hfq_close" in wfo_eq.columns:
                curves.append(("SPY Benchmark (Total Return, hfq_close)", wfo_eq["benchmark_hfq_close"].to_list(), "#94a3b8"))
            elif "benchmark_close" in wfo_eq.columns:
                curves.append(("SPY Benchmark (Price Return)", wfo_eq["benchmark_close"].to_list(), "#94a3b8"))
            nav_f, dd_f = _plot_nav_and_dd(
                wfo_eq["date"].to_list(),
                curves,
                "Historical WFO Out-of-Sample Equity (Total Return, Pre-Holdout)",
            )
            st.plotly_chart(nav_f, use_container_width=True)
            st.plotly_chart(dd_f, use_container_width=True)
            if wfo_m:
                st.json(wfo_m)

    with tab_holdout:
        h_eq = data["holdout_equity"]
        h_m = data["holdout_metrics"]
        hc_eq = data["holdout_carryover_equity"]
        hc_m = data["holdout_carryover_metrics"]
        if h_eq is None or h_eq.is_empty():
            st.info("No untouched holdout output found.")
        else:
            curves = [("Holdout Cold-Start (Total Return)", h_eq["equity"].to_list(), "#f59e0b")]
            if hc_eq is not None and not hc_eq.is_empty() and hc_eq.height == h_eq.height:
                curves.append(("Holdout Carryover from WFO (Total Return)", hc_eq["equity"].to_list(), "#a78bfa"))
            if "benchmark_hfq_close" in h_eq.columns:
                curves.append(("SPY Benchmark (Total Return, hfq_close)", h_eq["benchmark_hfq_close"].to_list(), "#94a3b8"))
            elif "benchmark_close" in h_eq.columns:
                curves.append(("SPY Benchmark (Price Return)", h_eq["benchmark_close"].to_list(), "#94a3b8"))
            nav_f, dd_f = _plot_nav_and_dd(
                h_eq["date"].to_list(),
                curves,
                "Untouched Holdout Verification Segment (Total Return)",
            )
            st.plotly_chart(nav_f, use_container_width=True)
            st.plotly_chart(dd_f, use_container_width=True)
            c1, c2 = st.columns(2)
            if h_m:
                c1.json(h_m)
            if hc_m:
                c2.json(hc_m)

    st.subheader("Actual vs Target Positions")
    if data["positions_comparison"]:
        if not data["target_known"]:
            st.caption("Target plan unavailable -> target weights shown as UNKNOWN (never defaulted to 0%).")
        display_rows = [
            {
                **r,
                "target_weight": f"{r['target_weight']:.2%}" if r["target_weight"] is not None else "UNKNOWN",
                "drift": f"{r['drift']:+.2%}" if r["drift"] is not None else "UNKNOWN",
                "actual_weight": f"{r['actual_weight']:.2%}",
            }
            for r in data["positions_comparison"]
        ]
        st.dataframe(pl.DataFrame(display_rows), use_container_width=True)
    else:
        st.caption("No open positions recorded yet.")

    col_ord, col_run = st.columns(2)
    with col_ord:
        st.subheader("Paper Orders & Slippage (bps)")
        if data["paper_orders"] is not None and not data["paper_orders"].is_empty():
            st.dataframe(data["paper_orders"], use_container_width=True)
        else:
            st.caption("No paper orders recorded yet.")
    with col_run:
        st.subheader("Recent Scheduler Audit Log (Taipei Time)")
        if data["runs"]:
            st.dataframe(pl.DataFrame(data["runs"]), use_container_width=True)
        else:
            st.caption("No scheduler runs recorded yet.")


if __name__ == "__main__":
    main()
