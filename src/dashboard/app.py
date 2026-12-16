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
        if not vals or vals[0] <= 0:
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

    if data["unresolved_orders_count"] > 0:
        st.error(
            f"ALERT: {data['unresolved_orders_count']} unresolved/UNKNOWN paper order(s) require reconciliation!"
        )
    if data["stale_alert"]:
        st.warning("Data or scheduler heartbeat is older than 36 hours.")

    latest = data["latest_paper"]
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "Paper Equity",
        f"${latest['paper_equity']:,.2f}" if latest else "No Live Data",
    )
    k2.metric(
        "Shadow Equity",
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
        "Data Updated (Taipei)",
        data["data_updated_taipei"] or "N/A",
    )
    k5.metric(
        "Scheduler Heartbeat",
        data["last_run_status"] or "Idle",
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
                ("Paper Equity", snaps["paper_equity"].to_list(), "#38bdf8"),
                ("Shadow Equity", snaps["shadow_equity"].to_list(), "#34d399"),
            ]
            if (snaps["benchmark_close"] > 0).all():
                curves.append(("SPY Benchmark", snaps["benchmark_close"].to_list(), "#94a3b8"))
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
            nav_f, dd_f = _plot_nav_and_dd(
                wfo_eq["date"].to_list(),
                [("WFO OOS Strategy", wfo_eq["equity"].to_list(), "#60a5fa")],
                "Historical WFO Out-of-Sample Equity (Pre-Holdout)",
            )
            st.plotly_chart(nav_f, use_container_width=True)
            st.plotly_chart(dd_f, use_container_width=True)
            if wfo_m:
                st.json(wfo_m)

    with tab_holdout:
        h_eq = data["holdout_equity"]
        h_m = data["holdout_metrics"]
        if h_eq is None or h_eq.is_empty():
            st.info("No untouched holdout output found.")
        else:
            nav_f, dd_f = _plot_nav_and_dd(
                h_eq["date"].to_list(),
                [("Holdout OOS Strategy", h_eq["equity"].to_list(), "#f59e0b")],
                "Untouched Holdout Verification Segment",
            )
            st.plotly_chart(nav_f, use_container_width=True)
            st.plotly_chart(dd_f, use_container_width=True)
            if h_m:
                st.json(h_m)

    st.subheader("Actual vs Target Positions")
    if data["positions_comparison"]:
        st.dataframe(pl.DataFrame(data["positions_comparison"]), use_container_width=True)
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
