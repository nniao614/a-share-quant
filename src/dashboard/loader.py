"""Read-only dashboard data loader with strictly segmented historical and live metrics."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from math import sqrt
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import polars as pl

TAIPEI_TZ = ZoneInfo("Asia/Taipei")


def to_taipei_str(ts_utc: str | None) -> str | None:
    if not ts_utc:
        return None
    dt = datetime.fromisoformat(ts_utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(TAIPEI_TZ).strftime("%Y-%m-%d %H:%M:%S CST")


def _segment_stats(values: list[float], sessions: int = 252) -> dict[str, Any]:
    if len(values) < 2 or values[0] <= 0:
        return {
            "days": len(values),
            "total_return": 0.0 if values else None,
            "cagr": None,
            "sharpe": None,
            "max_drawdown": 0.0 if values else None,
        }
    total_ret = values[-1] / values[0] - 1.0
    years = max((len(values) - 1) / sessions, 1.0 / sessions)
    cagr = (values[-1] / values[0]) ** (1.0 / years) - 1.0
    peak = values[0]
    max_dd = 0.0
    rets: list[float] = []
    for i, v in enumerate(values):
        if v > peak:
            peak = v
        dd = v / peak - 1.0
        if dd < max_dd:
            max_dd = dd
        if i > 0 and values[i - 1] > 0:
            rets.append(v / values[i - 1] - 1.0)
    sharpe = None
    if len(rets) > 1:
        mean_r = sum(rets) / len(rets)
        var = sum((r - mean_r) ** 2 for r in rets) / (len(rets) - 1)
        std = sqrt(max(var, 0.0))
        if std > 1e-12:
            sharpe = (mean_r - 0.02 / sessions) * sqrt(sessions) / std
    return {
        "days": len(values),
        "total_return": total_ret,
        "cagr": cagr,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
    }


def _read_json(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf8"))


def _read_runs(runs_path: Path, limit: int = 30) -> list[dict[str, Any]]:
    if not runs_path.exists():
        return []
    lines = [ln.strip() for ln in runs_path.read_text(encoding="utf8").splitlines() if ln.strip()]
    out = []
    for ln in lines[-limit:]:
        rec = json.loads(ln)
        rec["timestamp_taipei"] = to_taipei_str(rec.get("timestamp_utc"))
        out.append(rec)
    out.reverse()
    return out


def load_dashboard_data(
    wfo_dir: Path,
    paper_dir: Path,
    bars_meta_path: Path | None = None,
    *,
    now_utc: datetime | None = None,
    stale_hours: int = 36,
) -> dict[str, Any]:
    """Load historical WFO, holdout, and live paper/shadow artifacts in read-only mode."""
    ref_now = now_utc or datetime.now(timezone.utc)
    meta = _read_json(bars_meta_path) if bars_meta_path else None
    data_updated_taipei = to_taipei_str(meta.get("fetched_at_utc")) if meta else None

    wfo_eq_path = wfo_dir / "equity.parquet"
    wfo_equity = pl.read_parquet(wfo_eq_path) if wfo_eq_path.exists() else None
    wfo_metrics = _read_json(wfo_dir / "metrics.json")

    holdout_eq_path = wfo_dir / "holdout_equity.parquet"
    holdout_equity = pl.read_parquet(holdout_eq_path) if holdout_eq_path.exists() else None
    holdout_metrics = _read_json(wfo_dir / "holdout_metrics.json")

    snap_path = paper_dir / "snapshots.parquet"
    snapshots = pl.read_parquet(snap_path).sort("date") if snap_path.exists() else None
    ord_path = paper_dir / "orders.parquet"
    paper_orders = pl.read_parquet(ord_path) if ord_path.exists() else None
    runs = _read_runs(paper_dir / "runs.jsonl")

    live_paper_metrics = (
        _segment_stats(snapshots["paper_equity"].to_list())
        if snapshots is not None and not snapshots.is_empty()
        else None
    )
    live_shadow_metrics = (
        _segment_stats(snapshots["shadow_equity"].to_list())
        if snapshots is not None and not snapshots.is_empty()
        else None
    )

    positions_comparison: list[dict[str, Any]] = []
    latest_paper: dict[str, Any] | None = None
    if snapshots is not None and not snapshots.is_empty():
        last = snapshots.tail(1).to_dicts()[0]
        pos_map = json.loads(last["positions_json"])
        tw_map = json.loads(last["target_weights_json"])
        paper_eq = float(last["paper_equity"])
        latest_paper = {
            "date": last["date"],
            "paper_equity": paper_eq,
            "paper_cash": float(last["paper_cash"]),
            "shadow_equity": float(last["shadow_equity"]),
            "shadow_dividend_accrued": float(last["shadow_dividend_accrued"]),
            "recorded_at_taipei": to_taipei_str(last.get("recorded_at_utc")),
        }
        for sym in sorted(set(pos_map.keys()) | set(tw_map.keys())):
            p_info = pos_map.get(sym, {})
            qty = int(p_info.get("qty", 0))
            mv = float(p_info.get("market_value", 0.0))
            actual_w = mv / paper_eq if paper_eq > 0 else 0.0
            target_w = float(tw_map.get(sym, 0.0))
            positions_comparison.append(
                {
                    "symbol": sym,
                    "qty": qty,
                    "current_price": float(p_info.get("current_price", 0.0)),
                    "market_value": mv,
                    "unrealized_pl": float(p_info.get("unrealized_pl", 0.0)),
                    "actual_weight": actual_w,
                    "target_weight": target_w,
                    "drift": actual_w - target_w,
                }
            )

    unresolved_count = 0
    if paper_orders is not None and not paper_orders.is_empty():
        unresolved_count = paper_orders.filter(
            pl.col("status").is_in(["UNKNOWN", "SUBMITTED", "PARTIAL"])
        ).height

    stale_alert = False
    last_run_taipei = runs[0].get("timestamp_taipei") if runs else None
    last_run_status = runs[0].get("status") if runs else None
    if runs and runs[0].get("timestamp_utc"):
        last_dt = datetime.fromisoformat(runs[0]["timestamp_utc"])
        if last_dt.tzinfo is None:
            last_dt = last_dt.replace(tzinfo=timezone.utc)
        stale_alert = (ref_now - last_dt).total_seconds() > stale_hours * 3600
    elif meta and meta.get("fetched_at_utc"):
        f_dt = datetime.fromisoformat(meta["fetched_at_utc"])
        if f_dt.tzinfo is None:
            f_dt = f_dt.replace(tzinfo=timezone.utc)
        stale_alert = (ref_now - f_dt).total_seconds() > stale_hours * 3600

    return {
        "data_updated_taipei": data_updated_taipei,
        "last_run_taipei": last_run_taipei,
        "last_run_status": last_run_status,
        "stale_alert": stale_alert,
        "unresolved_orders_count": unresolved_count,
        "wfo_equity": wfo_equity,
        "wfo_metrics": wfo_metrics,
        "holdout_equity": holdout_equity,
        "holdout_metrics": holdout_metrics,
        "snapshots": snapshots,
        "live_paper_metrics": live_paper_metrics,
        "live_shadow_metrics": live_shadow_metrics,
        "latest_paper": latest_paper,
        "positions_comparison": positions_comparison,
        "paper_orders": paper_orders,
        "runs": runs,
    }
