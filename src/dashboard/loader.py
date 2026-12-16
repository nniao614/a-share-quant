"""Read-only dashboard data loader with segmented metrics and separated health alerts."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from math import sqrt
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import polars as pl

TAIPEI_TZ = ZoneInfo("Asia/Taipei")
NY_TZ = ZoneInfo("America/New_York")


def to_taipei_str(ts_utc: str | None) -> str | None:
    if not ts_utc:
        return None
    dt = datetime.fromisoformat(ts_utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(TAIPEI_TZ).strftime("%Y-%m-%d %H:%M:%S CST")


def _weekday_elapsed_hours(start_utc: datetime, end_utc: datetime) -> float:
    """Count elapsed hours excluding NY weekend hours so Friday close -> Monday open does not false-alarm."""
    if end_utc <= start_utc:
        return 0.0
    cur = start_utc.astimezone(NY_TZ)
    end = end_utc.astimezone(NY_TZ)
    hours = 0.0
    while cur < end:
        nxt_day = (cur + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        seg_end = min(end, nxt_day)
        if cur.weekday() < 5:
            hours += (seg_end - cur).total_seconds() / 3600.0
        cur = seg_end
    return hours


def _is_stale(ts_utc: str | None, ref_now: datetime, stale_hours: int) -> bool:
    if not ts_utc:
        return False
    dt = datetime.fromisoformat(ts_utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return _weekday_elapsed_hours(dt, ref_now) > stale_hours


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
    meta_ts = meta.get("fetched_at_utc") if meta else None
    data_updated_taipei = to_taipei_str(meta_ts)
    data_stale_alert = _is_stale(meta_ts, ref_now, stale_hours)

    wfo_eq_path = wfo_dir / "equity.parquet"
    wfo_equity = pl.read_parquet(wfo_eq_path) if wfo_eq_path.exists() else None
    wfo_metrics = _read_json(wfo_dir / "metrics.json")

    holdout_eq_path = wfo_dir / "holdout_equity.parquet"
    holdout_equity = pl.read_parquet(holdout_eq_path) if holdout_eq_path.exists() else None
    holdout_metrics = _read_json(wfo_dir / "holdout_metrics.json")

    holdout_carry_eq_path = wfo_dir / "holdout_carryover_equity.parquet"
    holdout_carryover_equity = (
        pl.read_parquet(holdout_carry_eq_path) if holdout_carry_eq_path.exists() else None
    )
    holdout_carryover_metrics = _read_json(wfo_dir / "holdout_carryover_metrics.json")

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
    target_known = False
    valuation_warnings = ""

    if snapshots is not None and not snapshots.is_empty():
        last = snapshots.tail(1).to_dicts()[0]
        pos_map = json.loads(last["positions_json"])
        raw_tw = last.get("target_weights_json")
        if raw_tw is not None and str(raw_tw).strip() != "":
            tw_map = json.loads(raw_tw)
            target_known = True
        else:
            tw_map = {}
            target_known = False

        paper_eq = float(last["paper_equity"])
        valuation_warnings = str(last.get("valuation_warnings") or "")
        latest_paper = {
            "date": last["date"],
            "paper_equity": paper_eq,
            "paper_cash": float(last["paper_cash"]),
            "shadow_equity": float(last["shadow_equity"]),
            "shadow_dividend_accrued": float(last["shadow_dividend_accrued"]),
            "shadow_dividend_receivable": float(last.get("shadow_dividend_receivable") or 0.0),
            "target_plan_id": last.get("target_plan_id"),
            "valuation_source": last.get("valuation_source", "unknown"),
            "recorded_at_taipei": to_taipei_str(last.get("recorded_at_utc")),
        }

        all_syms = sorted(set(pos_map.keys()) | set(tw_map.keys()))
        for sym in all_syms:
            p_info = pos_map.get(sym, {})
            qty = int(p_info.get("qty", 0))
            mv = float(p_info.get("market_value", 0.0))
            actual_w = mv / paper_eq if paper_eq > 0 else 0.0
            if target_known:
                target_w: float | None = float(tw_map.get(sym, 0.0))
                drift: float | None = actual_w - target_w
                t_status = "MATCHED"
            else:
                target_w = None
                drift = None
                t_status = "UNKNOWN"
            positions_comparison.append(
                {
                    "symbol": sym,
                    "qty": qty,
                    "current_price": float(p_info.get("current_price", 0.0)),
                    "market_value": mv,
                    "unrealized_pl": float(p_info.get("unrealized_pl", 0.0)),
                    "actual_weight": actual_w,
                    "target_weight": target_w,
                    "drift": drift,
                    "target_status": t_status,
                }
            )

    unresolved_count = 0
    if paper_orders is not None and not paper_orders.is_empty():
        unresolved_count = paper_orders.filter(
            pl.col("status").is_in(
                ["SUBMITTING", "SUBMITTED", "PARTIAL", "CANCEL_PENDING", "UNKNOWN"]
            )
        ).height

    last_run_ts = runs[0].get("timestamp_utc") if runs else None
    last_run_taipei = runs[0].get("timestamp_taipei") if runs else None
    last_run_status = runs[0].get("status") if runs else None
    scheduler_stale_alert = _is_stale(last_run_ts, ref_now, stale_hours)
    execution_alert = unresolved_count > 0 or str(last_run_status or "").startswith(
        ("HALTED_", "WARN_")
    )
    stale_alert = data_stale_alert or scheduler_stale_alert

    return {
        "data_updated_taipei": data_updated_taipei,
        "data_stale_alert": data_stale_alert,
        "last_run_taipei": last_run_taipei,
        "last_run_status": last_run_status,
        "scheduler_stale_alert": scheduler_stale_alert,
        "stale_alert": stale_alert,
        "execution_alert": execution_alert,
        "unresolved_orders_count": unresolved_count,
        "valuation_warnings": valuation_warnings,
        "target_known": target_known,
        "wfo_equity": wfo_equity,
        "wfo_metrics": wfo_metrics,
        "holdout_equity": holdout_equity,
        "holdout_metrics": holdout_metrics,
        "holdout_carryover_equity": holdout_carryover_equity,
        "holdout_carryover_metrics": holdout_carryover_metrics,
        "snapshots": snapshots,
        "live_paper_metrics": live_paper_metrics,
        "live_shadow_metrics": live_shadow_metrics,
        "latest_paper": latest_paper,
        "positions_comparison": positions_comparison,
        "paper_orders": paper_orders,
        "runs": runs,
    }
