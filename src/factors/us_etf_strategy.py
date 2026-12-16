"""Shared causal ETF rotation strategy used across backtest, WFO, and live paper."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from math import exp, sqrt
from typing import Any

import polars as pl


@dataclass(frozen=True)
class RotationConfig:
    momentum_window: int = 20
    ma_window: int = 60
    top_k: int = 2
    rebalance_days: int = 20
    rank_buffer: int = 0
    score_mode: str = "return"
    weighting_mode: str = "equal"
    vol_window: int = 20
    target_vol: float | None = None
    excess_to: str = "cash"
    defensive_mode: str = "best_positive"

    def __post_init__(self) -> None:
        if self.momentum_window < 1 or self.ma_window < 0 or self.top_k < 1:
            raise ValueError("invalid momentum_window, ma_window, or top_k")
        if self.rebalance_days < 1 or self.rank_buffer < 0 or self.vol_window < 2:
            raise ValueError("invalid rebalance_days, rank_buffer, or vol_window")
        if self.score_mode not in ("return", "risk_adj", "slope_r2"):
            raise ValueError(f"unsupported score_mode: {self.score_mode}")
        if self.weighting_mode not in ("equal", "inv_vol"):
            raise ValueError(f"unsupported weighting_mode: {self.weighting_mode}")
        if self.excess_to not in ("cash", "defensive"):
            raise ValueError(f"unsupported excess_to: {self.excess_to}")
        if self.defensive_mode not in ("best_positive", "cash"):
            raise ValueError(f"unsupported defensive_mode: {self.defensive_mode}")
        if self.target_vol is not None and self.target_vol <= 0:
            raise ValueError("target_vol must be positive")


def _daily_returns(prices: list[float], window: int) -> list[float]:
    if len(prices) < window + 1:
        return []
    tail = prices[-(window + 1) :]
    return [tail[i] / tail[i - 1] - 1.0 for i in range(1, len(tail))]


def _annualized_vol(prices: list[float], window: int) -> float | None:
    rets = _daily_returns(prices, window)
    if len(rets) < 2:
        return None
    mean_r = sum(rets) / len(rets)
    var = sum((r - mean_r) ** 2 for r in rets) / (len(rets) - 1)
    return sqrt(max(var, 0.0) * 252.0)


def _slope_r2_score(prices: list[float], window: int) -> float | None:
    if len(prices) < window + 1 or window < 3:
        return None
    import math

    tail = prices[-(window + 1) :]
    ys = [math.log(p) for p in tail]
    n = len(ys)
    x_mean = (n - 1) / 2.0
    y_mean = sum(ys) / n
    s_xx = sum((i - x_mean) ** 2 for i in range(n))
    s_xy = sum((i - x_mean) * (ys[i] - y_mean) for i in range(n))
    s_yy = sum((ys[i] - y_mean) ** 2 for i in range(n))
    if s_xx <= 0.0:
        return None
    slope = s_xy / s_xx
    r2 = (s_xy * s_xy) / (s_xx * s_yy) if s_yy > 1e-18 else 0.0
    ann_ret = exp(min(max(slope * 252.0, -10.0), 10.0)) - 1.0
    return ann_ret * r2


def compute_score(prices: list[float], cfg: RotationConfig) -> float | None:
    """Compute strictly causal score from price series ending at decision date."""
    if len(prices) < cfg.momentum_window + 1:
        return None
    if cfg.score_mode == "return":
        return prices[-1] / prices[-1 - cfg.momentum_window] - 1.0
    if cfg.score_mode == "risk_adj":
        vol = _annualized_vol(prices, cfg.vol_window)
        if vol is None:
            return None
        ret = prices[-1] / prices[-1 - cfg.momentum_window] - 1.0
        return ret / max(vol, 1e-4)
    return _slope_r2_score(prices, cfg.momentum_window)


def portfolio_annualized_vol(
    weights: dict[str, float],
    dated_prices: dict[str, list[tuple[date, float]]],
    vol_window: int,
) -> float | None:
    """Estimate portfolio annualized volatility using full aligned return covariance."""
    active = [s for s, w in weights.items() if w > 0.0]
    if not active:
        return 0.0
    ret_maps: dict[str, dict[date, float]] = {}
    common_dates: set[date] | None = None
    for s in active:
        series = dated_prices.get(s, [])
        if len(series) < 3:
            return None
        rmap = {
            series[i][0]: series[i][1] / series[i - 1][1] - 1.0
            for i in range(1, len(series))
        }
        ret_maps[s] = rmap
        dset = set(rmap.keys())
        common_dates = dset if common_dates is None else (common_dates & dset)
    if not common_dates:
        return None
    aligned_dates = sorted(common_dates)[-vol_window:]
    if len(aligned_dates) < 5:
        return None
    m = len(aligned_dates)
    vectors = [[ret_maps[s][d] for d in aligned_dates] for s in active]
    means = [sum(v) / m for v in vectors]
    ws = [weights[s] for s in active]
    port_var = 0.0
    for i in range(len(active)):
        for j in range(len(active)):
            cov_ij = (
                sum(
                    (vectors[i][k] - means[i]) * (vectors[j][k] - means[j])
                    for k in range(m)
                )
                / (m - 1)
                * 252.0
            )
            port_var += ws[i] * ws[j] * cov_ij
    return sqrt(max(port_var, 0.0))


def decide_weights(
    day_rows: dict[str, dict[str, Any]],
    dated_history: dict[str, list[tuple[date, float]]],
    held_symbols: set[str],
    cfg: RotationConfig,
    *,
    risk_symbols: set[str] | None = None,
    defensive_symbols: set[str] | None = None,
) -> tuple[dict[str, float], dict[str, float | None]]:
    """Compute causal target weights from current day rows, history <= today, and held positions."""
    if risk_symbols is None or defensive_symbols is None:
        inferred_risk = {
            s for s, r in day_rows.items() if r.get("role", "risk") == "risk"
        }
        inferred_def = {
            s for s, r in day_rows.items() if r.get("role") == "defensive"
        }
        risk_set = inferred_risk if risk_symbols is None else risk_symbols
        def_set = inferred_def if defensive_symbols is None else defensive_symbols
    else:
        risk_set = risk_symbols
        def_set = defensive_symbols

    scores_out: dict[str, float | None] = {}
    risk_candidates: list[tuple[float, str]] = []
    def_candidates: list[tuple[float, str]] = []

    for sym, row in day_rows.items():
        series = dated_history.get(sym, [])
        prices = [p for _, p in series]
        score = compute_score(prices, cfg)
        scores_out[sym] = score
        if row.get("suspended") or row.get("delisted"):
            continue
        if score is None or score <= 0.0:
            continue
        if sym in risk_set:
            if cfg.ma_window > 0:
                if len(prices) < cfg.ma_window:
                    continue
                ma_val = sum(prices[-cfg.ma_window :]) / cfg.ma_window
                if prices[-1] <= ma_val:
                    continue
            risk_candidates.append((score, sym))
        elif sym in def_set:
            def_candidates.append((score, sym))

    risk_candidates.sort(key=lambda item: (-item[0], item[1]))
    def_candidates.sort(key=lambda item: (-item[0], item[1]))

    # Hysteresis: keep currently held eligible risk ETFs ranked within top_k + rank_buffer.
    selected_risk: list[str] = []
    if cfg.rank_buffer > 0 and held_symbols:
        buffer_pool = [
            sym
            for _, sym in risk_candidates[: cfg.top_k + cfg.rank_buffer]
            if sym in held_symbols
        ]
        selected_risk.extend(buffer_pool[: cfg.top_k])

    for _, sym in risk_candidates:
        if len(selected_risk) >= cfg.top_k:
            break
        if sym not in selected_risk:
            selected_risk.append(sym)

    weights: dict[str, float] = {}
    risk_budget = len(selected_risk) / cfg.top_k
    if selected_risk:
        if cfg.weighting_mode == "equal":
            w_each = risk_budget / len(selected_risk)
            for sym in selected_risk:
                weights[sym] = w_each
        else:
            inv_vols: dict[str, float] = {}
            for sym in selected_risk:
                prices = [p for _, p in dated_history.get(sym, [])]
                vol = _annualized_vol(prices, cfg.vol_window)
                inv_vols[sym] = 1.0 / max(vol if vol is not None else 0.20, 1e-4)
            total_inv = sum(inv_vols.values())
            for sym in selected_risk:
                weights[sym] = risk_budget * (inv_vols[sym] / total_inv)

        if cfg.target_vol is not None:
            port_vol = portfolio_annualized_vol(weights, dated_history, cfg.vol_window)
            if port_vol is not None and port_vol > cfg.target_vol:
                scale = min(1.0, cfg.target_vol / port_vol)
                for sym in selected_risk:
                    weights[sym] *= scale

    slot_rem = max(0.0, 1.0 - risk_budget)
    vol_released = max(0.0, risk_budget - sum(weights.values()))
    def_budget = slot_rem + (vol_released if cfg.excess_to == "defensive" else 0.0)

    if (
        def_budget > 1e-9
        and cfg.defensive_mode == "best_positive"
        and def_candidates
    ):
        best_def = def_candidates[0][1]
        weights[best_def] = weights.get(best_def, 0.0) + def_budget

    if cfg.target_vol is not None and weights:
        # Enforce total portfolio covariance volatility cap after any defensive allocation.
        port_vol = portfolio_annualized_vol(weights, dated_history, cfg.vol_window)
        if port_vol is not None and port_vol > cfg.target_vol:
            scale = min(1.0, cfg.target_vol / port_vol)
            weights = {s: w * scale for s, w in weights.items()}

    return weights, scores_out


def validate_roles(bars: pl.DataFrame) -> tuple[set[str] | None, set[str] | None]:
    if "role" not in bars.columns:
        return None, None
    if (
        bars["role"].null_count()
        or not bars["role"].is_in(["risk", "defensive"]).all()
        or bars.group_by("symbol")
        .agg(pl.col("role").n_unique())
        .filter(pl.col("role") > 1)
        .height
    ):
        raise ValueError("each ETF must have one stable risk or defensive role")
    risk = set(bars.filter(pl.col("role") == "risk")["symbol"].unique().to_list())
    defensive = set(
        bars.filter(pl.col("role") == "defensive")["symbol"].unique().to_list()
    )
    return risk, defensive
