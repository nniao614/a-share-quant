"""Fetch real A-share ETF daily bars and corporate actions via AKShare."""

from __future__ import annotations

import logging
import os
import time
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Iterator

import polars as pl
import yaml

from src.data_pipeline.bars import validate

logger = logging.getLogger(__name__)


@contextmanager
def _no_proxy_env() -> Iterator[None]:
    """Temporarily bypass local HTTP proxies for domestic market-data hosts."""
    keys = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")
    saved = {k: os.environ.get(k) for k in keys}
    saved_no = os.environ.get("NO_PROXY")
    saved_no_lower = os.environ.get("no_proxy")
    try:
        for k in keys:
            os.environ.pop(k, None)
        os.environ["NO_PROXY"] = "*"
        os.environ["no_proxy"] = "*"
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        if saved_no is None:
            os.environ.pop("NO_PROXY", None)
        else:
            os.environ["NO_PROXY"] = saved_no
        if saved_no_lower is None:
            os.environ.pop("no_proxy", None)
        else:
            os.environ["no_proxy"] = saved_no_lower


def _sina_symbol(symbol: str) -> str:
    prefix = "sz" if symbol.startswith(("15", "16")) else "sh"
    return f"{prefix}{symbol}"


def _to_date(value: Any) -> date:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, datetime):
        return value.date()
    return date.fromisoformat(str(value)[:10])


def _retry_call(fn: Any, *args: Any, retries: int = 3, **kwargs: Any) -> Any:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            with _no_proxy_env():
                return fn(*args, **kwargs)
        except Exception as exc:  # pragma: no cover - network retry path
            last_err = exc
            if attempt < retries - 1:
                time.sleep(1.0 * (attempt + 1))
    assert last_err is not None
    raise last_err


def _limit_pct_for_date(meta: dict[str, Any], d: date) -> float:
    change_raw = meta.get("limit_change_date")
    if change_raw and "limit_pct_before" in meta:
        change_date = _to_date(change_raw)
        if d < change_date:
            return float(meta["limit_pct_before"])
    return float(meta.get("limit_pct", 0.10))


def _compute_split_ratio(
    ak: Any, symbol: str, prev_date: date, curr_date: date, prev_close: float
) -> float | None:
    try:
        nav = _retry_call(
            ak.fund_exchange_nav_hist_em,
            fund=symbol,
            start_date=(prev_date - timedelta(days=5)).strftime("%Y%m%d"),
            end_date=curr_date.strftime("%Y%m%d"),
        )
    except Exception as exc:  # pragma: no cover - network path
        logger.warning("%s %s: NAV lookup failed on gap: %s", symbol, curr_date, exc)
        return None
    if nav is None or nav.empty:
        return None
    nav = nav.copy()
    nav["_d"] = nav["净值日期"].apply(_to_date)
    nav = nav.sort_values("_d").reset_index(drop=True)
    prior_candidates = nav[nav["_d"] <= prev_date]
    curr_rows = nav[nav["_d"] == curr_date]
    if prior_candidates.empty or curr_rows.empty:
        return None
    # Pick the latest prior NAV row still matching exchange prev_close (handles T-1 NAV ex-date).
    prev_row = prior_candidates.iloc[-1]
    if abs(float(prev_row["单位净值"]) / prev_close - 1.0) > 0.03:
        matched = prior_candidates[
            (prior_candidates["单位净值"].astype(float) / prev_close - 1.0).abs() <= 0.03
        ]
        if not matched.empty:
            prev_row = matched.iloc[-1]
    ref_prev_date = prev_row["_d"]
    unit_prev = float(prev_row["单位净值"])
    unit_curr = float(curr_rows.iloc[0]["单位净值"])
    between = nav[(nav["_d"] > ref_prev_date) & (nav["_d"] <= curr_date)]
    if unit_prev <= 0 or unit_curr <= 0 or between.empty:
        return None
    growth = 1.0
    for val in between["日增长率"]:
        if val is None or str(val).strip() == "":
            continue
        growth *= 1.0 + float(val) / 100.0
    return (unit_prev * growth) / unit_curr


def _build_single_etf_frame(
    ak: Any,
    meta: dict[str, Any],
    start_date: date,
    end_date: date | None,
) -> pl.DataFrame:
    symbol = str(meta["symbol"])
    sina_sym = _sina_symbol(symbol)

    raw_pd = _retry_call(ak.fund_etf_hist_sina, symbol=sina_sym)
    if raw_pd is None or raw_pd.empty:
        raise ValueError(f"no bars returned for {symbol}")

    raw_pd = raw_pd.copy()
    raw_pd["date"] = raw_pd["date"].apply(_to_date)
    raw_pd = raw_pd[raw_pd["date"] >= start_date]
    if end_date is not None:
        raw_pd = raw_pd[raw_pd["date"] <= end_date]
    raw_pd = raw_pd.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    if raw_pd.empty:
        raise ValueError(f"no bars in requested date range for {symbol}")

    inc_divs: list[tuple[date, float]] = []
    try:
        div_pd = _retry_call(ak.fund_etf_dividend_sina, symbol=sina_sym)
        if div_pd is not None and not div_pd.empty:
            div_pd = div_pd.copy()
            div_pd["date"] = div_pd["日期"].apply(_to_date)
            div_pd["cum"] = div_pd["累计分红"].astype(float)
            div_pd = div_pd.sort_values("date").reset_index(drop=True)
            prev_cum = 0.0
            for _, r in div_pd.iterrows():
                delta = round(float(r["cum"]) - prev_cum, 6)
                prev_cum = float(r["cum"])
                if delta > 0:
                    inc_divs.append((r["date"], delta))
    except Exception as exc:  # pragma: no cover - defensive fallback
        logger.warning("%s: dividend lookup skipped (%s)", symbol, exc)

    dates = raw_pd["date"].tolist()
    opens = [round(float(x), 3) for x in raw_pd["open"].tolist()]
    highs = [round(float(x), 3) for x in raw_pd["high"].tolist()]
    lows = [round(float(x), 3) for x in raw_pd["low"].tolist()]
    closes = [round(float(x), 3) for x in raw_pd["close"].tolist()]
    volumes = [float(x) for x in raw_pd["volume"].tolist()]
    amounts = [float(x) for x in raw_pd["amount"].tolist()]

    n = len(dates)
    adj_factors = [1.0] * n
    uppers: list[float | None] = [None] * n
    lowers: list[float | None] = [None] * n

    div_idx = 0
    while div_idx < len(inc_divs) and inc_divs[div_idx][0] <= dates[0]:
        div_idx += 1

    for i in range(1, n):
        curr_d = dates[i]
        prev_d = dates[i - 1]
        factor = adj_factors[i - 1]

        day_div = 0.0
        while div_idx < len(inc_divs) and inc_divs[div_idx][0] <= curr_d:
            day_div += inc_divs[div_idx][1]
            div_idx += 1

        pct = _limit_pct_for_date(meta, curr_d)
        if day_div > 0.0:
            ex_ref = max(closes[i - 1] - day_div, 1e-6)
            factor *= closes[i - 1] / ex_ref
        elif closes[i - 1] > 0 and (
            opens[i] < round(closes[i - 1] * (1.0 - pct), 3)
            or opens[i] > round(closes[i - 1] * (1.0 + pct), 3)
        ):
            split_ratio = _compute_split_ratio(ak, symbol, prev_d, curr_d, closes[i - 1])
            if split_ratio is not None and split_ratio > 0:
                factor *= split_ratio
                logger.info(
                    "%s %s: detected split/consolidation ratio=%.6f",
                    symbol,
                    curr_d,
                    split_ratio,
                )

        adj_factors[i] = factor
        ref_prev = closes[i - 1] * (adj_factors[i - 1] / factor)
        up = round(ref_prev * (1.0 + pct), 3)
        lo = round(ref_prev * (1.0 - pct), 3)
        if (
            lo > 0
            and lo < up
            and (
                volumes[i] <= 0
                or (lo <= opens[i] <= up and lo <= closes[i] <= up)
            )
        ):
            uppers[i] = up
            lowers[i] = lo
        else:
            logger.warning(
                "%s %s: leaving limits null (open=%.3f close=%.3f bounds=[%.3f, %.3f])",
                symbol,
                curr_d,
                opens[i],
                closes[i],
                lo,
                up,
            )

    hfq_closes = [closes[i] * adj_factors[i] for i in range(n)]
    suspended = [v <= 0.0 for v in volumes]
    role = str(meta.get("role", "risk"))
    category = str(meta.get("category", "broad"))

    return pl.DataFrame(
        {
            "date": dates,
            "symbol": [symbol] * n,
            "suspended": suspended,
            "is_st": [False] * n,
            "delisted": [False] * n,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "hfq_close": hfq_closes,
            "upper": uppers,
            "lower": lowers,
            "volume": volumes,
            "amount": amounts,
            "adj_factor": adj_factors,
            "role": [role] * n,
            "category": [category] * n,
        },
        schema={
            "date": pl.Date,
            "symbol": pl.String,
            "suspended": pl.Boolean,
            "is_st": pl.Boolean,
            "delisted": pl.Boolean,
            "open": pl.Float64,
            "high": pl.Float64,
            "low": pl.Float64,
            "close": pl.Float64,
            "hfq_close": pl.Float64,
            "upper": pl.Float64,
            "lower": pl.Float64,
            "volume": pl.Float64,
            "amount": pl.Float64,
            "adj_factor": pl.Float64,
            "role": pl.String,
            "category": pl.String,
        },
    )


def fetch_etf_universe(
    universe_path: Path,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pl.DataFrame:
    """Fetch and validate an ETF universe Parquet panel via AKShare."""
    import akshare as ak  # lazy import so offline tests never require akshare

    cfg = yaml.safe_load(universe_path.read_text(encoding="utf8"))
    start_d = _to_date(start_date or cfg.get("start_date", "2016-01-01"))
    end_d = _to_date(end_date) if end_date else None

    frames = [
        _build_single_etf_frame(ak, item, start_d, end_d)
        for item in cfg["etfs"]
    ]
    panel = pl.concat(frames)
    return validate(panel, price_decimals=3, require_dense=False)
