"""Fetch real A-share ETF daily bars and corporate actions via AKShare."""

from __future__ import annotations

import json
import time
from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal
from math import isfinite
from pathlib import Path
from typing import Any
from urllib.request import urlopen

import polars as pl
import yaml

from src.data_pipeline.bars import validate


def _limit_price(value: float) -> float:
    return float(
        Decimal(str(round(value, 10))).quantize(
            Decimal("0.001"), rounding=ROUND_HALF_UP
        )
    )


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
            return fn(*args, **kwargs)
        except (OSError, ValueError, TimeoutError) as exc:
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


def _parse_actions(text: str, symbol: str) -> list[tuple[date, float, float]]:
    """Read cumulative share and dividend events, ignoring trailing JS comments."""
    header, _, payload = text.partition("=")
    if header.strip() != f"var {symbol}hfq":
        raise ValueError(f"{symbol}: unexpected adjustment response")
    data, _ = json.JSONDecoder().raw_decode(payload.lstrip())
    rows = sorted(data["data"], key=lambda r: r["d"])
    if not rows or len(rows) != int(data["total"]) or rows[0]["d"] != "1900-01-01":
        raise ValueError(f"{symbol}: incomplete adjustment history")
    events = []
    prev_units = 1.0
    prev_cash = 0.0
    for row in rows:
        units, cash = float(row["s"]), float(row["u"])
        if (
            not isfinite(units)
            or units <= 0
            or not isfinite(cash)
            or cash < prev_cash
            or float(row["f"]) != 1
        ):
            raise ValueError(f"{symbol}: unsupported adjustment event {row}")
        events.append(
            (_to_date(row["d"]), round(cash - prev_cash, 8), units / prev_units)
        )
        prev_cash, prev_units = cash, units
    return events


def _fetch_actions(symbol: str) -> list[tuple[date, float, float]]:
    # AKShare's dividend helper discards the cumulative units column.
    url = f"https://finance.sina.com.cn/realstock/company/{symbol}/hfq.js"
    with urlopen(url, timeout=20) as response:
        return _parse_actions(response.read().decode("utf-8"), symbol)


def _confirm_trading(symbol: str, day: date, opening: float, close: float) -> None:
    """Check inconsistent zero-volume bars without mixing providers' volume units."""
    url = f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={symbol},day,{day},{day},20,"
    with urlopen(url, timeout=20) as response:
        rows = json.load(response)["data"][symbol]["day"]
    if not any(
        row[0] == day.isoformat()
        and float(row[1]) == opening
        and float(row[2]) == close
        and float(row[5]) > 0
        for row in rows
    ):
        raise ValueError(f"{symbol} {day}: conflicting zero-volume bar")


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

    events = _retry_call(_fetch_actions, sina_sym)
    overrides = meta.get("split_effective_dates", {})
    events = sorted(
        (_to_date(overrides.get(d.isoformat(), d)) if ratio != 1 else d, cash, ratio)
        for d, cash, ratio in events
    )

    dates = raw_pd["date"].tolist()
    opens = [round(float(x), 3) for x in raw_pd["open"].tolist()]
    highs = [round(float(x), 3) for x in raw_pd["high"].tolist()]
    lows = [round(float(x), 3) for x in raw_pd["low"].tolist()]
    closes = [round(float(x), 3) for x in raw_pd["close"].tolist()]
    volumes = [float(x) for x in raw_pd["volume"].tolist()]
    amounts = [float(x) for x in raw_pd["amount"].tolist()]

    n = len(dates)
    suspended = []
    for i, volume in enumerate(volumes):
        if not isfinite(volume) or volume < 0:
            raise ValueError(f"{symbol} {dates[i]}: invalid volume")
        if volume == 0 and (opens[i] != closes[i] or highs[i] != lows[i]):
            _retry_call(_confirm_trading, sina_sym, dates[i], opens[i], closes[i])
            volumes[i] = None
            amounts[i] = None
            suspended.append(False)
        else:
            suspended.append(volume == 0)
    adj_factors = [1.0] * n
    uppers: list[float | None] = [None] * n
    lowers: list[float | None] = [None] * n

    dividends = [0.0] * n
    splits = [1.0] * n
    div_idx = 0
    while div_idx < len(events) and events[div_idx][0] <= dates[0]:
        div_idx += 1

    for i in range(1, n):
        curr_d = dates[i]
        factor = adj_factors[i - 1]

        day_div = 0.0
        while div_idx < len(events) and events[div_idx][0] <= curr_d:
            day_div += events[div_idx][1]
            splits[i] *= events[div_idx][2]
            div_idx += 1

        pct = _limit_pct_for_date(meta, curr_d)
        if day_div > 0.0:
            dividends[i] = day_div
            ex_ref = closes[i - 1] - day_div
            if ex_ref <= 0:
                raise ValueError(f"{symbol} {curr_d}: invalid dividend")
            factor *= closes[i - 1] / ex_ref
        factor *= splits[i]
        adj_factors[i] = factor
        ref_prev = closes[i - 1] * (adj_factors[i - 1] / factor)
        up = _limit_price(ref_prev * (1.0 + pct))
        lo = _limit_price(ref_prev * (1.0 - pct))
        if (
            lo > 0
            and lo < up
            and (suspended[i] or (lo <= opens[i] <= up and lo <= closes[i] <= up))
        ):
            uppers[i] = up
            lowers[i] = lo
        else:
            raise ValueError(
                f"{symbol} {curr_d}: verify corporate actions and price limits [{lo}, {up}]"
            )

    hfq_closes = [closes[i] * adj_factors[i] for i in range(n)]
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
            "cash_dividend": dividends,
            "split_ratio": splits,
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
            "cash_dividend": pl.Float64,
            "split_ratio": pl.Float64,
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

    frames = [_build_single_etf_frame(ak, item, start_d, end_d) for item in cfg["etfs"]]
    # Only explicitly reviewed, interior no-quote dates may use prior marks.
    # Never extend a history before listing or beyond the final observation.
    sessions = set(pl.concat(frames)["date"])
    marked = []
    for frame, item in zip(frames, cfg["etfs"], strict=True):
        frame = frame.with_columns(no_quote=pl.lit(False))
        dates = set(frame["date"])
        for raw in item.get("no_quote_dates", []):
            d = _to_date(raw)
            if d in dates or d not in sessions or not min(dates) < d < max(dates):
                continue
            mark = (
                frame.filter(pl.col("date") < d)
                .tail(1)
                .with_columns(
                    date=pl.lit(d),
                    open=pl.col("close"),
                    high=pl.col("close"),
                    low=pl.col("close"),
                    volume=pl.lit(0.0),
                    amount=pl.lit(0.0),
                    cash_dividend=pl.lit(0.0),
                    split_ratio=pl.lit(1.0),
                    suspended=pl.lit(True),
                    no_quote=pl.lit(True),
                    upper=pl.lit(None, dtype=pl.Float64),
                    lower=pl.lit(None, dtype=pl.Float64),
                )
            )
            marked.append(mark)
        marked.append(frame)
    panel = pl.concat(marked)
    return validate(panel, price_decimals=3, require_dense=False)
