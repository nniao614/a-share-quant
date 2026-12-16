"""Fetch US ETF daily bars and corporate actions via yfinance with provenance."""

from __future__ import annotations

import json
import math
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from src.data_pipeline.bars import validate


def _to_date(value: Any) -> date:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, datetime):
        return value.date()
    return date.fromisoformat(str(value)[:10])


def _future_split_product(
    full_splits: list[tuple[date, float]] | None,
    after_date: date,
) -> float:
    """Product of all split ratios occurring strictly after `after_date`."""
    prod = 1.0
    for d, ratio in full_splits or []:
        if d > after_date and ratio > 0.0 and abs(ratio - 1.0) > 1e-9:
            prod *= float(ratio)
    return prod


def _fetch_single_us_etf(
    yf: Any,
    meta: dict[str, Any],
    start_date: str,
    end_date: str | None,
    *,
    max_adj_ret_diff_warn: float = 1e-4,
    max_adj_ret_diff_fail: float = 1e-2,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    symbol = str(meta["symbol"])
    ticker = yf.Ticker(symbol)
    hist = ticker.history(
        start=start_date,
        end=end_date,
        auto_adjust=False,
        actions=True,
        raise_errors=True,
    )
    if hist is None or hist.empty:
        raise ValueError(f"no bars returned for {symbol}")

    hist = hist.sort_index()
    # Drop trailing unsettled bars (e.g., before Yahoo EOD finalization) where OHLC has NaNs.
    ohlc_cols = ["Open", "High", "Low", "Close"]
    while not hist.empty and hist[ohlc_cols].iloc[-1].isna().any():
        hist = hist.iloc[:-1]
    if hist.empty:
        raise ValueError(f"no settled bars returned for {symbol}")
    if hist[ohlc_cols].isna().any().any():
        raise ValueError(f"interior NaN OHLC detected for {symbol}")

    dates = [_to_date(idx) for idx in hist.index]
    n = len(dates)

    split_raw = (
        [float(x) if x is not None and math.isfinite(float(x)) else 0.0 for x in hist["Stock Splits"].tolist()]
        if "Stock Splits" in hist.columns
        else [0.0] * n
    )
    div_raw = (
        [float(x) if x is not None and math.isfinite(float(x)) else 0.0 for x in hist["Dividends"].tolist()]
        if "Dividends" in hist.columns
        else [0.0] * n
    )

    # Fetch full split history when end_date is bounded so post-cutoff splits are also undone.
    post_end_splits: list[tuple[date, float]] = []
    if end_date is not None:
        raw_splits_attr = getattr(ticker, "splits", None)
        if raw_splits_attr is not None and len(raw_splits_attr) > 0:
            for idx, val in raw_splits_attr.items():
                if val is not None and math.isfinite(float(val)):
                    post_end_splits.append((_to_date(idx), float(val)))

    # Yahoo returns split-adjusted OHLC and Dividends even when auto_adjust=False.
    # Reconstruct pre-split nominal prices across both in-window and post-cutoff splits.
    post_cutoff_factor = _future_split_product(post_end_splits, dates[-1])
    future_split_factor = [1.0] * n
    running = post_cutoff_factor
    splits_count = 0
    for i in range(n - 1, -1, -1):
        future_split_factor[i] = running
        if split_raw[i] > 0.0 and abs(split_raw[i] - 1.0) > 1e-9:
            splits_count += 1
            running *= split_raw[i]

    price_basis = (
        "reconstructed_raw"
        if (splits_count > 0 or abs(post_cutoff_factor - 1.0) > 1e-9)
        else "exact_raw"
    )
    opens = [round(float(v) * future_split_factor[i], 2) for i, v in enumerate(hist["Open"].tolist())]
    highs = [round(float(v) * future_split_factor[i], 2) for i, v in enumerate(hist["High"].tolist())]
    lows = [round(float(v) * future_split_factor[i], 2) for i, v in enumerate(hist["Low"].tolist())]
    closes = [round(float(v) * future_split_factor[i], 2) for i, v in enumerate(hist["Close"].tolist())]
    volumes = [
        round(float(v) / future_split_factor[i], 2) if v is not None else 0.0
        for i, v in enumerate(hist["Volume"].tolist())
    ]

    cash_dividends = [0.0] * n
    split_ratios = [1.0] * n
    dividends_count = 0
    for i in range(1, n):
        if split_raw[i] > 0.0 and abs(split_raw[i] - 1.0) > 1e-9:
            split_ratios[i] = split_raw[i]
        if div_raw[i] > 0.0:
            cash_dividends[i] = round(div_raw[i] * future_split_factor[i], 6)
            dividends_count += 1

    adj_factors = [1.0] * n
    for i in range(1, n):
        ex_ref = closes[i - 1] - cash_dividends[i]
        if ex_ref <= 0.0:
            raise ValueError(f"{symbol} {dates[i]}: dividend exceeds prior close")
        adj_factors[i] = adj_factors[i - 1] * split_ratios[i] * closes[i - 1] / ex_ref

    hfq_closes = [closes[i] * adj_factors[i] for i in range(n)]

    # Cross-check hfq_close daily total returns against Yahoo Adj Close.
    max_ret_diff = 0.0
    if "Adj Close" in hist.columns:
        adj_close_yf = [float(x) for x in hist["Adj Close"].tolist()]
        for i in range(1, n):
            if adj_close_yf[i - 1] > 0 and hfq_closes[i - 1] > 0:
                r_ours = hfq_closes[i] / hfq_closes[i - 1] - 1.0
                r_yf = adj_close_yf[i] / adj_close_yf[i - 1] - 1.0
                diff = abs(r_ours - r_yf)
                if diff > max_ret_diff:
                    max_ret_diff = diff

    if max_ret_diff > max_adj_ret_diff_fail:
        raise ValueError(
            f"{symbol}: Adj Close return residual {max_ret_diff:.6f} exceeds fail threshold {max_adj_ret_diff_fail}"
        )
    warnings: list[str] = []
    if max_ret_diff > max_adj_ret_diff_warn:
        warnings.append(
            f"adj_close_ret_diff_warn:{round(max_ret_diff, 6)}>{max_adj_ret_diff_warn}"
        )

    suspended = [v <= 0.0 for v in volumes]
    role = str(meta.get("role", "risk"))
    category = str(meta.get("category", "us_broad"))
    null_limits = [None] * n

    df = pl.DataFrame(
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
            "upper": null_limits,
            "lower": null_limits,
            "volume": volumes,
            "adj_factor": adj_factors,
            "cash_dividend": cash_dividends,
            "split_ratio": split_ratios,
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
            "adj_factor": pl.Float64,
            "cash_dividend": pl.Float64,
            "split_ratio": pl.Float64,
            "role": pl.String,
            "category": pl.String,
        },
    )
    info = {
        "symbol": symbol,
        "rows": n,
        "start": dates[0].isoformat(),
        "end": dates[-1].isoformat(),
        "price_basis": price_basis,
        "splits_count": splits_count,
        "post_cutoff_split_factor": round(post_cutoff_factor, 8),
        "dividends_count": dividends_count,
        "zero_volume_days": sum(1 for s in suspended if s),
        "max_adj_close_ret_diff": round(max_ret_diff, 8),
        "warnings": warnings,
    }
    return df, info


def fetch_us_etf_universe(
    universe_path: Path,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    meta_out: Path | None = None,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Fetch and validate US ETF daily bars via yfinance and return provenance."""
    import yfinance as yf  # lazy import so offline CI never requires yfinance

    cfg = yaml.safe_load(universe_path.read_text(encoding="utf8"))
    start = str(start_date or cfg.get("start_date", "2007-01-01"))
    end = str(end_date) if end_date else None

    frames: list[pl.DataFrame] = []
    per_symbol: dict[str, Any] = {}
    for item in cfg["etfs"]:
        df, info = _fetch_single_us_etf(yf, item, start, end)
        frames.append(df)
        per_symbol[info["symbol"]] = info

    panel = validate(pl.concat(frames), price_decimals=2, require_dense=False)
    provenance = {
        "source": "yfinance",
        "feed_scope": "US consolidated/Yahoo daily OHLC + actions (split-adjusted normalized)",
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "calendar_tz": cfg.get("calendar_tz", "America/New_York"),
        "display_tz": cfg.get("display_tz", "Asia/Taipei"),
        "start_date": start,
        "end_date": end,
        "total_rows": panel.height,
        "per_symbol": per_symbol,
    }
    if meta_out is not None:
        meta_out.parent.mkdir(parents=True, exist_ok=True)
        meta_out.write_text(
            json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf8"
        )
    return panel, provenance


def cross_check_alpaca_bars(
    yahoo_panel: pl.DataFrame,
    symbols: list[str],
    *,
    start_date: str = "2016-01-01",
    end_date: str | None = None,
    api_key: str | None = None,
    secret_key: str | None = None,
) -> dict[str, Any]:
    """Optional cross-check of 2016+ Alpaca raw bars against Yahoo panel (never mutates Yahoo)."""
    import os
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    key = api_key or os.environ.get("ALPACA_API_KEY")
    secret = secret_key or os.environ.get("ALPACA_SECRET_KEY")
    if not key or not secret:
        raise ValueError("ALPACA_API_KEY and ALPACA_SECRET_KEY required for Alpaca cross-check")

    client = StockHistoricalDataClient(api_key=key, secret_key=secret)
    req = StockBarsRequest(
        symbol_or_symbols=symbols,
        timeframe=TimeFrame.Day,
        start=datetime.fromisoformat(start_date),
        end=datetime.fromisoformat(end_date) if end_date else None,
        adjustment=Adjustment.RAW,
        feed=DataFeed.IEX,
    )
    bars = client.get_stock_bars(req).df.reset_index()
    summary: dict[str, Any] = {}
    for sym in symbols:
        sub_a = bars[bars["symbol"] == sym].copy()
        sub_a["date"] = sub_a["timestamp"].dt.tz_convert("America/New_York").dt.date
        a_map = {r["date"]: float(r["close"]) for _, r in sub_a.iterrows()}
        y_sub = yahoo_panel.filter(pl.col("symbol") == sym).select("date", "close")
        diffs = [
            abs(float(r["close"]) / a_map[r["date"]] - 1.0)
            for r in y_sub.iter_rows(named=True)
            if r["date"] in a_map and a_map[r["date"]] > 0
        ]
        summary[sym] = {
            "feed": "iex_cross_check",
            "overlap_days": len(diffs),
            "max_rel_close_diff": round(max(diffs), 6) if diffs else None,
        }
    return summary
