"""SQLite write-ahead persistence for paper plans, orders, corporate actions, and locks."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ExecutionStateStore:
    """Crash-safe SQLite state machine preventing duplicate paper orders."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS plans (
                    plan_id TEXT PRIMARY KEY,
                    signal_date TEXT NOT NULL,
                    exec_date TEXT NOT NULL,
                    target_weights_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    notes TEXT DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS orders (
                    client_order_id TEXT PRIMARY KEY,
                    plan_id TEXT NOT NULL,
                    signal_date TEXT NOT NULL,
                    exec_date TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    qty INTEGER NOT NULL,
                    limit_price REAL NOT NULL,
                    ref_price REAL NOT NULL,
                    status TEXT NOT NULL,
                    broker_order_id TEXT,
                    filled_qty INTEGER NOT NULL DEFAULT 0,
                    filled_avg_price REAL,
                    submitted_at_utc TEXT,
                    updated_at_utc TEXT NOT NULL,
                    error TEXT DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS corporate_actions (
                    symbol TEXT NOT NULL,
                    ex_date TEXT NOT NULL,
                    cash_dividend REAL NOT NULL DEFAULT 0.0,
                    split_ratio REAL NOT NULL DEFAULT 1.0,
                    recorded_at_utc TEXT NOT NULL,
                    PRIMARY KEY (symbol, ex_date)
                );
                CREATE TABLE IF NOT EXISTS locks (
                    name TEXT PRIMARY KEY,
                    owner TEXT NOT NULL,
                    acquired_at_utc TEXT NOT NULL
                );
                """
            )

    def acquire_lock(self, name: str, owner: str, *, ttl_sec: int = 600) -> bool:
        now = datetime.now(timezone.utc)
        cutoff = (now - timedelta(seconds=ttl_sec)).isoformat()
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM locks WHERE name = ? AND acquired_at_utc < ?",
                (name, cutoff),
            )
            try:
                conn.execute(
                    "INSERT INTO locks (name, owner, acquired_at_utc) VALUES (?, ?, ?)",
                    (name, owner, now.isoformat()),
                )
                return True
            except sqlite3.IntegrityError:
                return False

    def release_lock(self, name: str, owner: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM locks WHERE name = ? AND owner = ?", (name, owner)
            )

    def save_plan(
        self,
        plan_id: str,
        signal_date: str,
        exec_date: str,
        target_weights: dict[str, float],
        *,
        status: str = "PLANNED",
        notes: str = "",
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO plans (plan_id, signal_date, exec_date, target_weights_json, status, created_at_utc, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(plan_id) DO UPDATE SET
                    target_weights_json = excluded.target_weights_json,
                    status = excluded.status,
                    notes = excluded.notes
                """,
                (
                    plan_id,
                    signal_date,
                    exec_date,
                    json.dumps(target_weights, sort_keys=True),
                    status,
                    utc_now_iso(),
                    notes,
                ),
            )

    def get_plan(self, plan_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM plans WHERE plan_id = ?", (plan_id,)
            ).fetchone()
            if row is None:
                return None
            out = dict(row)
            out["target_weights"] = json.loads(out["target_weights_json"])
            return out

    def get_order(self, client_order_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM orders WHERE client_order_id = ?",
                (client_order_id,),
            ).fetchone()
            return dict(row) if row is not None else None

    def upsert_planned_order(
        self,
        *,
        client_order_id: str,
        plan_id: str,
        signal_date: str,
        exec_date: str,
        symbol: str,
        side: str,
        qty: int,
        limit_price: float,
        ref_price: float,
    ) -> dict[str, Any]:
        """Write-ahead insert of PLANNED order; refuses overwrite if already sent."""
        existing = self.get_order(client_order_id)
        if existing is not None:
            return existing
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO orders (
                    client_order_id, plan_id, signal_date, exec_date, symbol, side,
                    qty, limit_price, ref_price, status, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'PLANNED', ?)
                """,
                (
                    client_order_id,
                    plan_id,
                    signal_date,
                    exec_date,
                    symbol,
                    side,
                    qty,
                    limit_price,
                    ref_price,
                    now,
                ),
            )
        order = self.get_order(client_order_id)
        assert order is not None
        return order

    def update_order_status(
        self,
        client_order_id: str,
        *,
        status: str,
        broker_order_id: str | None = None,
        filled_qty: int | None = None,
        filled_avg_price: float | None = None,
        submitted_at_utc: str | None = None,
        error: str | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE orders SET
                    status = ?,
                    broker_order_id = COALESCE(?, broker_order_id),
                    filled_qty = COALESCE(?, filled_qty),
                    filled_avg_price = COALESCE(?, filled_avg_price),
                    submitted_at_utc = COALESCE(?, submitted_at_utc),
                    updated_at_utc = ?,
                    error = COALESCE(?, error)
                WHERE client_order_id = ?
                """,
                (
                    status,
                    broker_order_id,
                    filled_qty,
                    filled_avg_price,
                    submitted_at_utc,
                    utc_now_iso(),
                    error,
                    client_order_id,
                ),
            )

    def unresolved_orders(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM orders WHERE status IN ('SUBMITTED', 'PARTIAL', 'UNKNOWN') ORDER BY updated_at_utc"
            ).fetchall()
            return [dict(r) for r in rows]

    def all_orders(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM orders ORDER BY exec_date, updated_at_utc, client_order_id"
            ).fetchall()
            return [dict(r) for r in rows]

    def record_corporate_action(
        self,
        symbol: str,
        ex_date: str,
        *,
        cash_dividend: float = 0.0,
        split_ratio: float = 1.0,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO corporate_actions (symbol, ex_date, cash_dividend, split_ratio, recorded_at_utc)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(symbol, ex_date) DO UPDATE SET
                    cash_dividend = excluded.cash_dividend,
                    split_ratio = excluded.split_ratio,
                    recorded_at_utc = excluded.recorded_at_utc
                """,
                (symbol, ex_date, cash_dividend, split_ratio, utc_now_iso()),
            )

    def list_corporate_actions(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM corporate_actions ORDER BY ex_date, symbol"
            ).fetchall()
            return [dict(r) for r in rows]
