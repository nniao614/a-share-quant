"""SQLite write-ahead persistence for paper plans, orders, fills, actions, and locks."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, ddl: str) -> None:
    cols = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")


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
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS plans (
                    plan_id TEXT PRIMARY KEY,
                    signal_date TEXT NOT NULL,
                    exec_date TEXT NOT NULL,
                    target_weights_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    notes TEXT DEFAULT '',
                    account_id TEXT NOT NULL DEFAULT '',
                    strategy_id TEXT NOT NULL DEFAULT 'us_etf_rotation',
                    config_hash TEXT NOT NULL DEFAULT '',
                    is_rebalance INTEGER NOT NULL DEFAULT 1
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
                    error TEXT DEFAULT '',
                    account_id TEXT NOT NULL DEFAULT '',
                    strategy_id TEXT NOT NULL DEFAULT 'us_etf_rotation'
                );
                CREATE TABLE IF NOT EXISTS order_fills (
                    fill_id TEXT PRIMARY KEY,
                    client_order_id TEXT NOT NULL,
                    exec_date TEXT NOT NULL,
                    filled_at_utc TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    qty INTEGER NOT NULL,
                    price REAL NOT NULL,
                    source TEXT NOT NULL DEFAULT 'broker'
                );
                CREATE TABLE IF NOT EXISTS dry_run_previews (
                    preview_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    plan_id TEXT NOT NULL,
                    exec_date TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    qty INTEGER NOT NULL,
                    limit_price REAL NOT NULL,
                    ref_price REAL NOT NULL,
                    created_at_utc TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS corporate_actions (
                    symbol TEXT NOT NULL,
                    ex_date TEXT NOT NULL,
                    cash_dividend REAL NOT NULL DEFAULT 0.0,
                    split_ratio REAL NOT NULL DEFAULT 1.0,
                    pay_date TEXT,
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
            # Safe idempotent migrations when opening pre-existing DB files
            _ensure_column(conn, "plans", "account_id", "TEXT NOT NULL DEFAULT ''")
            _ensure_column(
                conn, "plans", "strategy_id", "TEXT NOT NULL DEFAULT 'us_etf_rotation'"
            )
            _ensure_column(conn, "plans", "config_hash", "TEXT NOT NULL DEFAULT ''")
            _ensure_column(conn, "plans", "is_rebalance", "INTEGER NOT NULL DEFAULT 1")
            _ensure_column(conn, "orders", "account_id", "TEXT NOT NULL DEFAULT ''")
            _ensure_column(
                conn, "orders", "strategy_id", "TEXT NOT NULL DEFAULT 'us_etf_rotation'"
            )
            _ensure_column(conn, "corporate_actions", "pay_date", "TEXT")

    def get_meta(self, key: str) -> Any | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value_json FROM meta WHERE key = ?", (key,)
            ).fetchone()
            return json.loads(row["value_json"]) if row is not None else None

    def set_meta(self, key: str, value: Any) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO meta (key, value_json, updated_at_utc)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (key, json.dumps(value, sort_keys=True), utc_now_iso()),
            )

    def ensure_binding(
        self,
        account_id: str,
        strategy_id: str,
        *,
        managed_symbols: list[str] | set[str] | tuple[str, ...] | None = None,
        initial_cash: float | None = None,
        initial_positions: dict[str, int] | None = None,
        baseline_date: str | None = None,
    ) -> dict[str, Any]:
        """Bind SQLite state permanently to a single broker account and strategy."""
        existing = self.get_meta("binding")
        norm_syms = sorted(set(str(s) for s in (managed_symbols or [])))
        norm_pos = (
            {str(s): int(q) for s, q in initial_positions.items() if int(q) > 0}
            if initial_positions is not None
            else None
        )
        if existing is None:
            binding = {
                "account_id": str(account_id),
                "strategy_id": str(strategy_id),
                "managed_symbols": norm_syms,
                "initial_cash": float(initial_cash) if initial_cash is not None else None,
                "initial_positions": norm_pos,
                "baseline_date": baseline_date,
            }
            self.set_meta("binding", binding)
            return binding

        if str(existing.get("account_id", "")) != str(account_id):
            raise RuntimeError(
                f"state store bound to account '{existing.get('account_id')}', "
                f"refusing '{account_id}'"
            )
        if str(existing.get("strategy_id", "")) != str(strategy_id):
            raise RuntimeError(
                f"state store bound to strategy '{existing.get('strategy_id')}', "
                f"refusing '{strategy_id}'"
            )

        updated = False
        if not existing.get("managed_symbols") and norm_syms:
            existing["managed_symbols"] = norm_syms
            updated = True
        if existing.get("initial_cash") is None and initial_cash is not None:
            existing["initial_cash"] = float(initial_cash)
            updated = True
        if existing.get("initial_positions") is None and norm_pos is not None:
            existing["initial_positions"] = norm_pos
            updated = True
        if existing.get("baseline_date") is None and baseline_date is not None:
            existing["baseline_date"] = baseline_date
            updated = True
        if updated:
            self.set_meta("binding", existing)
        return existing

    def get_rebalance_state(self) -> dict[str, Any] | None:
        return self.get_meta("rebalance_state")

    def save_rebalance_state(self, state: dict[str, Any]) -> None:
        self.set_meta("rebalance_state", state)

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
        account_id: str = "",
        strategy_id: str = "us_etf_rotation",
        config_hash: str = "",
        is_rebalance: bool = True,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO plans (
                    plan_id, signal_date, exec_date, target_weights_json, status,
                    created_at_utc, notes, account_id, strategy_id, config_hash, is_rebalance
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(plan_id) DO UPDATE SET
                    exec_date = excluded.exec_date,
                    target_weights_json = excluded.target_weights_json,
                    status = excluded.status,
                    notes = excluded.notes,
                    account_id = CASE WHEN excluded.account_id != '' THEN excluded.account_id ELSE plans.account_id END,
                    strategy_id = excluded.strategy_id,
                    config_hash = excluded.config_hash,
                    is_rebalance = excluded.is_rebalance
                """,
                (
                    plan_id,
                    signal_date,
                    exec_date,
                    json.dumps(target_weights, sort_keys=True),
                    status,
                    utc_now_iso(),
                    notes,
                    account_id,
                    strategy_id,
                    config_hash,
                    1 if is_rebalance else 0,
                ),
            )

    def update_plan_status(
        self, plan_id: str, status: str, *, notes: str | None = None
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE plans SET
                    status = ?,
                    notes = COALESCE(?, notes)
                WHERE plan_id = ?
                """,
                (status, notes, plan_id),
            )

    @staticmethod
    def _decode_plan(row: sqlite3.Row) -> dict[str, Any]:
        out = dict(row)
        out["target_weights"] = json.loads(out["target_weights_json"])
        out["is_rebalance"] = bool(out.get("is_rebalance", 1))
        return out

    def get_plan(self, plan_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM plans WHERE plan_id = ?", (plan_id,)
            ).fetchone()
            return self._decode_plan(row) if row is not None else None

    def find_plans_by_exec_date(
        self,
        exec_date: str,
        *,
        account_id: str = "",
        strategy_id: str = "us_etf_rotation",
        statuses: tuple[str, ...] = ("PLANNED", "EXECUTING", "PARTIAL"),
    ) -> list[dict[str, Any]]:
        placeholders = ",".join("?" for _ in statuses)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM plans
                WHERE exec_date = ?
                  AND is_rebalance = 1
                  AND (account_id = ? OR account_id = '')
                  AND strategy_id = ?
                  AND status IN ({placeholders})
                ORDER BY created_at_utc, plan_id
                """,
                (exec_date, account_id, strategy_id, *statuses),
            ).fetchall()
            return [self._decode_plan(r) for r in rows]

    def latest_effective_plan(
        self,
        as_of_date: str,
        *,
        account_id: str | None = None,
        strategy_id: str | None = None,
    ) -> dict[str, Any] | None:
        with self._connect() as conn:
            clauses = ["exec_date <= ?", "is_rebalance = 1"]
            params: list[Any] = [as_of_date]
            if account_id is not None:
                clauses.append("(account_id = ? OR account_id = '')")
                params.append(account_id)
            if strategy_id is not None:
                clauses.append("strategy_id = ?")
                params.append(strategy_id)
            sql = (
                "SELECT * FROM plans WHERE "
                + " AND ".join(clauses)
                + " ORDER BY exec_date DESC, created_at_utc DESC LIMIT 1"
            )
            row = conn.execute(sql, params).fetchone()
            return self._decode_plan(row) if row is not None else None

    def save_dry_run_previews(
        self, plan_id: str, exec_date: str, rows: list[dict[str, Any]]
    ) -> None:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute("DELETE FROM dry_run_previews WHERE plan_id = ?", (plan_id,))
            for r in rows:
                conn.execute(
                    """
                    INSERT INTO dry_run_previews (
                        plan_id, exec_date, symbol, side, qty, limit_price, ref_price, created_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        plan_id,
                        exec_date,
                        str(r["symbol"]),
                        str(r["side"]),
                        int(r["qty"]),
                        float(r["limit_price"]),
                        float(r["ref_price"]),
                        now,
                    ),
                )

    def list_dry_run_previews(self, plan_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM dry_run_previews WHERE plan_id = ? ORDER BY preview_id",
                (plan_id,),
            ).fetchall()
            return [dict(r) for r in rows]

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
        account_id: str = "",
        strategy_id: str = "us_etf_rotation",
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
                    qty, limit_price, ref_price, status, updated_at_utc, account_id, strategy_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'PLANNED', ?, ?, ?)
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
                    account_id,
                    strategy_id,
                ),
            )
        order = self.get_order(client_order_id)
        assert order is not None
        return order

    def prepare_order_for_submit(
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
        account_id: str = "",
        strategy_id: str = "us_etf_rotation",
    ) -> dict[str, Any]:
        """Atomically persist fresh parameters and transition order to SUBMITTING before broker RPC."""
        now = utc_now_iso()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM orders WHERE client_order_id = ?",
                (client_order_id,),
            ).fetchone()
            if row is not None:
                status = str(row["status"])
                if status in (
                    "SUBMITTING",
                    "SUBMITTED",
                    "PARTIAL",
                    "CANCEL_PENDING",
                    "UNKNOWN",
                ):
                    conn.rollback()
                    raise RuntimeError(
                        f"refusing duplicate submit for {client_order_id} in status {status}"
                    )
                if status in ("FILLED", "CANCELED", "REJECTED"):
                    conn.rollback()
                    return dict(row)
                conn.execute(
                    """
                    UPDATE orders SET
                        plan_id = ?,
                        signal_date = ?,
                        exec_date = ?,
                        symbol = ?,
                        side = ?,
                        qty = ?,
                        limit_price = ?,
                        ref_price = ?,
                        status = 'SUBMITTING',
                        submitted_at_utc = ?,
                        updated_at_utc = ?,
                        account_id = ?,
                        strategy_id = ?,
                        error = ''
                    WHERE client_order_id = ?
                    """,
                    (
                        plan_id,
                        signal_date,
                        exec_date,
                        symbol,
                        side,
                        qty,
                        limit_price,
                        ref_price,
                        now,
                        now,
                        account_id,
                        strategy_id,
                        client_order_id,
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO orders (
                        client_order_id, plan_id, signal_date, exec_date, symbol, side,
                        qty, limit_price, ref_price, status, submitted_at_utc, updated_at_utc,
                        account_id, strategy_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'SUBMITTING', ?, ?, ?, ?)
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
                        now,
                        account_id,
                        strategy_id,
                    ),
                )
            conn.commit()
            updated = conn.execute(
                "SELECT * FROM orders WHERE client_order_id = ?",
                (client_order_id,),
            ).fetchone()
            assert updated is not None
            return dict(updated)
        except Exception:
            if conn.in_transaction:
                conn.rollback()
            raise
        finally:
            conn.close()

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
        filled_at_utc: str | None = None,
        fill_exec_date: str | None = None,
    ) -> None:
        now = utc_now_iso()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            order_row = conn.execute(
                "SELECT * FROM orders WHERE client_order_id = ?",
                (client_order_id,),
            ).fetchone()
            if order_row is None:
                conn.rollback()
                raise ValueError(f"unknown client_order_id: {client_order_id}")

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
                    now,
                    error,
                    client_order_id,
                ),
            )

            new_qty = int(filled_qty or 0)
            if new_qty > 0 and filled_avg_price is not None:
                prev_fills = conn.execute(
                    "SELECT qty, price FROM order_fills WHERE client_order_id = ?",
                    (client_order_id,),
                ).fetchall()
                recorded_qty = sum(int(r["qty"]) for r in prev_fills)
                recorded_notional = sum(
                    int(r["qty"]) * float(r["price"]) for r in prev_fills
                )
                delta_qty = new_qty - recorded_qty
                if delta_qty > 0:
                    total_notional = new_qty * float(filled_avg_price)
                    delta_px = (total_notional - recorded_notional) / delta_qty
                    if delta_px <= 0:
                        delta_px = float(filled_avg_price)
                    fill_ts = filled_at_utc or submitted_at_utc or now
                    ex_d = fill_exec_date or (
                        str(filled_at_utc)[:10]
                        if filled_at_utc
                        else str(order_row["exec_date"])
                    )
                    fill_id = f"{client_order_id}-f-{len(prev_fills) + 1}"
                    conn.execute(
                        """
                        INSERT INTO order_fills (
                            fill_id, client_order_id, exec_date, filled_at_utc,
                            symbol, side, qty, price, source
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'broker')
                        """,
                        (
                            fill_id,
                            client_order_id,
                            ex_d,
                            fill_ts,
                            str(order_row["symbol"]),
                            str(order_row["side"]),
                            delta_qty,
                            round(delta_px, 6),
                        ),
                    )
            conn.commit()
        except Exception:
            if conn.in_transaction:
                conn.rollback()
            raise
        finally:
            conn.close()

    def record_fill(
        self,
        *,
        fill_id: str,
        client_order_id: str,
        exec_date: str,
        filled_at_utc: str,
        symbol: str,
        side: str,
        qty: int,
        price: float,
        source: str = "broker",
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO order_fills (
                    fill_id, client_order_id, exec_date, filled_at_utc,
                    symbol, side, qty, price, source
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    fill_id,
                    client_order_id,
                    exec_date,
                    filled_at_utc,
                    symbol,
                    side,
                    qty,
                    price,
                    source,
                ),
            )

    def list_fills(
        self, *, as_of_date: str | None = None, as_of_utc: str | None = None
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if as_of_date is not None:
            clauses.append("exec_date <= ?")
            params.append(as_of_date)
        if as_of_utc is not None:
            clauses.append("filled_at_utc <= ?")
            params.append(as_of_utc)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM order_fills {where} ORDER BY exec_date, filled_at_utc, fill_id",
                params,
            ).fetchall()
            return [dict(r) for r in rows]

    def unresolved_orders(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM orders
                WHERE status IN ('SUBMITTING', 'SUBMITTED', 'PARTIAL', 'CANCEL_PENDING', 'UNKNOWN')
                ORDER BY updated_at_utc, client_order_id
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def daily_executed_notional(
        self,
        exec_date: str,
        *,
        account_id: str = "",
        strategy_id: str = "us_etf_rotation",
    ) -> float:
        """Return total executed/in-flight notional for exec_date so retries cannot bypass daily turnover."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT qty, limit_price, filled_qty, filled_avg_price, status
                FROM orders
                WHERE exec_date = ?
                  AND (account_id = ? OR account_id = '')
                  AND strategy_id = ?
                  AND status NOT IN ('PLANNED', 'CANCELED', 'REJECTED')
                """,
                (exec_date, account_id, strategy_id),
            ).fetchall()
        total = 0.0
        for r in rows:
            f_qty = int(r["filled_qty"] or 0)
            if r["status"] == "FILLED" and f_qty > 0 and r["filled_avg_price"] is not None:
                total += f_qty * float(r["filled_avg_price"])
            elif r["status"] in ("SUBMITTING", "SUBMITTED", "PARTIAL", "CANCEL_PENDING", "UNKNOWN"):
                total += int(r["qty"]) * float(r["limit_price"])
            elif f_qty > 0 and r["filled_avg_price"] is not None:
                total += f_qty * float(r["filled_avg_price"])
        return total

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
        pay_date: str | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO corporate_actions (symbol, ex_date, cash_dividend, split_ratio, pay_date, recorded_at_utc)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol, ex_date) DO UPDATE SET
                    cash_dividend = excluded.cash_dividend,
                    split_ratio = excluded.split_ratio,
                    pay_date = COALESCE(excluded.pay_date, corporate_actions.pay_date),
                    recorded_at_utc = excluded.recorded_at_utc
                """,
                (symbol, ex_date, cash_dividend, split_ratio, pay_date, utc_now_iso()),
            )

    def list_corporate_actions(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM corporate_actions ORDER BY ex_date, symbol"
            ).fetchall()
            return [dict(r) for r in rows]
