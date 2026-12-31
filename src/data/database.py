"""SQLite database schema and operations for the trading system."""
import sqlite3
import sys
import json
from datetime import datetime
from pathlib import Path
from typing import Optional

from src.config import get_db_path


def get_connection(db_path: str = None) -> sqlite3.Connection:
    """Get a database connection with row factory.

    Note: callers are responsible for calling .close() explicitly.
    Using the returned connection in a `with` block manages
    transactions only — it does NOT close the connection.
    """
    if db_path is None:
        db_path = get_db_path()
    conn = sqlite3.connect(db_path, timeout=60)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=60000")
    conn.execute("PRAGMA wal_autocheckpoint=100")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def _add_column(cur, table: str, column: str, sql_type: str):
    """Add a nullable column if it's missing. Safe when several processes start at once."""
    cur.execute(f"PRAGMA table_info({table})")
    if column in {row["name"] for row in cur.fetchall()}:
        return
    try:
        cur.execute(f"ALTER TABLE {table} ADD COLUMN {column} {sql_type}")
    except sqlite3.OperationalError as e:
        # Another process (paper trader, learning cycle) added it first.
        if "duplicate column" not in str(e):
            raise


def init_db(db_path: str = None):
    """Create all tables if they don't exist."""
    conn = get_connection(db_path)
    cur = conn.cursor()

    # ── OHLCV candle data ──
    cur.execute("""
        CREATE TABLE IF NOT EXISTS ohlcv (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            pair TEXT NOT NULL,
            timeframe TEXT NOT NULL,
            timestamp INTEGER NOT NULL,
            open REAL NOT NULL,
            high REAL NOT NULL,
            low REAL NOT NULL,
            close REAL NOT NULL,
            volume REAL NOT NULL,
            UNIQUE(pair, timeframe, timestamp)
        )
    """)
    cur.execute("""
        CREATE INDEX IF NOT EXISTS idx_ohlcv_lookup
        ON ohlcv(pair, timeframe, timestamp)
    """)

    # ── Backtest trades ──
    cur.execute("""
        CREATE TABLE IF NOT EXISTS backtest_trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            strategy TEXT NOT NULL,
            pair TEXT NOT NULL,
            timeframe TEXT NOT NULL,
            direction TEXT NOT NULL DEFAULT 'long',
            entry_time TEXT NOT NULL,
            entry_price REAL NOT NULL,
            exit_time TEXT,
            exit_price REAL,
            stop_loss REAL,
            take_profit REAL,
            position_size REAL,
            pnl_pct REAL,
            pnl_absolute REAL,
            exit_reason TEXT,
            features_json TEXT,
            created_at TEXT DEFAULT (datetime('now'))
        )
    """)

    # ── Strategy parameters (versioned) ──
    cur.execute("""
        CREATE TABLE IF NOT EXISTS strategy_parameters (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            strategy TEXT NOT NULL,
            version INTEGER NOT NULL,
            parameters_json TEXT NOT NULL,
            performance_json TEXT,
            source TEXT DEFAULT 'manual',
            notes TEXT,
            created_at TEXT DEFAULT (datetime('now')),
            UNIQUE(strategy, version)
        )
    """)

    # ── Auto-learning analysis results ──
    cur.execute("""
        CREATE TABLE IF NOT EXISTS learning_sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_type TEXT NOT NULL,
            strategy TEXT NOT NULL,
            pair TEXT,
            num_trades_analyzed INTEGER,
            findings_json TEXT,
            recommendations_json TEXT,
            applied INTEGER DEFAULT 0,
            created_at TEXT DEFAULT (datetime('now'))
        )
    """)

    # ── Monte Carlo simulation results ──
    cur.execute("""
        CREATE TABLE IF NOT EXISTS simulation_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            strategy TEXT NOT NULL,
            num_paths INTEGER,
            initial_capital REAL,
            median_final_equity REAL,
            mean_final_equity REAL,
            worst_final_equity REAL,
            best_final_equity REAL,
            probability_of_ruin REAL,
            max_drawdown_median REAL,
            max_drawdown_worst REAL,
            sharpe_ratio REAL,
            sortino_ratio REAL,
            profit_factor REAL,
            verdict TEXT,
            details_json TEXT,
            created_at TEXT DEFAULT (datetime('now'))
        )
    """)

    # ── Paper/live trade journal ──
    cur.execute("""
        CREATE TABLE IF NOT EXISTS trade_journal (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            mode TEXT NOT NULL DEFAULT 'paper',
            pair TEXT NOT NULL,
            strategy TEXT NOT NULL,
            direction TEXT NOT NULL DEFAULT 'long',
            entry_time TEXT NOT NULL,
            entry_price REAL NOT NULL,
            exit_time TEXT,
            exit_price REAL,
            stop_loss REAL,
            take_profit REAL,
            position_size REAL,
            pnl_pct REAL,
            pnl_absolute REAL,
            exit_reason TEXT,
            features_json TEXT,
            notes TEXT,
            created_at TEXT DEFAULT (datetime('now'))
        )
    """)

    # ── Migration: add protection_mode column if missing ──
    # Used by src/execution/live_trader.py to track exchange-side protection state.
    cur.execute("PRAGMA table_info(trade_journal)")
    existing_cols = {row["name"] for row in cur.fetchall()}
    if "protection_mode" not in existing_cols:
        cur.execute("ALTER TABLE trade_journal ADD COLUMN protection_mode TEXT")

    # ── Migration: persist protection order IDs for restart reconciliation ──
    # protection_order_id holds the OCO listClientOrderId or stop-only orderId.
    # protection_child_ids holds JSON-serialized (TP_id, SL_id) for OCO; NULL otherwise.
    cur.execute("PRAGMA table_info(trade_journal)")
    existing_cols = {row["name"] for row in cur.fetchall()}
    if "protection_order_id" not in existing_cols:
        cur.execute("ALTER TABLE trade_journal ADD COLUMN protection_order_id TEXT")
    if "protection_child_ids" not in existing_cols:
        cur.execute("ALTER TABLE trade_journal ADD COLUMN protection_child_ids TEXT")

    # ── Migration: which strategy_parameters row a paper trade was opened under ──
    # Written by src/execution/paper_trader.py; read by src/learning/journal.py.
    cur.execute("PRAGMA table_info(trade_journal)")
    if "param_id" not in {row["name"] for row in cur.fetchall()}:
        try:
            cur.execute("ALTER TABLE trade_journal ADD COLUMN param_id INTEGER")
        except sqlite3.OperationalError as e:
            if "duplicate column" not in str(e):
                raise

    # ── Migration: the cost rates each trade was charged ──
    # JSON from src/backtest/costs.py:costs_for_pair. NULL on trades from before
    # this column, and on live trades, whose P&L is the gross price change.
    for table in ("trade_journal", "backtest_trades"):
        _add_column(cur, table, "costs_json", "TEXT")

    # ── Paper accounts (src/execution/account.py) ──
    # account: 'paper' = the account's own trade, 'carried_over' = was open when the
    # account was created. entry_cost: cash spent on entry. highest_high: the trailing
    # stop's high-water mark, so a restart resumes with the same position.
    _add_column(cur, "trade_journal", "account", "TEXT")
    _add_column(cur, "trade_journal", "entry_cost", "REAL")
    _add_column(cur, "trade_journal", "highest_high", "REAL")
    cur.execute("""
        CREATE TABLE IF NOT EXISTS paper_accounts (
            strategy TEXT PRIMARY KEY,
            initial_capital REAL NOT NULL,
            cash REAL NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS paper_signal_candles (
            strategy TEXT NOT NULL,
            pair TEXT NOT NULL,
            candle TEXT NOT NULL,
            PRIMARY KEY (strategy, pair)
        )
    """)

    # ── Migration: holdout evaluation of each Claude proposal ──
    # Written by src/learning/promotion.py; read back into the next prompt.
    cur.execute("PRAGMA table_info(learning_sessions)")
    existing_cols = {row["name"] for row in cur.fetchall()}
    if "evaluation_json" not in existing_cols:
        try:
            cur.execute("ALTER TABLE learning_sessions ADD COLUMN evaluation_json TEXT")
        except sqlite3.OperationalError as e:
            # Another process (paper trader, learning cycle) added it first.
            if "duplicate column" not in str(e):
                raise

    # ── Regime gate decisions (src/learning/regime_gate.py) ──
    from src.learning.regime_gate import init_regime_gate_table
    init_regime_gate_table(conn)

    conn.commit()
    conn.close()
    print(f"Database initialized at {db_path or get_db_path()}", file=sys.stderr)


# ── OHLCV operations ──

def upsert_ohlcv(conn: sqlite3.Connection, pair: str, timeframe: str,
                  candles: list[list]):
    """Insert or update OHLCV candles. Each candle = [timestamp, O, H, L, C, V]."""
    cur = conn.cursor()
    cur.executemany("""
        INSERT INTO ohlcv (pair, timeframe, timestamp, open, high, low, close, volume)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(pair, timeframe, timestamp) DO UPDATE SET
            open=excluded.open, high=excluded.high, low=excluded.low,
            close=excluded.close, volume=excluded.volume
    """, [(pair, timeframe, c[0], c[1], c[2], c[3], c[4], c[5]) for c in candles])
    conn.commit()
    return cur.rowcount


def load_ohlcv(conn: sqlite3.Connection, pair: str, timeframe: str,
               start_ts: int = None, end_ts: int = None):
    """Load OHLCV data as a pandas DataFrame."""
    import pandas as pd
    query = "SELECT timestamp, open, high, low, close, volume FROM ohlcv WHERE pair=? AND timeframe=?"
    params = [pair, timeframe]
    if start_ts:
        query += " AND timestamp >= ?"
        params.append(start_ts)
    if end_ts:
        query += " AND timestamp <= ?"
        params.append(end_ts)
    query += " ORDER BY timestamp ASC"

    df = pd.read_sql_query(query, conn, params=params)
    if not df.empty:
        df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms")
        df.set_index("datetime", inplace=True)
    return df


# ── Trade operations ──

def save_backtest_trades(conn: sqlite3.Connection, trades: list[dict]):
    """Save a batch of backtest trades."""
    cur = conn.cursor()
    for t in trades:
        cur.execute("""
            INSERT INTO backtest_trades
            (run_id, strategy, pair, timeframe, direction, entry_time, entry_price,
             exit_time, exit_price, stop_loss, take_profit, position_size,
             pnl_pct, pnl_absolute, exit_reason, features_json, costs_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            t["run_id"], t["strategy"], t["pair"], t["timeframe"],
            t.get("direction", "long"), t["entry_time"], t["entry_price"],
            t.get("exit_time"), t.get("exit_price"), t.get("stop_loss"),
            t.get("take_profit"), t.get("position_size"),
            t.get("pnl_pct"), t.get("pnl_absolute"), t.get("exit_reason"),
            json.dumps(t.get("features", {})),
            json.dumps(t["costs"]) if t.get("costs") else None,
        ))
    conn.commit()


def load_backtest_trades(conn: sqlite3.Connection, run_id: str = None,
                         strategy: str = None, run_ids: list = None):
    """Load backtest trades as DataFrame.

    Pass ``run_ids`` to restrict the result to a specific set of runs
    (e.g. the pair-level runs produced by a single learning cycle).
    """
    import pandas as pd
    query = "SELECT * FROM backtest_trades WHERE 1=1"
    params = []
    if run_ids:
        placeholders = ",".join("?" * len(run_ids))
        query += f" AND run_id IN ({placeholders})"
        params.extend(run_ids)
    elif run_id:
        query += " AND run_id = ?"
        params.append(run_id)
    if strategy:
        query += " AND strategy = ?"
        params.append(strategy)
    query += " ORDER BY entry_time ASC"
    return pd.read_sql_query(query, conn, params=params)


# ── Parameter versioning ──

def save_parameters(conn: sqlite3.Connection, strategy: str,
                    parameters: dict, source: str = "manual",
                    performance: dict = None, notes: str = None,
                    commit: bool = True) -> int:
    """Save a new version of strategy parameters. Returns version number.

    Pass ``commit=False`` to make it part of a larger transaction.
    """
    cur = conn.cursor()
    cur.execute(
        "SELECT COALESCE(MAX(version), 0) FROM strategy_parameters WHERE strategy=?",
        (strategy,)
    )
    next_version = cur.fetchone()[0] + 1

    cur.execute("""
        INSERT INTO strategy_parameters (strategy, version, parameters_json,
                                         performance_json, source, notes)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (strategy, next_version, json.dumps(parameters),
          json.dumps(performance) if performance else None, source, notes))
    if commit:
        conn.commit()
    return next_version


def load_latest_parameter_row(conn: sqlite3.Connection, strategy: str) -> Optional[dict]:
    """Newest saved version as ``{"id", "version", "parameters"}``, or None."""
    row = conn.execute("""
        SELECT id, version, parameters_json FROM strategy_parameters
        WHERE strategy=? ORDER BY version DESC LIMIT 1
    """, (strategy,)).fetchone()
    if row is None:
        return None
    return {"id": row[0], "version": row[1], "parameters": json.loads(row[2])}


def load_latest_parameters(conn: sqlite3.Connection, strategy: str) -> Optional[dict]:
    """Load the latest parameter version for a strategy."""
    cur = conn.cursor()
    cur.execute("""
        SELECT parameters_json FROM strategy_parameters
        WHERE strategy=? ORDER BY version DESC LIMIT 1
    """, (strategy,))
    row = cur.fetchone()
    return json.loads(row[0]) if row else None


if __name__ == "__main__":
    init_db()
