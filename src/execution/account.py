"""Each strategy's paper account, stored in the database so it survives restarts.

* ``paper_accounts``: cash, one row per strategy, created once.
* ``paper_signal_candles``: the last candle whose buy signal was dealt with, per pair.
* ``trade_journal.account``: ``'paper'`` for the account's own trades,
  ``'carried_over'`` for positions that were already open when the account was
  created, NULL for older closed trades (and live trades). Only ``'paper'`` trades
  ever move cash.

Capital, the base for position sizes, is cash plus the entry cost of the account's
open positions. At all times: capital = starting capital + net P&L of its closed
trades. Every function here leaves committing to the caller's ``transaction``.
"""
from contextlib import contextmanager
from datetime import datetime

import pandas as pd

ACCOUNT = "paper"
CARRIED_OVER = "carried_over"


@contextmanager
def transaction(conn):
    """All or nothing. Takes the write lock first, so what is read inside is current."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


def open_account(conn, strategy: str, initial_capital: float) -> int:
    """Create the account if it doesn't exist, and mark positions it doesn't own.

    Returns how many open positions were newly marked as carried over. That runs on
    every start: an older version of the code may have opened one in between.
    """
    if load_account(conn, strategy) is None:
        if conn.execute("SELECT 1 FROM trade_journal WHERE mode='paper' AND strategy=? "
                        "AND account=? LIMIT 1", (strategy, ACCOUNT)).fetchone():
            raise RuntimeError(f"{strategy} has account trades but no paper_accounts row; "
                               "refusing to start over with fresh capital")
        conn.execute("INSERT INTO paper_accounts (strategy, initial_capital, cash, created_at) "
                     "VALUES (?, ?, ?, ?)", (strategy, initial_capital, initial_capital,
                                             datetime.now().isoformat()))
    return conn.execute("UPDATE trade_journal SET account=? WHERE mode='paper' AND strategy=? "
                        "AND exit_time IS NULL AND account IS NULL",
                        (CARRIED_OVER, strategy)).rowcount


def load_account(conn, strategy: str) -> dict | None:
    """``cash``, ``invested`` (entry cost of open positions), ``capital``, ``realized``
    (net P&L of closed trades), ``open``, ``closed`` and ``initial_capital``."""
    row = conn.execute("SELECT initial_capital, cash, created_at FROM paper_accounts "
                       "WHERE strategy=?", (strategy,)).fetchone()
    if row is None:
        return None
    t = conn.execute("""
        SELECT COALESCE(SUM(CASE WHEN exit_time IS NULL THEN entry_cost END), 0) AS invested,
               COALESCE(SUM(CASE WHEN exit_time IS NOT NULL THEN pnl_absolute END), 0) AS realized,
               COUNT(*) - COUNT(exit_time) AS open, COUNT(exit_time) AS closed
        FROM trade_journal WHERE mode='paper' AND strategy=? AND account=?
    """, (strategy, ACCOUNT)).fetchone()
    return {"strategy": strategy, "initial_capital": row["initial_capital"],
            "created_at": row["created_at"], "cash": row["cash"], "invested": t["invested"],
            "capital": row["cash"] + t["invested"], "realized": t["realized"],
            "open": t["open"], "closed": t["closed"]}


def discrepancy(account: dict) -> float:
    """IDR by which cash and the trade records disagree (0 when all is well)."""
    return account["capital"] - account["initial_capital"] - account["realized"]


def add_cash(conn, strategy: str, amount: float):
    conn.execute("UPDATE paper_accounts SET cash = cash + ? WHERE strategy=?",
                 (amount, strategy))


def mark_candle_used(conn, strategy: str, pair: str, candle):
    conn.execute("INSERT INTO paper_signal_candles (strategy, pair, candle) VALUES (?, ?, ?) "
                 "ON CONFLICT(strategy, pair) DO UPDATE SET candle=excluded.candle",
                 (strategy, pair, str(candle)))


def load_used_candles(conn, strategy: str) -> dict:
    return {r["pair"]: pd.Timestamp(r["candle"]) for r in conn.execute(
        "SELECT pair, candle FROM paper_signal_candles WHERE strategy=?", (strategy,))}
