"""The paper account: restarts, crashes, carried-over positions, reports."""
import json
import os
import random
import signal

import pandas as pd
import pytest

import src.execution.account as acct
import src.execution.paper_trader as pt
from src.data.database import get_connection, init_db
from tests.test_costs import _config, _trader, db  # noqa: F401 (fixture)

BAR = pd.Timestamp("2026-12-31 10:00")
LEVELS = {"entry": 100.0, "stop_loss": 90.0, "target": 150.0, "risk": 10.0}
PAIRS = ["BTC/IDR", "ETH/IDR", "SOL/IDR", "BNB/IDR", "XRP/IDR", "DOGE/IDR"]


def _state(path, strategy="fake"):
    """Everything a restart must bring back, straight from the database."""
    conn = get_connection(path)
    try:
        return {
            "accounts": [tuple(r) for r in conn.execute("SELECT * FROM paper_accounts")],
            "candles": acct.load_used_candles(conn, strategy),
            "trades": [tuple(r) for r in conn.execute("SELECT * FROM trade_journal ORDER BY id")],
        }
    finally:
        conn.close()


def _in_child_killed(work):
    """Run ``work`` in a child process that must die from SIGKILL (no cleanup at all)."""
    pid = os.fork()
    if pid == 0:
        try:
            work()
        finally:
            os._exit(1)  # reached only if work() returned or raised instead of dying
    _, status = os.waitpid(pid, 0)
    return os.WIFSIGNALED(status) and os.WTERMSIG(status) == signal.SIGKILL


def _die():
    os.kill(os.getpid(), signal.SIGKILL)


def _check(trader):
    a = trader._account()
    assert a["cash"] >= 0
    assert abs(acct.discrepancy(a)) < 0.01
    return a


# ── Restarts ────────────────────────────────────────────────────────────

def test_first_start_creates_one_account_and_restarts_never_another(db, monkeypatch):
    t = _trader(monkeypatch, _config())
    assert t._account()["cash"] == 10_000_000
    conn = get_connection(db)
    assert t._open_position(conn, "BTC/IDR", LEVELS, {}, BAR) is None
    t._close_position(conn, "BTC/IDR", 80.0, "stop_loss")
    conn.close()
    before = _state(db)

    config = dict(_config(), simulation={"initial_capital": 99_000_000})  # ignored: it exists
    for _ in range(3):
        t = _trader(monkeypatch, config)
    assert _state(db) == before
    assert _check(t)["capital"] < 10_000_000


def test_lost_account_row_is_not_replaced_with_fresh_capital(db, monkeypatch):
    t = _trader(monkeypatch, _config())
    conn = get_connection(db)
    t._open_position(conn, "BTC/IDR", LEVELS, {}, BAR)
    conn.execute("DELETE FROM paper_accounts")
    conn.commit()
    conn.close()
    with pytest.raises(RuntimeError, match="refusing"):
        _trader(monkeypatch, _config())


def test_kill_in_the_middle_of_an_open_trade(db, monkeypatch):
    def work():
        t = _trader(monkeypatch, _config())
        conn = get_connection(db)
        t._open_position(conn, "BTC/IDR", LEVELS, {"rsi": 31.5}, BAR)
        pos = t.positions["BTC/IDR"]
        t._update_stop(conn, pos, 112.0, 130.0)
        with open(db + ".mem", "w") as f:
            json.dump({"positions": t.positions, "bars": {k: str(v) for k, v in
                                                          t._last_signal_bar.items()},
                       "cash": t._account()["cash"]}, f)
        _die()

    assert _in_child_killed(work)
    memory = json.load(open(db + ".mem"))
    os.unlink(db + ".mem")
    before = _state(db)

    t = _trader(monkeypatch, _config())
    assert _state(db) == before
    pos = dict(t.positions["BTC/IDR"])
    memory["positions"]["BTC/IDR"].pop("is_ath"), pos.pop("is_ath")
    assert pos == memory["positions"]["BTC/IDR"]
    assert t._last_signal_bar == {k: pd.Timestamp(v) for k, v in memory["bars"].items()}
    assert _check(t)["cash"] == memory["cash"]


@pytest.mark.parametrize("action", ["open", "close", "skip"])
def test_kill_at_every_database_step_leaves_all_or_nothing(db, monkeypatch, action):
    t = _trader(monkeypatch, _config())
    if action == "close":
        conn = get_connection(db)
        t._open_position(conn, "BTC/IDR", LEVELS, {}, BAR)
        conn.close()
    start = _state(db)

    def act(trader, conn):
        if action == "open":
            trader._open_position(conn, "BTC/IDR", LEVELS, {}, BAR)
        elif action == "close":
            trader._close_position(conn, "BTC/IDR", 120.0, "target")
        else:
            trader._use_candle(conn, "BTC/IDR", BAR)

    committed = False
    for step in range(1, 20):
        def work():
            conn = get_connection(db)
            seen = [0]

            def trace(_sql):
                seen[0] += 1
                if seen[0] == step:
                    _die()
            conn.set_trace_callback(trace)
            act(t, conn)
            _die()  # every step ran: killed right after the commit
        assert _in_child_killed(work)
        state = _state(db)
        fresh = _trader(monkeypatch, _config())
        _check(fresh)
        assert _state(db) == state
        if state != start:
            committed = True
            break
    assert committed and step >= 4  # BEGIN, writes and COMMIT were each interrupted once
    if action != "close":
        assert fresh._last_signal_bar == {"BTC/IDR": BAR}
    assert ("BTC/IDR" in fresh.positions) == (action == "open")
    assert len(state["trades"]) == (0 if action == "skip" else 1)


def test_eight_traders_starting_at_once_on_an_old_database(tmp_path):
    path = str(tmp_path / "old.db")
    init_db(path)
    conn = get_connection(path)
    for column in ("account", "entry_cost", "highest_high", "costs_json"):
        conn.execute(f"ALTER TABLE trade_journal DROP COLUMN {column}")
    conn.execute("ALTER TABLE backtest_trades DROP COLUMN costs_json")
    conn.execute("DROP TABLE paper_accounts")
    conn.execute("DROP TABLE paper_signal_candles")
    conn.commit()
    conn.close()

    ready, go = os.pipe()
    children = []
    for i in range(16):                 # eight strategies, each started twice
        pid = os.fork()
        if pid == 0:
            code = 1
            try:
                os.close(go)
                os.read(ready, 1)       # returns for everyone when the parent closes it
                init_db(path)
                conn = get_connection(path)
                with acct.transaction(conn):
                    acct.open_account(conn, f"s{i % 8}", 10_000_000)
                code = 0
            finally:
                os._exit(code)
        children.append(pid)
    os.close(ready)
    os.close(go)
    assert [os.waitpid(p, 0)[1] for p in children] == [0] * 16
    conn = get_connection(path)
    rows = conn.execute("SELECT strategy, cash FROM paper_accounts ORDER BY strategy").fetchall()
    conn.close()
    assert [tuple(r) for r in rows] == [(f"s{i}", 10_000_000) for i in range(8)]


# ── Cash and limits ─────────────────────────────────────────────────────

@pytest.mark.parametrize("seed", range(4))
def test_random_trading_keeps_the_account_consistent(db, monkeypatch, seed):
    rng = random.Random(seed)
    t = _trader(monkeypatch, _config())
    conn = get_connection(db)
    for step in range(120):
        pair = rng.choice(PAIRS)
        if pair in t.positions:
            entry = t.positions[pair]["entry_price"]
            t._close_position(conn, pair, entry * rng.uniform(0.6, 1.4), "random")
        else:
            before = t._account()
            entry = 10 ** rng.uniform(2, 9)
            levels = {"entry": entry, "stop_loss": entry * rng.uniform(0.6, 0.9999)}
            if t._open_position(conn, pair, levels, {}, BAR + pd.Timedelta(hours=step)) is None:
                spent = before["cash"] - t._account()["cash"]
                assert spent <= 0.30 * before["capital"] + 1e-6
        a = _check(t)
        assert a["capital"] == pytest.approx(
            a["cash"] + sum(p["entry_cost"] for p in t.positions.values()), abs=0.01)
    conn.close()


def test_buying_with_too_little_cash_uses_the_candle_and_changes_nothing_else(db, monkeypatch):
    t = _trader(monkeypatch, _config())
    conn = get_connection(db)
    conn.execute("UPDATE paper_accounts SET cash=500, initial_capital=500")
    conn.commit()
    assert "not enough cash" in t._open_position(conn, "BTC/IDR", LEVELS, {}, BAR)
    conn.close()
    assert t.positions == {} and t._last_signal_bar == {"BTC/IDR": BAR}
    state = _state(db)
    assert state["trades"] == [] and state["candles"] == {"BTC/IDR": BAR}


# ── Carried-over positions ──────────────────────────────────────────────

def _old_position(conn, pair, strategy="fake"):
    conn.execute("INSERT INTO trade_journal (mode, pair, strategy, entry_time, entry_price, "
                 "stop_loss, take_profit, position_size) VALUES ('paper', ?, ?, "
                 "'2026-12-20T10:00:00', 100, 90, 150, 90000)", (pair, strategy))
    conn.commit()


def test_carried_over_positions_never_touch_the_account(db, monkeypatch):
    conn = get_connection(db)
    _old_position(conn, "BTC/IDR")
    _old_position(conn, "ETH/IDR")
    _old_position(conn, "SOL/IDR", strategy="other")
    t = _trader(monkeypatch, _config())
    marks = [r["account"] for r in conn.execute("SELECT account FROM trade_journal ORDER BY id")]
    assert marks == [acct.CARRIED_OVER, acct.CARRIED_OVER, None]  # only its own strategy's

    fresh = t._account()
    assert (fresh["cash"], fresh["capital"], fresh["open"]) == (10e6, 10e6, 0)
    t._close_position(conn, "BTC/IDR", 60.0, "stop_loss")
    assert t._account() == fresh
    row = conn.execute("SELECT * FROM trade_journal WHERE id=1").fetchone()
    assert row["pnl_absolute"] < 0 and row["account"] == acct.CARRIED_OVER

    t = _trader(monkeypatch, _config())  # restart: still marked, still apart
    assert list(t.positions) == ["ETH/IDR"] and t._account() == fresh
    conn.close()


def _signal_trader(db, monkeypatch, forming_close=100.0):
    """A trader whose last closed candle has a buy signal."""
    now = pd.Timestamp.now("UTC").tz_localize(None).floor("h")
    df = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1.0},
                      index=pd.date_range(end=now, periods=80, freq="1h"))
    df.iloc[-1, df.columns.get_loc("close")] = forming_close

    def detect(frame, params):
        frame = frame.copy()
        frame["sig"] = None
        frame.iloc[-2, frame.columns.get_loc("sig")] = "buy"
        return frame
    monkeypatch.setitem(pt.STRATEGY_REGISTRY, "fake", (detect, "sig", lambda *a: {
        "entry": 100.0, "stop_loss": 90.0, "target": 150.0, "risk": 10.0, "risk_reward": 5.0}))
    monkeypatch.setattr(pt, "load_ohlcv", lambda *a: df)
    monkeypatch.setattr(pt, "extract_features", lambda *a: {"rsi": 50.0})
    monkeypatch.setattr(pt.PaperTrader, "_fetch_candles", lambda *a: [])

    def start():
        return _trader(monkeypatch, _config())
    return start, df.index[-2]


def test_same_candle_is_not_traded_again_after_a_restart(db, monkeypatch):
    start, bar = _signal_trader(db, monkeypatch)
    t = start()
    t._process_pair("BTC/IDR", "1h")
    conn = get_connection(db)
    t._close_position(conn, "BTC/IDR", 95.0, "manual")
    conn.close()
    t = start()
    t._process_pair("BTC/IDR", "1h")
    assert t.positions == {} and t._last_signal_bar == {"BTC/IDR": bar}


@pytest.mark.parametrize("why", ["holding", "limit", "filter", "gate", "below_stop", "reward"])
def test_a_signal_that_was_turned_down_stays_used(db, monkeypatch, why):
    """Every outcome uses the candle: once the obstacle is gone it is still not bought."""
    start, bar = _signal_trader(db, monkeypatch, forming_close={"below_stop": 89.5,
                                                                "reward": 130.0}.get(why, 100.0))
    conn = get_connection(db)
    old = {"holding": ["BTC/IDR"], "limit": ["ETH/IDR", "SOL/IDR", "XRP/IDR"]}.get(why, [])
    for pair in old:                    # carried-over positions block and count too
        _old_position(conn, pair)
    t = start()
    if why == "filter":
        t.filters = [{"feature": "rsi", "operator": ">=", "threshold": 1, "rule_type": "skip"}]
    if why == "gate":
        t.gate = True
        monkeypatch.setattr(pt, "gate_blocks", lambda f: True)
    t._process_pair("BTC/IDR", "1h")
    assert sorted(t.positions) == sorted(old)
    assert t._last_signal_bar == {"BTC/IDR": bar}

    for pair in old:
        t._close_position(conn, pair, 100.0, "manual")
    conn.close()
    t = start()                         # restarted, nothing in the way any more
    t._process_pair("BTC/IDR", "1h")
    assert t.positions == {}


# ── Reports ─────────────────────────────────────────────────────────────

def test_reports_use_the_account_and_keep_old_trades_apart(db, monkeypatch, capsys):
    from src.execution import live_readiness as lr, positions, telegram_bot as tb
    conn = get_connection(db)
    _old_position(conn, "BTC/IDR")
    _old_position(conn, "ETH/IDR")
    t = _trader(monkeypatch, _config())
    t._open_position(conn, "SOL/IDR", LEVELS, {}, BAR)
    t._open_position(conn, "XRP/IDR", LEVELS, {}, BAR)
    t._close_position(conn, "XRP/IDR", 120.0, "target")
    t._close_position(conn, "BTC/IDR", 60.0, "stop_loss")
    conn.execute("UPDATE trade_journal SET entry_time = datetime('now')")
    conn.commit()
    conn.close()

    report = lr.build_report("fake", db_path=db)
    assert report["paper"]["current"]["closed"] == 1
    assert report["paper"]["current"]["win_rate"] == 1.0
    assert report["paper"]["old_account"]["closed"] == 1
    text = lr.format_text(report)
    assert "(not counted)" in text and f"{t._account()['capital']:,.0f} IDR capital" in text

    for module in (tb, positions):
        monkeypatch.setattr(module, "init_db", lambda: None)
        monkeypatch.setattr(module, "get_connection", lambda: get_connection(db))
    bot = object.__new__(tb.TelegramBot)
    a = t._account()
    lines = bot._cmd_equity([]).splitlines()
    account, = [x for x in lines if "cash" in x]
    assert f"{a['capital']:,.0f} IDR" in account and f"cash {a['cash']:,.0f}" in account
    assert [("1 pos (SOL/IDR)" in x, "before the account" in x) for x in lines
            if " pos (" in x] == [(True, False), (False, True)]
    assert [("+" in x.split("|")[-1], "before the account" in x) for x in lines
            if "1 trades" in x] == [(True, False), (False, True)]
    listed = bot._cmd_positions([])
    assert listed.count("opened before the paper account") == 1
    positions.print_positions(positions.get_open_positions())
    assert capsys.readouterr().out.count("from before the paper account") == 1


def test_journal_drawdown_never_adds_old_and_new_trades_together():
    from datetime import datetime
    from src.learning.journal import paper_stats
    trade = lambda i, account: {"entry_time": f"2026-12-0{i}", "exit_time": f"2026-12-0{i}",
                                "pnl_pct": -0.01, "pnl_absolute": -100_000, "account": account}
    s = paper_stats([trade(1, None), trade(2, acct.CARRIED_OVER), trade(3, acct.ACCOUNT)],
                    datetime(2026, 12, 1), None, 1_000_000)
    assert s["closed"] == 3 and s["max_drawdown"] == pytest.approx(0.2)


# ── Two traders on one account, failed writes, stop requests ────────────

def test_two_running_traders_cannot_credit_or_buy_twice(db, monkeypatch):
    first = _trader(monkeypatch, _config())
    conn = get_connection(db)
    first._open_position(conn, "BTC/IDR", LEVELS, {}, BAR)
    second = _trader(monkeypatch, _config())
    first._close_position(conn, "BTC/IDR", 120.0, "target")
    state = _state(db)
    second._close_position(conn, "BTC/IDR", 125.0, "target")
    assert second.positions == {} and _state(db) == state
    _check(second)

    later = BAR + pd.Timedelta(hours=1)
    first._open_position(conn, "ETH/IDR", LEVELS, {}, later)
    state = _state(db)
    assert "another running trader" in second._open_position(conn, "ETH/IDR", LEVELS, {}, later)
    assert second.positions == {} and _state(db) == state
    conn.close()


def test_account_read_during_a_buy_is_from_one_moment(db, monkeypatch):
    t = _trader(monkeypatch, _config())
    reader, writer = get_connection(db), get_connection(db)
    statements = []

    def buy_after_the_first_read(sql):
        statements.append(sql)
        if len(statements) == 2:
            t._open_position(writer, "BTC/IDR", LEVELS, {}, BAR)
    reader.set_trace_callback(buy_after_the_first_read)
    assert acct.load_account(reader, "fake")["capital"] == pytest.approx(10e6)
    assert len(statements) == 1
    reader.close(), writer.close()


def test_failed_stop_write_is_tried_again(db, monkeypatch):
    start, _ = _signal_trader(db, monkeypatch)
    t = start()
    t._process_pair("BTC/IDR", "1h")          # buys at 100; the candle's high is 101
    write, calls = t._update_stop, []

    def flaky(*args):
        calls.append(args)
        if len(calls) == 1:
            raise OSError("disk full")
        write(*args)
    t._update_stop = flaky
    with pytest.raises(OSError):
        t._process_pair("BTC/IDR", "1h")
    assert t.positions["BTC/IDR"]["highest_high"] == 100.0
    t._process_pair("BTC/IDR", "1h")
    conn = get_connection(db)
    stored = conn.execute("SELECT highest_high FROM trade_journal").fetchone()[0]
    conn.close()
    assert stored == t.positions["BTC/IDR"]["highest_high"] == 101.0


def test_stop_during_a_sale_starts_no_new_buy_and_keeps_the_signal(db, monkeypatch):
    start, bar = _signal_trader(db, monkeypatch)
    conn = get_connection(db)
    t = start()
    t._open_position(conn, "BTC/IDR", dict(LEVELS, stop_loss=99.5), {},
                     bar - pd.Timedelta(hours=1))
    close = t._close_position

    def close_then_stop(*args):
        close(*args)
        t._shutdown(signal.SIGTERM, None)
    t._close_position = close_then_stop
    t._process_pair("BTC/IDR", "1h")          # low 99 hits the stop
    assert t.positions == {} and t._last_signal_bar["BTC/IDR"] != bar
    _check(t)

    t = start()                               # the restart deals with the signal
    t._process_pair("BTC/IDR", "1h")
    assert "BTC/IDR" in t.positions and t._last_signal_bar["BTC/IDR"] == bar
    conn.close()
