"""The paper trader stops soon after SIGTERM/SIGINT: real process, real signal."""
import select
import signal
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import pytest

from src.data.database import get_connection
from src.execution.account import discrepancy, load_account, load_used_candles

ROOT = Path(__file__).parent.parent
LIMIT = 5  # seconds from signal to exit

# Runs a real PaperTrader on a temporary database. Prints READY at the moment
# the test should send the signal.
CHILD = r'''
import sys, time
import pandas as pd
from src.config import load_config
scenario, db, statement = sys.argv[1:]
config = load_config("config.example.yaml")
config["database"]["path"] = db
config["notifications"]["telegram"]["enabled"] = False
config["trading"]["pairs"] = ["BTC/IDR", "ETH/IDR"]
import src.execution.paper_trader as pt

class Exchange:
    def fetch_ohlcv(self, *a, **k):
        if scenario == "retry":
            raise RuntimeError("exchange down")
        return []

pt.create_exchange = lambda config: Exchange()
trader = pt.PaperTrader("cvd", config)

def ready():
    print("READY", flush=True)

pause = trader._pause
def announced_pause(seconds):
    print("PAUSE", seconds)
    ready()
    return pause(seconds)
trader._pause = announced_pause

if scenario == "before_start":
    ready()
    time.sleep(1)
if scenario == "error":
    def broken(*a):
        raise RuntimeError("boom")
    trader._run_cycle = broken
if scenario in ("buy", "sell"):
    bar = pd.Timestamp("2026-12-31 10:00")
    levels = {"entry": 100.0, "stop_loss": 90.0, "risk": 10.0, "target": 130.0}
    if scenario == "sell":
        conn = pt.get_connection()
        trader._open_position(conn, "BTC/IDR", levels, {}, bar)
        conn.close()
    def hold(sql):
        """Hold the transaction open just before the chosen statement runs."""
        if sql.strip().startswith(statement):
            ready()
            time.sleep(1)
    def process(pair, timeframe):
        print("PROCESS", pair)
        conn = pt.get_connection()
        conn.set_trace_callback(hold)
        if scenario == "buy":
            trader._open_position(conn, pair, levels, {}, bar)
        else:
            trader._close_position(conn, pair, 120.0, "target")
        conn.close()
    trader._process_pair = process
trader.start()
'''


def stop(scenario, sig, db, statement=""):
    child = subprocess.Popen([sys.executable, "-u", "-c", CHILD, scenario, str(db),
                              statement], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        out, deadline = b"", time.monotonic() + 60
        while b"READY\n" not in out:
            assert select.select([child.stdout], [], [], max(0, deadline - time.monotonic()))[0], out
            chunk = child.stdout.read1()
            assert chunk, out.decode()
            out += chunk
        time.sleep(0.2)
        assert child.poll() is None, out.decode()
        sent = time.monotonic()
        child.send_signal(sig)
        rest, _ = child.communicate(timeout=20)
        took = time.monotonic() - sent
    finally:
        child.kill()
    out = (out + rest).decode()
    print(f"{scenario}: stopped in {took:.2f}s")
    assert child.returncode == 0, out
    assert "Paper trader stopped" in out
    assert took < LIMIT, out
    return out


@pytest.mark.parametrize("scenario,sig,waiting", [
    ("loop", signal.SIGTERM, "PAUSE 600"),
    ("loop", signal.SIGINT, "PAUSE 600"),
    ("error", signal.SIGTERM, "PAUSE 30"),
    ("retry", signal.SIGTERM, "PAUSE 5"),
])
def test_stops_while_waiting(tmp_path, scenario, sig, waiting):
    assert waiting in stop(scenario, sig, tmp_path / "t.db")


def test_signal_before_start_is_not_lost(tmp_path):
    assert "PAUSE" not in stop("before_start", signal.SIGTERM, tmp_path / "t.db")


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
@pytest.mark.parametrize("scenario,statement", [
    ("buy", "INSERT INTO trade_journal"), ("buy", "UPDATE paper_accounts"), ("buy", "COMMIT"),
    ("sell", "UPDATE trade_journal"), ("sell", "UPDATE paper_accounts"), ("sell", "COMMIT"),
])
def test_trade_in_progress_is_finished_and_no_new_one_started(tmp_path, scenario, statement, sig):
    """Cash, trade and used candle agree, whichever step the stop arrived at."""
    db = tmp_path / "t.db"
    out = stop(scenario, sig, db, statement)
    assert out.count("PROCESS") == 1
    conn = get_connection(str(db))
    trade, = conn.execute("SELECT * FROM trade_journal").fetchall()
    account = load_account(conn, "cvd")
    candles = load_used_candles(conn, "cvd")
    conn.close()
    assert (trade["pair"], trade["entry_price"]) == ("BTC/IDR", 100.0)
    assert candles == {"BTC/IDR": pd.Timestamp("2026-12-31 10:00")}
    assert abs(discrepancy(account)) < 0.01
    if scenario == "buy":
        assert trade["exit_time"] is None
        assert account["cash"] == pytest.approx(10_000_000 - trade["entry_cost"])
    else:
        assert trade["exit_price"] == 120.0
        assert account["cash"] == pytest.approx(10_000_000 + trade["pnl_absolute"])
    assert f"Cash: {account['cash']:,.0f} IDR" in out
