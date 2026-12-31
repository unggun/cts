"""The paper trader stops soon after SIGTERM/SIGINT: real process, real signal."""
import select
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
LIMIT = 5  # seconds from signal to exit

# Runs a real PaperTrader on a temporary database. Prints READY at the moment
# the test should send the signal.
CHILD = r'''
import sys, time
from src.config import load_config
scenario, db = sys.argv[1:]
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
if scenario == "trade":
    class Conn:
        """Holds the trade open between its INSERT and its commit."""
        def __init__(self, conn): self.conn = conn
        def cursor(self): return self.conn.cursor()
        def commit(self):
            ready()
            time.sleep(1)
            self.conn.commit()
    def process(pair, timeframe):
        print("PROCESS", pair)
        conn = pt.get_connection()
        trader._open_position(Conn(conn), pair, {"entry": 100.0, "stop_loss": 90.0,
                              "risk": 10.0, "target": 130.0}, {})
        conn.close()
    trader._process_pair = process
trader.start()
'''


def stop(scenario, sig, db):
    child = subprocess.Popen([sys.executable, "-u", "-c", CHILD, scenario, str(db)], cwd=ROOT,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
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


def test_open_trade_is_finished_and_no_new_one_started(tmp_path):
    out = stop("trade", signal.SIGTERM, tmp_path / "t.db")
    assert out.count("PROCESS") == 1
    conn = sqlite3.connect(tmp_path / "t.db")
    rows = conn.execute("SELECT pair, entry_price FROM trade_journal").fetchall()
    conn.close()
    assert rows == [("BTC/IDR", 100.0)]
