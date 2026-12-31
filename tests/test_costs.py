"""Trading costs: rates, legacy config, paper/backtest parity, recording, migration."""
import json
import os
import sqlite3
import tempfile
from pathlib import Path

import pandas as pd
import pytest
import yaml

import src.backtest.costs as costs_mod
import src.execution.paper_trader as pt
from src.backtest.costs import costs_for_pair, net_pnl, trading_costs
from src.backtest.engine import STRATEGY_REGISTRY, BacktestEngine
from src.data.database import get_connection, init_db, load_backtest_trades, save_backtest_trades

EXAMPLE = yaml.safe_load(
    (Path(__file__).parent.parent / "config.example.yaml").read_text())
PAIRS = EXAMPLE["trading"]["pairs"]
FREE = {"buy_fee_pct": 0.0, "sell_fee_pct": 0.0, "price_cost_pct": 0.0}


@pytest.fixture(autouse=True)
def _reset_warning(monkeypatch):
    monkeypatch.setattr(costs_mod, "_warned", False)


@pytest.fixture
def db(monkeypatch):
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    init_db(path)
    monkeypatch.setattr(pt, "get_connection", lambda: get_connection(path))
    yield path
    os.unlink(path)


# ── Rates ───────────────────────────────────────────────────────────────

def test_net_pnl_zero_costs_matches_gross():
    pnl_abs, pnl_pct = net_pnl(100.0, 110.0, 2.0, FREE)
    assert pnl_abs == pytest.approx(20.0)
    assert pnl_pct == pytest.approx(0.10)


def test_net_pnl_charges_each_side_its_own_rate():
    pnl_abs, pnl_pct = net_pnl(100.0, 100.0, 1.0, {
        "buy_fee_pct": 0.002222, "sell_fee_pct": 0.004322, "price_cost_pct": 0.0005})
    paid, received = 100.05 * 1.002222, 99.95 * (1 - 0.004322)
    assert pnl_abs == pytest.approx(received - paid)
    assert pnl_pct == pytest.approx((received - paid) / paid)


def test_defaults_are_the_all_in_idr_rates():
    costs = trading_costs({})
    assert costs["buy_fee_pct"] == pytest.approx(0.0020 + 0.000222)
    assert costs["sell_fee_pct"] == pytest.approx(0.0020 + 0.000222 + 0.0021)
    assert costs["slippage_pct"] == 0.0005


def test_example_config_matches_the_code_defaults_and_covers_every_pair():
    assert trading_costs(EXAMPLE) == trading_costs({})
    assert set(PAIRS) | {"default"} == set(EXAMPLE["costs"]["half_spread_pct"])


def test_half_spread_and_slippage_are_not_added():
    costs = trading_costs({"costs": {"slippage_pct": 0.0005, "half_spread_pct": {
        "WIDE/IDR": 0.002, "TIGHT/IDR": 0.0001, "default": 0.001}}})
    assert costs_for_pair(costs, "WIDE/IDR")["price_cost_pct"] == 0.002
    assert costs_for_pair(costs, "TIGHT/IDR")["price_cost_pct"] == 0.0005
    assert costs_for_pair(costs, "OTHER/IDR")["price_cost_pct"] == 0.001


def test_partial_spread_config_keeps_the_other_measured_pairs():
    costs = trading_costs({"costs": {"half_spread_pct": {"BTC/IDR": 0.003, "NEW/IDR": None}}})
    assert costs["half_spread_pct"]["BTC/IDR"] == 0.003
    assert costs["half_spread_pct"]["ETH/IDR"] == \
        costs_mod.DEFAULT_HALF_SPREAD_PCT["ETH/IDR"]
    assert costs_for_pair(costs, "NEW/IDR") == costs_for_pair(costs, "OTHER/IDR")


@pytest.mark.parametrize("bad", [
    {"buy_fee_pct": 0.2222}, {"sell_fee_pct": -0.001}, {"slippage_pct": "abc"},
    {"half_spread_pct": {"BTC/IDR": 0.09}}, {"half_spread_pct": 0.0005}])
def test_implausible_costs_are_refused(bad):
    with pytest.raises(ValueError, match="costs"):
        trading_costs({"costs": bad})


# ── Old config ──────────────────────────────────────────────────────────

def test_legacy_fee_is_ignored_with_one_warning(capsys):
    old = {"costs": {"fee_pct": 0.001, "slippage_pct": 0.0005}}
    assert trading_costs(old) == trading_costs({})
    trading_costs(old)
    err = capsys.readouterr().err
    assert err.count("costs.fee_pct (0.001)") == 1
    assert "IGNORED" in err and "0.2222%" in err and "0.4322%" in err


def test_legacy_fee_next_to_new_fees_uses_the_new_ones(capsys):
    costs = trading_costs({"costs": {"fee_pct": 0.001, "buy_fee_pct": 0.003,
                                     "sell_fee_pct": 0.005}})
    assert (costs["buy_fee_pct"], costs["sell_fee_pct"]) == (0.003, 0.005)
    assert "IGNORED" in capsys.readouterr().err


def test_new_config_does_not_warn(capsys):
    trading_costs(EXAMPLE)
    assert capsys.readouterr().err == ""


def test_old_style_costs_dict_cannot_reach_a_trade():
    with pytest.raises(KeyError):
        costs_for_pair({"fee_pct": 0.001, "slippage_pct": 0.0005}, "BTC/IDR")


# ── Backtest engine and paper trader agree ──────────────────────────────

def _trader(monkeypatch, config, strategy="fake"):
    monkeypatch.setattr(pt, "create_exchange", lambda cfg: None)
    monkeypatch.setattr(pt, "init_db", lambda: None)
    monkeypatch.setattr(pt.signal, "signal", lambda *a: None)
    monkeypatch.setattr(pt.PaperTrader, "_read_learned_state", lambda self: (None, []))
    monkeypatch.setattr(pt.PaperTrader, "_read_gate", lambda self: False)
    return pt.PaperTrader(strategy, config)


def _config(**costs):
    return {"trading": {"pairs": PAIRS, "timeframes": ["1h"]}, "costs": costs,
            "risk": {"max_position_pct": 0.05, "max_positions": 3}}


@pytest.mark.parametrize("pair", PAIRS + ["OTHER/IDR"])
@pytest.mark.parametrize("exit_price", [90.0, 100.0, 140.0])
def test_paper_and_backtest_charge_identical_costs(db, monkeypatch, pair, exit_price):
    """Same pair, entry, exit and size: identical costs and net P&L, to the last digit."""
    n = 60
    df = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
                       "volume": 1.0}, index=pd.date_range("2026-01-01", periods=n, freq="1h"))
    df.iloc[-1, df.columns.get_loc("close")] = exit_price  # closed at the end of data

    def detect(frame, params):
        frame = frame.copy()
        frame["sig"] = None
        frame.iloc[n - 5, frame.columns.get_loc("sig")] = "buy"
        return frame

    levels = {"entry": 100.0, "stop_loss": 80.0, "target": 200.0, "risk": 20.0,
              "risk_reward": 5.0}
    monkeypatch.setitem(STRATEGY_REGISTRY, "fake", (detect, "sig", lambda *a: dict(levels)))
    config = _config(half_spread_pct={"BTC/IDR": 0.0011, "OTHER/IDR": 0.0033})

    engine = BacktestEngine("fake", {"risk": config["risk"]}, 10_000_000,
                            costs=trading_costs(config), filters=[])
    engine.run(df, pair, "1h", btc_df=df)
    replay, = engine.trades

    trader = _trader(monkeypatch, config)
    conn = get_connection(db)
    trader._open_position(conn, pair, levels, {})
    trader._close_position(conn, pair, exit_price, "manual")
    paper = conn.execute("SELECT * FROM trade_journal").fetchone()
    conn.close()

    for field in ("pair", "entry_price", "exit_price", "position_size", "pnl_absolute",
                  "pnl_pct"):
        assert paper[field] == replay[field], field
    assert json.loads(paper["costs_json"]) == replay["costs"]
    assert trader._account()["capital"] == pytest.approx(engine.capital, abs=1e-6)
    assert replay["pnl_pct"] < exit_price / 100 - 1  # something was charged


# ── Recording ───────────────────────────────────────────────────────────

def test_backtest_trades_store_their_costs(db):
    applied = costs_for_pair(trading_costs({}), "BTC/IDR")
    base = {"run_id": "r", "strategy": "cvd", "pair": "BTC/IDR", "timeframe": "1h",
            "entry_time": "2026-01-01", "entry_price": 100.0}
    conn = get_connection(db)
    save_backtest_trades(conn, [dict(base, costs=applied), base])
    assert "costs_json" in load_backtest_trades(conn, run_id="r")
    stored = [r[0] for r in conn.execute("SELECT costs_json FROM backtest_trades ORDER BY id")]
    conn.close()
    assert json.loads(stored[0]) == applied and stored[1] is None


def test_open_trade_keeps_its_costs_across_a_restart_with_new_settings(db, monkeypatch):
    trader = _trader(monkeypatch, _config(sell_fee_pct=0.004))
    conn = get_connection(db)
    levels = {"entry": 100.0, "stop_loss": 80.0, "target": 200.0, "risk": 20.0}
    trader._open_position(conn, "BTC/IDR", levels, {})
    opened = json.loads(conn.execute("SELECT costs_json FROM trade_journal").fetchone()[0])
    assert opened["sell_fee_pct"] == 0.004

    restarted = _trader(monkeypatch, _config(sell_fee_pct=0.009))
    restarted._close_position(conn, "BTC/IDR", 110.0, "target")
    row = conn.execute("SELECT * FROM trade_journal").fetchone()
    conn.close()
    assert json.loads(row["costs_json"]) == opened
    assert row["pnl_pct"] == net_pnl(100.0, 110.0, row["position_size"], opened)[1]


# ── Upgrading an existing database ──────────────────────────────────────

def test_upgrade_keeps_old_rows_and_closes_open_positions(db, monkeypatch):
    conn = get_connection(db)
    # Back to the old schema.
    for table, column in (("trade_journal", "account"), ("trade_journal", "entry_cost"),
                          ("trade_journal", "highest_high"), ("trade_journal", "costs_json"),
                          ("backtest_trades", "costs_json")):
        conn.execute(f"ALTER TABLE {table} DROP COLUMN {column}")
    insert = ("INSERT INTO trade_journal (mode, pair, strategy, entry_time, entry_price, "
              "exit_time, exit_price, stop_loss, take_profit, position_size, pnl_pct, "
              "pnl_absolute) VALUES ('paper', ?, 'fake', '2026-12-01', 100, ?, ?, 90, 150, "
              "2, ?, ?)")
    conn.execute(insert, ("ETH/IDR", "2026-12-02", 110.0, 0.0969, 19.4))
    conn.execute(insert, ("BTC/IDR", None, None, None, None))
    conn.commit()
    before = [tuple(r) for r in conn.execute("SELECT * FROM trade_journal ORDER BY id")]
    conn.close()

    init_db(db)
    init_db(db)  # and running it again is harmless
    conn = get_connection(db)
    rows = conn.execute("SELECT * FROM trade_journal ORDER BY id").fetchall()
    assert [tuple(r)[:-4] for r in rows] == before
    assert [r["costs_json"] for r in rows] == [None, None]

    # The position opened by the old code is restored and closes at today's costs.
    config = _config(fee_pct=0.001)  # the live config still has the old key
    trader = _trader(monkeypatch, config)
    assert list(trader.positions) == ["BTC/IDR"]
    trader._close_position(conn, "BTC/IDR", 110.0, "target")
    closed_before, closed_now = conn.execute("SELECT * FROM trade_journal ORDER BY id").fetchall()
    conn.close()
    applied = costs_for_pair(trading_costs({}), "BTC/IDR")
    assert json.loads(closed_now["costs_json"]) == applied
    assert closed_now["pnl_pct"] == net_pnl(100.0, 110.0, 2.0, applied)[1]
    assert tuple(closed_before)[:-4] == before[0] and closed_before["costs_json"] is None


def test_old_code_can_still_write_to_the_upgraded_database(db):
    conn = sqlite3.connect(db)
    conn.execute("INSERT INTO trade_journal (mode, pair, strategy, entry_time, entry_price) "
                 "VALUES ('live', 'BTC/IDR', 'darvas', '2026-12-01', 100)")
    assert conn.execute("SELECT costs_json FROM trade_journal").fetchone() == (None,)
    conn.close()
