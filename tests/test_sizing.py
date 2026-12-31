"""Position sizes: 1% at risk, 30% of capital at most, never more than the cash."""
import random

import pytest

import src.backtest.sizing as sizing
from src.backtest.costs import buy_cost, costs_for_pair, net_pnl, trading_costs
from src.backtest.engine import BacktestEngine
from src.backtest.sizing import MIN_ORDER_IDR, position_size, sizing_limits

COSTS = costs_for_pair(trading_costs({}), "BTC/IDR")
LIMITS = sizing_limits({})


@pytest.fixture(autouse=True)
def _reset_warning(monkeypatch):
    monkeypatch.setattr(sizing, "_warned", False)


def test_wide_stop_risks_one_percent_after_costs():
    size, why = position_size(10e6, 10e6, 100.0, 90.0, COSTS, LIMITS)
    assert why is None
    assert net_pnl(100.0, 90.0, size, COSTS)[0] == pytest.approx(-100_000)
    assert buy_cost(100.0, size, COSTS) < 0.30 * 10e6


def test_tight_stop_is_capped_at_thirty_percent_after_costs():
    size, _ = position_size(10e6, 10e6, 100.0, 99.0, COSTS, LIMITS)
    assert buy_cost(100.0, size, COSTS) == pytest.approx(3e6)
    assert net_pnl(100.0, 99.0, size, COSTS)[0] > -100_000


def test_never_spends_more_than_the_cash():
    size, _ = position_size(10e6, 1e6, 100.0, 99.0, COSTS, LIMITS)
    assert 0.999e6 < buy_cost(100.0, size, COSTS) <= 1e6


@pytest.mark.parametrize("cash,stop", [(MIN_ORDER_IDR - 1, 90.0), (0.0, 90.0), (-5.0, 90.0),
                                       (10e6, 100.0), (10e6, 101.0)])
def test_no_trade_without_cash_or_a_stop_below_entry(cash, stop):
    size, why = position_size(10e6, cash, 100.0, stop, COSTS, LIMITS)
    assert size == 0.0 and why


def test_limits_hold_for_random_inputs():
    rng = random.Random(7)
    for _ in range(20_000):
        capital = 10 ** rng.uniform(4, 10)
        cash = capital * rng.random()
        entry = 10 ** rng.uniform(0, 9.5)
        stop = entry * (1 - rng.random() ** 3)
        size, why = position_size(capital, cash, entry, stop, COSTS, LIMITS)
        cost = buy_cost(entry, size, COSTS)
        assert cost <= cash and cost <= 0.30 * capital
        assert -net_pnl(entry, stop, size, COSTS)[0] <= 0.01 * capital * (1 + 1e-9)
        assert (size > 0) == (why is None)


# ── The old setting ─────────────────────────────────────────────────────

def test_old_max_position_pct_is_neither_the_cap_nor_the_risk(capsys):
    assert sizing_limits({"max_position_pct": 0.05}) == LIMITS == {
        "risk_per_trade_pct": 0.01, "max_position_value_pct": 0.30}
    sizing_limits({"max_position_pct": 0.05})
    err = capsys.readouterr().err
    assert err.count("max_position_pct (0.05) is IGNORED") == 1
    assert "1.00%" in err and "30%" in err


def test_no_warning_once_the_new_settings_are_there(capsys):
    sizing_limits({"max_position_pct": 0.05, "risk_per_trade_pct": 0.01})
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("bad", [{"risk_per_trade_pct": 1}, {"risk_per_trade_pct": 0},
                                 {"max_position_value_pct": 30}, {"risk_per_trade_pct": "x"}])
def test_implausible_limits_are_refused(bad):
    with pytest.raises(ValueError, match="risk."):
        sizing_limits(bad)


def test_engine_given_old_stored_risk_uses_the_new_limits():
    """A stored version carries a copy of the old risk section."""
    eng = BacktestEngine("darvas", {"risk": {"max_position_pct": 0.06, "max_positions": 3}},
                         costs=trading_costs({}), filters=[])
    assert sizing_limits(eng.params["risk"]) == LIMITS


# ── Learning can't raise the limits ─────────────────────────────────────

GREEDY = {"min_risk_reward": 1.0, "risk": {"risk_per_trade_pct": 0.09, "max_positions": 9,
                                           "max_position_value_pct": 1.0,
                                           "max_position_pct": 0.5}}


def test_risk_never_reaches_a_saved_version_or_the_prompt():
    from src.learning.claude_review import build_analysis_prompt
    from src.learning.promotion import bundle_changed, drop_legacy
    assert drop_legacy(GREEDY) == {"min_risk_reward": 1.0}
    assert not bundle_changed({"min_risk_reward": 1.0}, [], GREEDY, [])  # not a change at all
    prompt = build_analysis_prompt({}, {}, GREEDY, "cvd")
    assert "risk_per_trade_pct" not in prompt and "max_position" not in prompt


def test_paper_trader_takes_risk_from_the_config_only():
    from src.execution.paper_trader import PaperTrader
    t = object.__new__(PaperTrader)
    t.config, t.strategy = {"risk": {"max_positions": 3}}, "cvd"
    t._apply_params({"id": 1, "version": 1, "parameters": dict(GREEDY)})
    assert t.params["risk"] == {"max_positions": 3}


def test_drawdown_counts_a_last_bar_loss_followed_by_a_rejected_buy(monkeypatch):
    """Stopped out on the last bar, which also has a buy signal too small to place."""
    import pandas as pd
    import src.backtest.engine as eng
    df = pd.DataFrame({"open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0, "volume": 1.0},
                      index=pd.date_range("2026-01-01", periods=60, freq="1h"))
    df.iloc[-1, df.columns.get_loc("low")] = 80.0

    def detect(frame, params):
        frame = frame.copy()
        frame["sig"] = None
        frame.iloc[[-5, -1], frame.columns.get_loc("sig")] = "buy"
        return frame
    monkeypatch.setitem(eng.STRATEGY_REGISTRY, "last", (detect, "sig", lambda *a: {
        "entry": 100.0, "stop_loss": 90.0, "target": 150.0, "risk": 10.0, "risk_reward": 5.0}))
    monkeypatch.setattr(eng, "extract_features", lambda *a: {})
    monkeypatch.setattr(sizing, "MIN_ORDER_IDR", 0.093 * 500_000)  # met by the first buy only
    e = BacktestEngine("last", {}, 500_000, costs=trading_costs({}), filters=[])
    result = e.run(df, "BTC/IDR", "1h", btc_df=df)
    assert [t["exit_reason"] for t in e.trades] == ["stop_loss"]
    assert result["max_drawdown"] == pytest.approx(0.01)
