"""Position sizing: the one function that decides how much a trade buys.

Used by the paper trader and the backtest engine. The live trader doesn't use it;
it still sizes from ``risk.max_position_pct``.

Two limits, both a share of the account's capital (cash plus the entry cost of its
open positions):

* ``risk.risk_per_trade_pct`` (1%): the most a trade may lose if it exits at its
  stop, costs included.
* ``risk.max_position_value_pct`` (30%): the most a trade may spend, costs included.

A trade also never spends more than the account's cash.
"""
import math
import sys

from src.backtest.costs import buy_cost, net_pnl

DEFAULT_RISK_PER_TRADE_PCT = 0.01
DEFAULT_MAX_POSITION_VALUE_PCT = 0.30
MAX_RISK_PER_TRADE_PCT = 0.10   # above this it's a typo: 1% is 0.01, not 1
MIN_ORDER_IDR = 10_000          # smaller buys are skipped, as in the live trader

_warned = False


def _share(risk: dict, name: str, default: float, highest: float) -> float:
    value = risk.get(name)
    if value is None:
        return default
    try:
        share = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"risk.{name} must be a number, got {value!r}") from None
    if not 0 < share <= highest:
        raise ValueError(f"risk.{name} = {value} is out of range (above 0, at most {highest}). "
                         "Limits are fractions: write 1% as 0.01.")
    return share


def sizing_limits(risk: dict) -> dict:
    """The two limits from the config's ``risk`` section.

    The old ``max_position_pct`` was the share of capital RISKED, despite its name.
    It is never used here, neither as the risk nor as the position cap.
    """
    global _warned
    risk = risk or {}
    limits = {
        "risk_per_trade_pct": _share(risk, "risk_per_trade_pct", DEFAULT_RISK_PER_TRADE_PCT,
                                     MAX_RISK_PER_TRADE_PCT),
        "max_position_value_pct": _share(risk, "max_position_value_pct",
                                         DEFAULT_MAX_POSITION_VALUE_PCT, 1.0),
    }
    if ("max_position_pct" in risk and "risk_per_trade_pct" not in risk and not _warned):
        _warned = True
        print(f"⚠️ config: risk.max_position_pct ({risk['max_position_pct']}) is IGNORED by paper "
              f"trading and backtests; only the live trader reads it. Using "
              f"{limits['risk_per_trade_pct']:.2%} risk per trade and at most "
              f"{limits['max_position_value_pct']:.0%} of capital per position. Set "
              "risk.risk_per_trade_pct and risk.max_position_value_pct to make this explicit "
              "(see config.example.yaml).", file=sys.stderr, flush=True)
    return limits


def position_size(capital: float, cash: float, entry_price: float, stop_loss: float,
                  applied: dict, limits: dict) -> tuple[float, str | None]:
    """How many coins to buy. Returns ``(size, None)`` or ``(0.0, reason)``.

    ``applied`` is the trade's ``costs_for_pair`` rates, ``limits`` comes from
    ``sizing_limits``.
    """
    if not stop_loss < entry_price:
        return 0.0, "stop is not below the entry price"
    loss_per_coin = -net_pnl(entry_price, stop_loss, 1.0, applied)[0]
    size = capital * limits["risk_per_trade_pct"] / loss_per_coin
    budget = min(capital * limits["max_position_value_pct"], cash)
    if buy_cost(entry_price, size, applied) > budget:
        size = budget / buy_cost(entry_price, 1.0, applied)
        # Rounding must not push the cost a fraction above the budget.
        while size > 0 and buy_cost(entry_price, size, applied) > budget:
            size = math.nextafter(size, 0.0)
    if buy_cost(entry_price, max(size, 0.0), applied) < MIN_ORDER_IDR:
        return 0.0, f"not enough cash ({cash:,.0f} IDR)"
    return size, None
