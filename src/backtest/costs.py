"""Trading costs: the one place that decides what a trade costs.

Used by the backtest engine, the paper trader and every learning tool. The live
trader doesn't use it: its journal rows hold the gross price change.

Two kinds of cost, both per side:

* **Fees**, separate for buys and sells, because Indonesian income tax is
  charged on sells only. All-in rates for a Tokocrypto IDR market order (June
  2026, support.tokocrypto.com article 360004044591):

      buy   0.20% trading fee + 0.0222% exchange levy                     = 0.2222%
      sell  0.20% trading fee + 0.0222% exchange levy + 0.21% income tax  = 0.4322%

* **Price cost**, how much worse than the quoted price an order fills. It is the
  LARGER of the pair's half-spread and ``slippage_pct``, never their sum.
  ``slippage_pct`` has always been an allowance for the whole gap between the
  last price and the fill, and crossing half the spread is the first part of
  that gap; adding them would charge the spread twice. So ``slippage_pct`` is
  the minimum, and a pair whose measured half-spread is wider pays that instead.
"""
import sys

DEFAULT_BUY_FEE_PCT = 0.002222
DEFAULT_SELL_FEE_PCT = 0.004322
DEFAULT_SLIPPAGE_PCT = 0.0005

# Median half-spreads measured on Tokocrypto's public order books; see
# docs/trading-costs.md. "default" covers any other pair.
DEFAULT_HALF_SPREAD_PCT = {
    "BTC/IDR": 0.000345,
    "ETH/IDR": 0.000551,
    "SOL/IDR": 0.000468,
    "BNB/IDR": 0.000638,
    "XRP/IDR": 0.000324,
    "DOGE/IDR": 0.000578,
    "default": 0.000638,  # the widest measured
}

# All values are fractions (0.002222 = 0.2222%). Anything above this is almost
# certainly a percentage typed by mistake.
MAX_COST = 0.05

_warned = False


def _rate(name: str, value, default: float) -> float:
    if value is None:
        return default
    try:
        rate = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"costs.{name} must be a number, got {value!r}") from None
    if not 0 <= rate <= MAX_COST:
        raise ValueError(f"costs.{name} = {value} is out of range (0 to {MAX_COST}). "
                         "Costs are fractions: write 0.2222% as 0.002222.")
    return rate


def _warn_legacy_fee(costs: dict, buy: float, sell: float):
    """Say once per process that the old single fee is not used."""
    global _warned
    if _warned:
        return
    _warned = True
    print(f"⚠️ config: costs.fee_pct ({costs['fee_pct']}) is no longer used and was IGNORED. "
          f"Charging {buy:.4%} per buy and {sell:.4%} per sell. Remove fee_pct from "
          "config.yaml and set costs.buy_fee_pct / costs.sell_fee_pct "
          "(see config.example.yaml).", file=sys.stderr, flush=True)


def trading_costs(config: dict = None) -> dict:
    """The effective ``costs`` settings, with defaults for whatever is missing.

    The old single ``costs.fee_pct`` left out the levy and the tax. It is never
    used, not even as a fallback; finding it prints a warning.
    """
    if config is None:
        from src.config import load_config
        config = load_config()
    costs = config.get("costs", {}) or {}
    spreads = costs.get("half_spread_pct")
    if spreads is not None and not isinstance(spreads, dict):
        raise ValueError("costs.half_spread_pct must list pairs, e.g. {BTC/IDR: 0.0003}")
    half_spreads = dict(DEFAULT_HALF_SPREAD_PCT)
    for pair, value in (spreads or {}).items():
        if value is not None:
            half_spreads[pair] = _rate(f"half_spread_pct[{pair}]", value, 0.0)
    result = {
        "buy_fee_pct": _rate("buy_fee_pct", costs.get("buy_fee_pct"), DEFAULT_BUY_FEE_PCT),
        "sell_fee_pct": _rate("sell_fee_pct", costs.get("sell_fee_pct"), DEFAULT_SELL_FEE_PCT),
        "slippage_pct": _rate("slippage_pct", costs.get("slippage_pct"), DEFAULT_SLIPPAGE_PCT),
        "half_spread_pct": half_spreads,
    }
    if costs.get("fee_pct") is not None:
        _warn_legacy_fee(costs, result["buy_fee_pct"], result["sell_fee_pct"])
    return result


def costs_for_pair(costs: dict, pair: str) -> dict:
    """The three rates one trade in ``pair`` pays; stored with the trade.

    ``costs`` is the result of ``trading_costs``. Without ``half_spread_pct``
    only ``slippage_pct`` applies.
    """
    spreads = costs.get("half_spread_pct") or {}
    half_spread = spreads.get(pair, spreads.get("default", 0.0))
    return {
        "buy_fee_pct": costs["buy_fee_pct"],
        "sell_fee_pct": costs["sell_fee_pct"],
        "price_cost_pct": max(half_spread, costs["slippage_pct"]),
    }


def describe_costs(applied: dict) -> str:
    """One readable line for logs."""
    return (f"buy {applied['buy_fee_pct']:.4%} + sell {applied['sell_fee_pct']:.4%} fees, "
            f"{applied['price_cost_pct']:.4%} price cost per side")


def buy_cost(entry_price: float, size: float, applied: dict) -> float:
    """Cash spent to buy ``size`` coins: price, price cost and buy fee."""
    return size * (entry_price * (1 + applied["price_cost_pct"])) * (1 + applied["buy_fee_pct"])


def net_pnl(entry_price: float, exit_price: float, size: float,
            applied: dict) -> tuple[float, float]:
    """Net P&L of a long trade after the ``costs_for_pair`` rates on both sides.

    Returns ``(pnl_absolute, pnl_pct)`` where ``pnl_pct`` is relative to the
    total cash spent on entry (fill price plus buy fee).
    """
    sell_px = exit_price * (1 - applied["price_cost_pct"])
    cost = buy_cost(entry_price, size, applied)
    proceeds = size * sell_px * (1 - applied["sell_fee_pct"])
    pnl_abs = proceeds - cost
    pnl_pct = pnl_abs / cost if cost > 0 else 0.0
    return pnl_abs, pnl_pct
