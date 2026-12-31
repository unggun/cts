# Trading costs

`src/backtest/costs.py` holds the rates and the only net P&L formula. The backtest
engine, the paper trader, promotion, the backtest tool, the regime gate and the
analysis all go through it. Settings are under `costs` in the config.

## Fees

All-in rates for a Tokocrypto IDR market (taker) order, June 2026, from
support.tokocrypto.com article 360004044591:

| | Trading fee | Exchange levy | Income tax | Total |
|---|---|---|---|---|
| Buy (`buy_fee_pct`) | 0.20% | 0.0222% | none | **0.2222%** |
| Sell (`sell_fee_pct`) | 0.20% | 0.0222% | 0.21% | **0.4322%** |

The old single `costs.fee_pct` (0.10%) missed the levy and the tax. It is ignored,
with a warning naming the rates used instead.

## Price cost: half-spread and slippage

Each side also fills a little worse than the quoted price. The rate is the
**larger** of the pair's `half_spread_pct` and `slippage_pct` (0.05%).

They are not added because they overlap. `slippage_pct` was always an allowance for
the whole gap between the last price and the fill, and a market order's first cost in
that gap is half the spread. So `slippage_pct` stays as the minimum, and pairs with a
wider spread pay their spread. Pairs without a setting use `half_spread_pct.default`,
the widest spread measured.

### Measured half-spreads

Tokocrypto's public order-book endpoint, no keys. 21 samples per pair, one every
2 minutes, 31 Dec 2026, 16:19:50 to 16:59:54 CET. All requests succeeded. "Fill at
IDR 7M" is the median distance from the mid price for a market buy / sell of that size.

| Pair | Median half-spread | Middle half of samples | Charged per side | Fill at IDR 7M |
|---|---|---|---|---|
| BTC/IDR | 0.0345% | 0.027-0.045% | 0.0500% | 0.036% / 0.039% |
| ETH/IDR | 0.0551% | 0.042-0.069% | 0.0551% | 0.055% / 0.064% |
| SOL/IDR | 0.0468% | 0.034-0.069% | 0.0500% | 0.047% / 0.047% |
| BNB/IDR | 0.0638% | 0.048-0.079% | 0.0638% | 0.067% / 0.069% |
| XRP/IDR | 0.0324% | 0.018-0.047% | 0.0500% | 0.040% / 0.040% |
| DOGE/IDR | 0.0578% | 0.057-0.114% | 0.0578% | 0.114% / 0.114% |

- CTS reads prices from Binance. For these pairs it is the same order book: in 98 of
  126 paired requests both venues returned the same update number, with the same best
  bid and ask each time; the rest changed between the two requests.
- This is one 40-minute window on a holiday evening. Spreads widen in fast markets,
  which is when stops fill, so treat the values as a floor and re-measure sometimes.
- Order size is not modelled. DOGE at IDR 7M cost about twice its charged rate.

## What is stored

New trades keep their rates in `costs_json` (`trade_journal` and `backtest_trades`):
`buy_fee_pct`, `sell_fee_pct` and `price_cost_pct` (the larger-of-two rate).

- A paper position keeps the rates from when it opened, even if settings change.
- A paper position that was open when this column was added has none; it pays the
  current rates when it closes, and they are stored then.
- `NULL` otherwise means a trade closed before the column existed. Those from before
  7 Nov 2026 were charged nothing; later ones 0.10% fee and 0.05% slippage per side.
- Live trades are also `NULL`: their P&L is the gross price change.
