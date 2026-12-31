# Paper accounts and position sizes

## Position size

`src/backtest/sizing.py` decides every buy in paper trading and in backtests. Two
settings, both a share of the account's **capital**:

| Setting | Default | Meaning |
|---|---|---|
| `risk.risk_per_trade_pct` | 1% | The most a trade may lose if it exits at its stop, costs included |
| `risk.max_position_value_pct` | 30% | The most a trade may spend, costs included |

The smaller result wins, and a trade never spends more than the account's cash. Costs
are the price cost and fees in [trading-costs.md](trading-costs.md). If less than IDR
10,000 could be bought, there is no trade.

**Capital is cash plus the entry cost of the account's open positions.** Price moves
of open positions don't count until they are closed.

Both limits come only from the config. Older parameter versions hold a copy of the risk
settings; it is not used, shown to Claude or saved again, so a learning proposal can't
raise a limit.

`risk.max_position_pct` is an older setting for the share of capital *risked*, despite
its name. Paper trading and backtests ignore it (with a warning while the new settings
are missing). The live trader still sizes from it. `risk.max_positions` is shared by both.

## The account

Each strategy has one account in `paper_accounts`. It is created on the strategy's first
start with `simulation.initial_capital` (IDR 10M) and never again; later changes to that
setting don't affect it. If the row is missing but the strategy has account trades, the
trader refuses to start instead of handing out fresh capital.

At all times: **cash + entry cost of open positions = starting capital + net P&L of closed
trades.** The trader checks this on start and warns if it is off by IDR 1 or more.

A buy stores the trade, the cash spent and the used candle in one database transaction; a
sale stores the exit and the cash returned in one. After a crash either all of it happened
or none of it.

### When a candle is used up

A buy signal is dealt with once, the first time the trader sees its closed candle. The
candle then counts as used whatever the result: a trade, or none because of a filter, the
regime gate, risk/reward, a position already open in that pair, the limit of 3 positions, or
cash. This is stored in `paper_signal_candles`, so it also holds after a restart.

If the trader stops before the decision is stored, or was asked to stop, the candle is not used, and no trade or
cash change exists either. It is looked at again on restart if it is still the newest closed
candle.

## Positions from before the account

Positions already open when an account is created are marked `carried_over` in
`trade_journal.account`. They run to their exit under the same rules and record their own
result, but never touch the account. They still block a second position in the same pair and
count towards the limit of 3. The account's own trades are marked `paper`; older closed
trades, and live trades, have no mark.

`/equity` shows accounts and lists older trades apart. The readiness check counts only the
account's own trades. The research journal still uses all paper trades of a version for the
average return per trade, which doesn't depend on size, but never mixes the two groups in
its drawdown.
