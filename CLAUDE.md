# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Crypto Auto-Learning Trading System (CTS) — a self-improving crypto trading system targeting Tokocrypto exchange (IDR pairs). It backtests strategies, runs Monte Carlo simulations, then uses Claude API to analyze results and auto-tune strategy parameters.

## Commands

```bash
# Setup
pip install -r requirements.txt
cp config.example.yaml config.yaml
python3 -c "from src.data.database import init_db; init_db()"

# Download data
python3 -m src.data.downloader --pairs BTC/IDR ETH/IDR --timeframe 1h --days 365

# Run backtest
python3 -m src.backtest.runner --strategy darvas --pair BTC/IDR

# Monte Carlo simulation
python3 -m src.simulation.monte_carlo --strategy darvas

# Analyze winner/loser patterns
python3 -m src.learning.analyzer --strategy darvas

# Claude auto-review (dry run shows prompt without API call)
python3 -m src.learning.claude_review --strategy darvas --dry-run

# Full auto-learning cycle
python3 -m src.run_learning_cycle --strategy darvas --dry-run

# Paper trading
python3 -m src.execution.paper_trader --strategy darvas

# Live trading (requires sandbox=false and API keys)
python3 -m src.execution.live_trader --strategy darvas --preflight
python3 -m src.execution.live_trader --strategy darvas

# Query open positions (paper + live)
python3 -m src.execution.positions
python3 -m src.execution.positions --mode paper
python3 -m src.execution.positions --strategy rsi_vwap
python3 -m src.execution.positions --json

# Check live-trading readiness (per strategy: READY / WATCH / BLOCKED / INSUFFICIENT_DATA)
python3 -m src.execution.live_readiness
python3 -m src.execution.live_readiness --strategy dbw
python3 -m src.execution.live_readiness --json

# Research journal: Claude proposals, holdout result, paper result per version
python3 -m src.learning.journal
python3 -m src.learning.journal --strategy cvd
python3 -m src.learning.journal --strategy cvd --json

# Run Claude's train-window backtest tool once on the current version (no API call)
python3 -m src.learning.backtest_tool --strategy cvd

# Regime gate: evidence per strategy (add --apply to store the decisions)
python3 -m src.learning.regime_gate
python3 -m src.learning.regime_gate --strategy candlestick --apply

# Telegram bot (listens for /positions, /equity, /help commands)
python3 -m src.execution.telegram_bot

# Run all strategies in one cycle (with combined Telegram summary)
python3 -m src.run_learning_cycle --all-strategies --dry-run

# Parameter version comparison
python3 -m src.learning.parameter_store --strategy darvas --compare

# Performance trend across versions
python3 -m src.learning.parameter_store --strategy darvas --trend
```

## Architecture

All modules run as `python -m src.<module>` from the project root. Config is loaded from `config.yaml` (falls back to `config.example.yaml`). Secrets can be overridden via env vars: `TOKOCRYPTO_API_KEY`, `TOKOCRYPTO_SECRET`, `CLAUDE_API_KEY`, `TELEGRAM_BOT_TOKEN`.

**Data flow**: CCXT download → SQLite (`data/trading.db`) → backtest engine → Monte Carlo sim → Claude API review → parameter update → repeat.

### Strategy Registry

`src/backtest/engine.py` defines `STRATEGY_REGISTRY` mapping strategy names to `(detect_fn, signal_col, levels_fn)` tuples. Available strategies: `darvas`, `dbw`, `candlestick`, `support_resistance`, `ema_crossover`. Each strategy has a detector in `src/indicators/` that adds signal columns to the DataFrame, and a levels function that returns `entry`, `stop_loss`, `target`, `risk_reward`.

### Parameter Versioning

Strategy parameters are versioned in `strategy_parameters` table. New versions are only saved by promotion (`src/learning/promotion.py`) after a proposal wins on held-out data. `load_latest_parameters()` retrieves the most recent version for a strategy; paper traders reload it automatically when a new version appears. Older versions carry a nested `filters` dict in their parameters that no strategy reads (filters live in `filter_rules`); `promotion.drop_legacy` removes it from Claude's prompt, from bundle comparisons and from newly saved versions.

### Auto-Learning Loop

`src/run_learning_cycle.py` orchestrates the full cycle: download → backtest all pairs on the train window, with the active filters (reports, quality gates, Monte Carlo) and without them (analysis) → analyze the unfiltered winners/losers → Monte Carlo → Claude review (proposal only) → holdout validation and promotion → Telegram notification. The `--dry-run` flag skips the Claude API call and shows the prompt instead; it still evaluates the analyzer's filters on the holdout but never promotes. A dry run still writes the train-window `backtest_trades` and the `simulation_results` row; it saves no parameter version, filter change or `learning_sessions` row.

### Propose → Verify → Promote

The newest `learning.promotion.holdout_days` (90) of data are held out from analysis and Claude. Claude's proposal (params + filter set, capped like live filters) and the current version are both backtested on that holdout after costs; the proposal is promoted only if its expectancy per trade is at least `min_expectancy` (0.10%), it improves on the current version by `min_expectancy_gain`, keeps at least `min_holdout_trades` and `min_trade_ratio` of the current trades, and doesn't worsen max drawdown by more than `max_drawdown_worsening`. If the proposal loses and the strategy has active filters, the current params with **no filters** get the same test, and win if they pass (saved as a `no_filter_fallback` version), so filters that starve a strategy can't block every later proposal. Quality gates and the Monte Carlo verdict are reported but don't block promotion. Each verdict is stored in `learning_sessions.evaluation_json` (and `applied`), and the last 3 are shown to Claude in the next prompt. Design: `docs/superpowers/specs/2026-11-07-walk-forward-promotion-design.md`.

### Filter Rules

`src/learning/filter_rules.py` manages structured trade filters (stored in `filter_rules` table). The analyzer and Claude review both generate filter rules that gate trade entries — trades matching "skip" rules are rejected before opening. Proposed rule sets only become active when promoted (see Propose → Verify → Promote).

Only the strongest `learning.max_filter_rules` (default 3) skip rules are applied, one per feature (`select_filters`).

The analyzer learns from the **unfiltered** train trades, so a filter's blind spots stay visible. `src/learning/rule_search.py` picks its skip rules greedily by what they remove: it tries cutoffs at each feature's deciles, and a rule qualifies only if it removes at least `min_removed` (30) trades, the set keeps at least `min_kept_ratio` (50%) of all trades, kept expectancy after costs rises by at least `min_gain` (0.05%), and the gain holds in both chronological halves of the train window. Day/hour/session rules need `time_evidence_mult` (2×) the evidence. Each pick re-scores the rest on the remaining trades. Settings live under `learning.rule_search` (defaults in code). Claude sees these rules with their removal stats, plus the currently active filters.

### Costs and Paper/Backtest Parity

`src/backtest/costs.py` is the only place that turns prices into net P&L; the engine, the paper trader and every learning tool use it. Fees are separate per side and all-in for IDR market orders: `costs.buy_fee_pct` (0.2222%) and `costs.sell_fee_pct` (0.4322%, includes income tax). On top, each side pays a price cost: the **larger** of the pair's `costs.half_spread_pct` and `costs.slippage_pct`, never the sum (`half_spread_pct.default` covers unlisted pairs). The old single `costs.fee_pct` is ignored with a warning. Each trade stores the rates it was charged in `costs_json` (`trade_journal`, `backtest_trades`): NULL means an older trade, or a live trade, whose P&L is gross. A paper position keeps the rates recorded when it opened. Rates, sources and measured spreads: `docs/trading-costs.md`.

`src/backtest/sizing.py` is the only position-size function for the engine and the paper trader: at most `risk.risk_per_trade_pct` (1%) of capital lost at the stop and `risk.max_position_value_pct` (30%) of capital spent, both including costs, and never more than the cash. Capital is cash plus the entry cost of open positions. The limits come only from the config: `promotion.drop_legacy` removes any stored `risk` copy. `risk.max_position_pct` (the share risked, despite its name) is read only by the live trader.

The paper trader enters only on closed candles (`src/data/candles.py`) and uses the same ATR trailing stop as the engine (`src/backtest/exits.py`), persisting ratcheted stops to `trade_journal`. The live trader still acts on the forming candle and does not trail fixed-target (OCO) positions.

### Backtest Tool

During its review Claude can call `run_backtest` (`src/learning/backtest_tool.py`) up to `learning.backtest_tool.max_calls` (6) times. It backtests a bundle (partial `parameter_changes` merged onto the current version, plus `filter_rules` combined and capped exactly like the final proposal) on the **train window only**: candles at or after the cycle's holdout start are cut before they reach the engine. Each result shows trades, expectancy after costs, win rate, max drawdown, expectancy per chronological half, and the current version's numbers. The calls are stored in `recommendations_json["backtests"]` (token use in `["api_usage"]`), listed by `/journal <strategy>`, and counted in the cycle's Telegram message. The holdout still decides promotion. Design: `docs/superpowers/specs/2026-11-11-run-backtest-tool-design.md`.

### Regime Gate

`src/learning/regime_gate.py` decides per strategy whether new entries are blocked while BTC's daily trend is down (`btc_st_1d_up` = 0, BTC daily Supertrend 10/3 on closed candles; a missing value doesn't block). The decision is made on every learning run after promotion, from backtests of the version that will trade over all stored candles, with and without the gate: **on** when gated expectancy beats ungated by `min_gain` (0.05%) in both chronological halves, is positive, and keeps `min_trades` (30); **off** when gated is worse over the whole window; otherwise unchanged. Claude doesn't decide it. Decisions are stored in the `regime_gates` table (newest row per strategy is current). The gate sits on top of the filter rules (no cap, never replaced by promotion) and applies in the cycle's filtered train backtests, promotion (both versions), the backtest tool and the paper trader (reloaded each loop, changes announced on Telegram); not in the analyzer's unfiltered backtest or the live trader. Settings: `learning.regime_gate` (`enabled`, `min_gain`, `min_trades`). Design: `docs/superpowers/specs/2026-11-27-regime-gate-design.md`.

### Claude Confidence

Claude returns a confidence level (low/medium/high). It does not gate promotion: every usable proposal is tested on the holdout, which decides. Confidence is stored in `learning_sessions` and used by the live-readiness check. Filter rules change only through promotion (or a manual `--reset-filters`).

### Database Schema

Ten tables in SQLite: `ohlcv` (candle data), `backtest_trades`, `strategy_parameters` (versioned), `learning_sessions` (Claude review history), `simulation_results`, `trade_journal` (paper/live trades), `filter_rules` (active trade filters), `regime_gates` (per-strategy regime gate decisions), `paper_accounts` (cash per strategy), `paper_signal_candles` (last used signal candle per pair). Schema is in `src/data/database.py:init_db()` and `src/learning/filter_rules.py:init_filter_rules_table()`.

### Paper & Live Trading

`src/execution/paper_trader.py` connects to Tokocrypto for real-time prices but executes trades in the local database. `src/execution/live_trader.py` places real orders. The paper trader keeps one account per strategy (`src/execution/account.py`, tables `paper_accounts` and `paper_signal_candles`): created once with IDR 10M, it survives restarts, and cash, the trade row and the used candle change in one transaction. `trade_journal.account` is `paper` for its trades and `carried_over` for positions that were open before it existed, which never touch it. Details: `docs/paper-account.md`. Both traders:
- Persist open positions to `trade_journal` (with `exit_time IS NULL` for open trades)
- Restore positions from DB on startup (survives restarts)
- Send Telegram notifications on every buy/sell
- Use learned parameters and filter rules from the auto-learning loop

The learning system only uses `backtest_trades` for analysis, not paper/live trades. Paper/live trading validates the strategy in real-time conditions.

### Exchange-Side Protection (OCO / Stop-Loss-Limit)

`src/execution/protection.py` places real protective sell orders on Tokocrypto
after a buy fill: an **OCO** for fixed-target strategies, a **STOP_LOSS_LIMIT**
for Darvas ATH-breakout positions (which trail). Polling-based exits in
`live_trader._check_exit` are now a fallback path used only when placement
fails (`protection_mode="polling"`) or for legacy positions.

Protection state is observable via the `protection_mode` column on
`trade_journal` (`oco` | `stop_only` | `polling` | `simulated`) and via
`/positions` (CLI) and the Telegram bot.

Master switch: `risk.protection.enabled` in `config.yaml` — set to `false`
to revert to today's polling-only behavior without code changes.

On bot restart, `_restore_positions` reconciles each restored position with
the exchange (still active / closed-while-down / naked) and re-places
protection if it's missing.

### Position Queries

`src/execution/positions.py` provides a CLI to query open positions from `trade_journal`. Open positions are identified by `exit_time IS NULL`.

### Research Journal

`src/learning/journal.py` (read-only) links each Claude review (`learning_sessions`) to its holdout result and, for promoted versions, to the paper trades made under that version. Paper trades carry `trade_journal.param_id` (the `strategy_parameters.id` the paper trader was using); older trades are assigned by time, converting the UTC `created_at` to the trader's local `entry_time` clock. Each version gets a verdict: `NO_PREDICTION` (no holdout metrics), `TOO_FEW` (< 20 closed paper trades), `BEHIND` (paper expectancy + 2 standard errors < holdout expectancy) or `ON_TRACK`. `BEHIND` versions are listed in the weekly Telegram summary; nothing is rolled back automatically. Claude's reply includes a `hypothesis` (`idea`, `expected_expectancy_pct`, `expected_trades`), shown next to the holdout and paper results. Design: `docs/superpowers/specs/2026-11-08-research-journal-design.md`.

### Live-Readiness Check

`src/execution/live_readiness.py` evaluates per-strategy readiness to flip from paper to live trading. Read-only, checks four gates: Monte Carlo verdict/ruin probability, Claude confidence, and current-param paper-trade stats (split around the latest `strategy_parameters.created_at` cutover; trades older than 30 days excluded). Status tiers: `INSUFFICIENT_DATA` (MC sample < 50) → `BLOCKED` → `WATCH` → `READY`. Flipping to live remains manual.

The weekly learning-cycle Telegram summary (`_send_multi_strategy_telegram` in `src/run_learning_cycle.py`) includes a per-strategy status icon and a readiness footer. The Telegram bot's `/readiness` and `/readiness <strategy>` commands expose the same data on demand.

### Telegram Bot

`src/execution/telegram_bot.py` is a long-polling Telegram bot that listens for commands from the configured `chat_id`. Supported commands: `/positions`, `/positions paper`, `/positions live`, `/positions <strategy>`, `/equity`, `/readiness`, `/readiness <strategy>`, `/journal`, `/journal <strategy>`, `/help`. Run as a systemd service on the VPS.

### Feature Extraction

`src/indicators/features.py` extracts 40+ features per trade signal (volume ratios, ATR, RSI, moving averages, etc.) stored as JSON in `backtest_trades.features_json`. These features drive the winner/loser analysis in `src/learning/analyzer.py`.

**Market regime features** (`src/indicators/regime.py`): `st_4h_up`, `st_1d_up` (Supertrend 10/3 direction), `adx_4h` (ADX 14), `btc_st_4h_up`, `btc_st_1d_up` (the regime gate's signal) and `btc_return_24h`. They come from 4h/daily candles built from the 1h data, and a 1h bar only sees higher-timeframe candles that had closed by its own close (no look-ahead). A value is missing (NaN) when its candles are stale or have a gap, and the 4h features are missing on timeframes coarser than 4h. The BTC pair is `trading.regime_pair` (default `BTC/IDR`); the paper trader refreshes it first each cycle, and promotion rejects a `btc_*` rule when its candles are missing. The engine, runner, promotion and paper trader all add them; the live trader does not yet, so a regime filter rule doesn't apply to live trades (`apply_filters` ignores missing features). They are ordinary features: the rule search and Claude can use them, and promotion decides.

## VPS Deployment

The system runs on a VPS with systemd services:

```bash
# Paper traders (one per strategy)
sudo systemctl start cts-paper-trader@darvas
sudo systemctl start cts-paper-trader@rsi_vwap

# Weekly auto-learning cycle
sudo systemctl start cts-learning.timer

# Telegram bot (for /positions, /equity queries)
sudo systemctl start cts-telegram-bot

# Check status
sudo systemctl status cts-paper-trader@rsi_vwap
sudo systemctl status cts-telegram-bot
journalctl -u cts-learning.service --since today --no-pager
```

All services run as the dedicated `cts` user. Run git, pip and python in `/opt/cts` as `cts` too; the deploy workflow does, and it stops before changing anything if `cts` doesn't own the tree. The deploy restarts the running paper traders at the same time, waits for all of them and fails if any isn't active afterwards; it doesn't restart the Telegram bot. Its sudo rules (`deploy/sudoers.d/cts-deploy`) name each unit exactly, so adding or removing a strategy means updating and reinstalling that file. Setup, checks and rollback: `docs/runbooks/service-user.md`.

### Systemd service files

- `/etc/systemd/system/cts-paper-trader@.service` — template for paper traders
- `/etc/systemd/system/cts-learning.service` — auto-learning cycle
- `/etc/systemd/system/cts-learning.timer` — weekly trigger (Sundays at midnight)
- `/etc/systemd/system/cts-telegram-bot.service` — Telegram bot (drop-in with user and hardening: `deploy/systemd/cts-telegram-bot.service.d/service-user.conf`)
