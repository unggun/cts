"""Paper trading engine — simulate live trading without real money.

Connects to Tokocrypto via CCXT for real-time price data but executes
trades only in the local database. This validates the strategy in
live market conditions before risking real capital.
"""
import json
import time
import signal
import sys
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd

from src.config import load_config
from src.data.downloader import create_exchange
from src.data.database import (
    get_connection, init_db, load_ohlcv, upsert_ohlcv, load_latest_parameter_row,
)
from src.backtest.engine import STRATEGY_REGISTRY
from src.backtest.costs import (
    buy_cost, costs_for_pair, describe_costs, net_pnl, trading_costs,
)
from src.backtest.exits import trail_stop
from src.backtest.sizing import position_size as size_position, sizing_limits
from src.data.candles import last_closed_index
from src.execution import account as acct
from src.indicators.features import extract_features
from src.indicators.regime import add_regime_columns, regime_pair
from src.learning.filter_rules import load_active_filters, apply_filters
from src.learning.regime_gate import GATE_REASON, gate_blocks, gate_enabled


class PaperTrader:
    """Live paper trading engine."""

    running = True  # cleared by SIGTERM/SIGINT, even before start()

    def __init__(self, strategy: str = "darvas", config: dict = None):
        self.config = config or load_config()
        self.strategy = strategy
        self.exchange = create_exchange(self.config)

        # Load strategy parameters (prefer learned, fallback to config) and
        # the active filter rules
        init_db()
        row, self.filters = self._read_learned_state()
        self._apply_params(row)
        if self.filters:
            print(f"  Loaded {len(self.filters)} active filter rules")
        self.gate = self._read_gate()
        if self.gate:
            print(f"  🛡 Regime gate on: no new buys while BTC's daily trend is down")

        # State
        self.positions = {}  # pair -> position dict
        self._last_signal_bar = {}  # pair -> closed candle already dealt with
        self.costs = trading_costs(self.config)
        self.limits = sizing_limits(self.config.get("risk"))
        self._open_account()

        # Restore persisted positions from DB
        self._restore_positions()

        # Graceful shutdown
        signal.signal(signal.SIGINT, self._shutdown)
        signal.signal(signal.SIGTERM, self._shutdown)

    def _shutdown(self, signum, frame):
        # Only set the flag: anything more could interrupt a trade halfway.
        self.running = False

    def _pause(self, seconds: float) -> bool:
        """Sleep in short steps so a stop request ends it. True if still running."""
        end = time.monotonic() + seconds
        while self.running and (left := end - time.monotonic()) > 0:
            time.sleep(min(left, 0.5))
        return self.running

    def start(self):
        """Start the paper trading loop."""
        pairs = self.config["trading"]["pairs"]
        timeframe = self.config["trading"]["timeframes"][0]  # Primary timeframe

        print("=" * 60)
        print(f"PAPER TRADER STARTED")
        print(f"Strategy: {self.strategy}")
        print(f"Pairs: {', '.join(pairs)}")
        print(f"Timeframe: {timeframe}")
        account = self._account()
        print(f"Account: {account['capital']:,.0f} IDR capital, {account['cash']:,.0f} cash "
              f"(started with {account['initial_capital']:,.0f})")
        print(f"Sizing: {self.limits['risk_per_trade_pct']:.2%} risk per trade, at most "
              f"{self.limits['max_position_value_pct']:.0%} of capital per position")
        for pair in pairs:
            print(f"Costs {pair}: {describe_costs(costs_for_pair(self.costs, pair))}")
        print(f"Parameters: {json.dumps(self.params, indent=2, default=str)}")
        print("=" * 60)
        print("Press Ctrl+C to stop.\n")

        while self.running:
            try:
                self._refresh_learned_state()
                self._run_cycle(pairs, timeframe)
                if not self.running:
                    break

                # Status update
                total_equity = self._calculate_equity()
                initial = self._account()["initial_capital"]
                pnl = (total_equity - initial) / initial
                positions_str = ", ".join(
                    f"{p}: {pos['entry_price']:,.0f}"
                    for p, pos in self.positions.items()
                ) or "none"
                print(f"[{datetime.now().strftime('%H:%M:%S')}] "
                      f"Equity: {total_equity:,.0f} IDR ({pnl:+.2%}) | "
                      f"Positions: {positions_str}")

                # Sleep until next candle (simplified — sleep for a portion of timeframe)
                sleep_seconds = self._get_sleep_seconds(timeframe)
                self._pause(sleep_seconds)

            except Exception as e:
                print(f"Error in trading loop: {e}")
                self._pause(30)

        account = self._account()  # local database only: shutdown must not wait on the network
        print(f"\nPaper trader stopped. Capital: {account['capital']:,.0f} IDR | "
              f"Cash: {account['cash']:,.0f} IDR | Open positions: {len(self.positions)}")

    def _open_account(self):
        """Load the strategy's stored account; the very first start creates it."""
        initial = self.config.get("simulation", {}).get("initial_capital", 10_000_000)
        conn = get_connection()
        try:
            with acct.transaction(conn):
                carried_over = acct.open_account(conn, self.strategy, initial)
                account = acct.load_account(conn, self.strategy)
                self._last_signal_bar = acct.load_used_candles(conn, self.strategy)
        finally:
            conn.close()
        print(f"  Account: {account['capital']:,.0f} IDR capital, {account['cash']:,.0f} cash")
        if carried_over:
            print(f"  {carried_over} open position(s) from before this account: they run to "
                  "their exit but don't touch its cash")
        gap = acct.discrepancy(account)
        if abs(gap) >= 1:
            print(f"  ⚠️ {self.strategy}: cash and trade records disagree by {gap:+,.0f} IDR",
                  file=sys.stderr, flush=True)

    def _account(self) -> dict:
        conn = get_connection()
        try:
            return acct.load_account(conn, self.strategy)
        finally:
            conn.close()

    def _run_cycle(self, pairs: list, timeframe: str):
        """Process every pair once, the regime pair (BTC) first: every pair's
        btc_* features then see its candles from this cycle, not the last."""
        btc_pair = regime_pair(self.config)
        if btc_pair not in pairs:
            self._refresh_candles(btc_pair, timeframe)
        for pair in sorted(pairs, key=lambda p: p != btc_pair):
            if not self.running:
                return
            self._process_pair(pair, timeframe)

    def _refresh_candles(self, pair: str, timeframe: str):
        """Fetch and store the latest candles of a pair that isn't traded."""
        conn = get_connection()
        try:
            candles = self._fetch_candles(pair, timeframe)
            if candles:
                upsert_ohlcv(conn, pair, timeframe, candles)
        finally:
            conn.close()

    def _fetch_candles(self, pair: str, timeframe: str):
        """Latest candles from the exchange (3 tries), or None."""
        for attempt in range(3):
            try:
                return self.exchange.fetch_ohlcv(pair, timeframe, limit=200)
            except Exception as e:
                if attempt < 2:
                    wait = (attempt + 1) * 5
                    print(f"  Retry {attempt+1}/3 fetching {pair} in {wait}s: {e}")
                    if not self._pause(wait):
                        return None
                else:
                    print(f"  Failed fetching {pair} after 3 attempts: {e}")
        return None

    def _process_pair(self, pair: str, timeframe: str):
        """Process a single pair — check exits and entries."""
        conn = get_connection()

        candles = self._fetch_candles(pair, timeframe)
        if candles is None:
            conn.close()
            return

        if candles:
            upsert_ohlcv(conn, pair, timeframe, candles)

        # Load data from DB for analysis
        df = load_ohlcv(conn, pair, timeframe)
        if len(df) < 60:
            conn.close()
            return

        # Apply pattern detection using registry
        if self.strategy not in STRATEGY_REGISTRY:
            conn.close()
            return

        detect_fn, signal_col, levels_fn = STRATEGY_REGISTRY[self.strategy]
        df = detect_fn(df, self.params)
        # Same higher-timeframe/BTC context as the backtest (regime features).
        btc_pair = regime_pair(self.config)
        btc_df = df if pair == btc_pair else load_ohlcv(conn, btc_pair, timeframe)
        df = add_regime_columns(df, btc_df, timeframe)

        last_idx = len(df) - 1
        current_price = df.iloc[last_idx]["close"]
        strategy_params = self.params.get(self.strategy, self.params)

        # ── Check exit for open position ──
        # Exits use the live (possibly still-forming) candle's high/low,
        # like a resting stop/target order would.
        if pair in self.positions:
            pos = self.positions[pair]
            low = df.iloc[last_idx]["low"]
            high = df.iloc[last_idx]["high"]

            exit_price = None
            exit_reason = None

            if low <= pos["stop_loss"]:
                exit_price = pos["stop_loss"]
                exit_reason = "stop_loss"
            elif pos.get("target") and high >= pos["target"]:
                exit_price = pos["target"]
                exit_reason = "target"

            if exit_price:
                self._close_position(conn, pair, exit_price, exit_reason)
            else:
                # Same ATR trailing stop as the backtest engine, for all positions.
                from src.indicators.features import _atr
                highest = max(pos["highest_high"], high)
                atr = _atr(df["high"].values, df["low"].values, df["close"].values, 14)
                trail_mult = strategy_params.get("trailing_atr_multiplier", 3.0)
                new_stop = trail_stop(pos["entry_price"], pos["stop_loss"],
                                      highest, atr, trail_mult)
                raised = new_stop > pos["stop_loss"]
                if raised or highest > pos["highest_high"]:
                    self._update_stop(conn, pos, new_stop, highest)
                if raised:
                    print(f"  ↗ {pair} trailing stop raised to {new_stop:,.0f}")

        # ── Check entry ──
        # Signals are only acted on once their candle has closed, matching the
        # backtest; acting on the forming candle lets signals repaint.
        signal_idx = last_closed_index(df, timeframe)
        if signal_idx is None:
            conn.close()
            return
        signal_bar = df.index[signal_idx]

        # A buy signal is dealt with once, the first time its closed candle is seen.
        # Whatever comes of it (a trade, or none because of a filter, the gate, an open
        # position, the position limit or cash), that candle is used up, also after a
        # restart: a signal turned down once is not bought later at another price.
        # After a stop request nothing is decided: the candle stays unused, as for the
        # pairs the stop skipped, and the next start deals with it.
        if (self.running and df.iloc[signal_idx].get(signal_col) == "buy"
                and self._last_signal_bar.get(pair) != signal_bar):
            levels = dict(levels_fn(df, signal_idx, strategy_params))
            # Fill at the current price, keeping the signal's stop/target.
            levels["entry"] = current_price
            levels["risk"] = current_price - levels["stop_loss"]
            if levels.get("target") is not None and levels["risk"] > 0:
                levels["risk_reward"] = (levels["target"] - current_price) / levels["risk"]

            features, no_trade = self._check_entry(df, signal_idx, pair, levels,
                                                   strategy_params)
            if no_trade is None:
                no_trade = self._open_position(conn, pair, levels, features, signal_bar)
            else:
                self._use_candle(conn, pair, signal_bar)
            if no_trade:
                print(f"  ⏭️ SKIPPED {pair}: {no_trade}")

        conn.close()

    def _check_entry(self, df, idx: int, pair: str, levels: dict, strategy_params: dict):
        """Every entry rule except size. Returns ``(features, None)`` or ``(None, reason)``."""
        if pair in self.positions:
            return None, "already holding this pair"
        if levels["risk"] <= 0:
            return None, "price already below signal stop"
        min_rr = strategy_params.get("min_risk_reward", 2.0)
        if levels.get("target") is not None and levels["risk_reward"] < min_rr:
            return None, f"risk/reward {levels['risk_reward']:.2f} below {min_rr}"
        max_pos = self.params.get("risk", {}).get("max_positions", 3)
        if len(self.positions) >= max_pos:
            return None, f"{len(self.positions)} positions already open (limit {max_pos})"
        features = extract_features(df, idx)
        if getattr(self, "gate", False) and gate_blocks(features):
            return None, f"GATED, {GATE_REASON}"
        if self.filters:
            should_skip, skip_reason = apply_filters(features, self.filters)
            if should_skip:
                return None, f"FILTERED, {skip_reason}"
        return features, None

    def _use_candle(self, conn, pair: str, signal_bar):
        """Record that this candle's signal was dealt with, without a trade."""
        with acct.transaction(conn):
            acct.mark_candle_used(conn, self.strategy, pair, signal_bar)
        self._last_signal_bar[pair] = signal_bar

    def _read_learned_state(self):
        """Newest parameter row and active filters, read from one DB snapshot.

        A promotion writes both in one transaction; reading them together
        means the trader never mixes new params with old filters.
        """
        conn = get_connection()
        try:
            conn.execute("BEGIN")
            row = load_latest_parameter_row(conn, self.strategy)
            filters = load_active_filters(self.strategy, conn=conn)
            conn.commit()
        finally:
            conn.close()
        return row, filters

    def _apply_params(self, row):
        """Use a saved parameter row, or the config params when none is saved."""
        if row is None:
            params = dict(self.config.get("strategy", {}).get(self.strategy, {}))
        else:
            params = row["parameters"]
        params["risk"] = self.config.get("risk", {})
        self.params = params
        self.param_row_id = row["id"] if row else None
        self.param_version = row["version"] if row else 0

    def _refresh_learned_state(self):
        """Pick up promoted parameter versions and filter changes without a restart."""
        row, filters = self._read_learned_state()
        # Compare row ids, not versions: a reset can make a new row reuse a version.
        if (row["id"] if row else None) != self.param_row_id:
            self._apply_params(row)
            label = (f"parameter version {self.param_version}" if row
                     else "config parameters (no saved version)")
            print(f"  🔄 Loaded {label} for {self.strategy}")
            self._notify(f"🔄 *PAPER {self.strategy}*: now trading {label}")

        key = lambda fs: [(f["feature"], f["operator"], str(f["threshold"])) for f in fs]
        if key(filters) != key(self.filters):
            self.filters = filters
            print(f"  🔄 Filter rules updated ({len(filters)} active)")

        gate = self._read_gate()
        changed = gate != getattr(self, "gate", False)
        self.gate = gate
        if changed:
            text = ("regime gate ON: no new buys while BTC's daily trend is down" if gate
                    else "regime gate OFF: buying in any BTC trend again")
            print(f"  🛡 {text}")
            self._notify(f"🛡 *PAPER {self.strategy}*: {text}")

    def _read_gate(self) -> bool:
        """The stored regime-gate decision; keeps the current state if it can't be read."""
        try:
            return gate_enabled(self.strategy, self.config)
        except Exception as e:
            print(f"  ⚠️ Could not read the regime gate: {e}")
            return getattr(self, "gate", False)

    def _open_position(self, conn, pair: str, levels: dict, features: dict,
                       signal_bar=None) -> str | None:
        """Buy ``pair``. Returns None, or why the account can't.

        The trade, the cash it spends and the used candle are stored in one
        transaction; memory changes only after it is committed.
        """
        applied = costs_for_pair(self.costs, pair)
        pos = None
        with acct.transaction(conn):
            account = acct.load_account(conn, self.strategy)
            size, no_trade = size_position(account["capital"], account["cash"],
                                           levels["entry"], levels["stop_loss"],
                                           applied, self.limits)
            if signal_bar is not None:
                if acct.load_used_candles(conn, self.strategy).get(pair) == signal_bar:
                    no_trade = "another running trader already dealt with this signal"
                acct.mark_candle_used(conn, self.strategy, pair, signal_bar)
            if not no_trade:
                pos = {
                    "entry_time": datetime.now().isoformat(),
                    "entry_price": levels["entry"],
                    "stop_loss": levels["stop_loss"],
                    "target": levels.get("target"),
                    "position_size": size,
                    "is_ath": levels.get("is_ath", False),
                    "highest_high": levels["entry"],
                    "features": features,
                    "costs": applied,
                    "account": acct.ACCOUNT,
                    "entry_cost": buy_cost(levels["entry"], size, applied),
                }
                cur = conn.execute("""
                    INSERT INTO trade_journal
                    (mode, pair, strategy, direction, entry_time, entry_price,
                     stop_loss, take_profit, position_size, features_json,
                     protection_mode, param_id, costs_json, account, entry_cost, highest_high)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    "paper", pair, self.strategy, "long", pos["entry_time"], pos["entry_price"],
                    pos["stop_loss"], pos["target"], size, json.dumps(features), "simulated",
                    self.param_row_id, json.dumps(applied), pos["account"], pos["entry_cost"],
                    pos["highest_high"],
                ))
                pos["id"] = cur.lastrowid
                acct.add_cash(conn, self.strategy, -pos["entry_cost"])
        if signal_bar is not None:
            self._last_signal_bar[pair] = signal_bar
        if no_trade:
            return no_trade
        self.positions[pair] = pos

        target_str = f"{levels['target']:,.0f}" if levels.get("target") else "ATH trail"
        print(f"  📈 OPENED {pair} @ {levels['entry']:,.0f} | "
              f"SL: {levels['stop_loss']:,.0f} | Target: {target_str} | "
              f"Size: {size:.6f} ({pos['entry_cost']:,.0f} IDR)")

        self._notify(
            f"📈 *PAPER BUY {pair}*\n"
            f"Strategy: {self.strategy}\n"
            f"Entry: {levels['entry']:,.0f}\n"
            f"Stop loss: {levels['stop_loss']:,.0f}\n"
            f"Target: {target_str}\n"
            f"Size: {size:.6f} ({pos['entry_cost']:,.0f} IDR)"
        )

    def _close_position(self, conn, pair: str, exit_price: float, reason: str):
        """Close a paper trading position and journal it.

        The exit and the cash it returns are stored in one transaction. A position
        carried over from before the account changes only its own journal row.
        """
        pos = self.positions[pair]

        # A trade keeps the costs recorded when it opened. Positions opened
        # before costs were recorded have none and pay the current ones.
        applied = pos.get("costs") or costs_for_pair(self.costs, pair)
        pnl_absolute, pnl_pct = net_pnl(
            pos["entry_price"], exit_price, pos["position_size"], applied)
        with acct.transaction(conn):
            closed = conn.execute("""
                UPDATE trade_journal SET
                    exit_time=?, exit_price=?, exit_reason=?,
                    pnl_pct=?, pnl_absolute=?, costs_json=?
                WHERE id=? AND exit_time IS NULL
            """, (
                datetime.now().isoformat(), exit_price, reason,
                pnl_pct, pnl_absolute, json.dumps(applied), pos["id"],
            )).rowcount == 1
            if closed and pos["account"] == acct.ACCOUNT:
                acct.add_cash(conn, self.strategy, pos["entry_cost"] + pnl_absolute)
        del self.positions[pair]
        if not closed:
            print(f"  ⚠️ {pair} was already closed by another running trader; nothing changed")
            return

        emoji = "✅" if pnl_pct > 0 else "❌"
        old = "" if pos["account"] == acct.ACCOUNT else " | from before this account"
        print(f"  {emoji} CLOSED {pair} @ {exit_price:,.0f} | "
              f"PnL: {pnl_pct:+.2%} ({pnl_absolute:+,.0f} IDR) | "
              f"Reason: {reason}{old}")

        self._notify(
            f"{emoji} *PAPER SELL {pair}* ({reason})\n"
            f"Strategy: {self.strategy}\n"
            f"Exit: {exit_price:,.0f}\n"
            f"PnL: {pnl_pct:+.2%} ({pnl_absolute:+,.0f} IDR)"
            + ("\nOpened before the current account; not part of its results" if old else "")
        )

    def _update_stop(self, conn, pos: dict, stop_loss: float, highest_high: float):
        """Store the trailing stop and its high-water mark, then use them. In that order:
        if the write fails, the next check sees the same change and tries again."""
        conn.execute("UPDATE trade_journal SET stop_loss=?, highest_high=? WHERE id=?",
                     (stop_loss, highest_high, pos["id"]))
        conn.commit()
        pos["stop_loss"], pos["highest_high"] = stop_loss, highest_high

    def _restore_positions(self):
        """Restore open positions from DB on startup."""
        conn = get_connection()
        cur = conn.cursor()
        cur.execute("""
            SELECT id, pair, entry_time, entry_price, stop_loss, take_profit,
                   position_size, features_json, costs_json,
                   account, entry_cost, highest_high
            FROM trade_journal
            WHERE mode='paper' AND strategy=? AND exit_time IS NULL
        """, (self.strategy,))
        rows = cur.fetchall()
        for row in rows:
            self.positions[row["pair"]] = {
                "id": row["id"],
                # Missing on positions from before it was stored. Their stop already
                # holds any trailing ratchet, so starting again at entry is safe.
                "highest_high": row["highest_high"] or row["entry_price"],
                "account": row["account"],
                "entry_cost": row["entry_cost"],
                "entry_time": row["entry_time"],
                "entry_price": row["entry_price"],
                "stop_loss": row["stop_loss"],
                "target": row["take_profit"],
                "position_size": row["position_size"],
                "is_ath": False,
                "features": json.loads(row["features_json"] or "{}"),
                "costs": json.loads(row["costs_json"] or "null"),
            }
        conn.close()
        if self.positions:
            print(f"  Restored {len(self.positions)} open positions: "
                  f"{', '.join(self.positions.keys())}")

    def _notify(self, message: str):
        """Send Telegram notification."""
        tg = self.config.get("notifications", {}).get("telegram", {})
        if not tg.get("enabled"):
            return
        token = tg.get("bot_token", "")
        chat_id = tg.get("chat_id", "")
        if not token or not chat_id or "YOUR" in token:
            return
        try:
            import requests
            requests.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                json={"chat_id": chat_id, "text": message, "parse_mode": "Markdown"},
                timeout=10,
            )
        except Exception:
            pass

    def _calculate_equity(self) -> float:
        """What the account would hold if it sold everything now, after costs.
        Positions carried over from before the account are not in it."""
        account = self._account()
        equity = account["capital"]
        for pair, pos in self.positions.items():
            if pos["account"] != acct.ACCOUNT:
                continue
            try:
                price = self.exchange.fetch_ticker(pair)["last"]
                equity += net_pnl(pos["entry_price"], price, pos["position_size"],
                                  pos["costs"])[0]
            except Exception:
                pass
        return equity

    def _get_sleep_seconds(self, timeframe: str) -> int:
        """Get sleep duration based on timeframe."""
        tf_seconds = {
            "1m": 60, "5m": 300, "15m": 900, "30m": 1800,
            "1h": 600,   # Check every 10 min for 1h candles
            "4h": 1800,  # Check every 30 min for 4h candles
            "1d": 3600,  # Check every hour for daily
        }
        return tf_seconds.get(timeframe, 600)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Paper trading")
    parser.add_argument("--strategy", default="darvas",
                        choices=["darvas", "dbw", "candlestick", "sr_breakout", "ma_crossover",
                                 "rsi_vwap", "cvd", "macd", "mean_reversion", "bb_squeeze"])
    args = parser.parse_args()

    trader = PaperTrader(strategy=args.strategy)
    trader.start()
