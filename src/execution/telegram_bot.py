"""Telegram bot for querying trading status via chat commands.

Runs as a long-polling bot that listens for commands:
  /positions             — show all open positions
  /positions paper       — paper positions only
  /positions live        — live positions only
  /equity                — show equity summary per strategy
  /readiness             — per-strategy paper→live readiness
  /readiness <strategy>  — full gate detail for one strategy
  /journal               — current version per strategy: holdout vs paper
  /journal <strategy>    — recent Claude proposals and their results
  /help                  — show available commands
"""
import time
import signal
import sys
import json
from datetime import datetime

TELEGRAM_TEXT_LIMIT = 3900  # Telegram caps messages at 4096 characters

import requests as req

from src.config import load_config
from src.data.database import get_connection, init_db
from src.data.downloader import create_exchange
from src.execution.account import CARRIED_OVER, load_account


class TelegramBot:
    """Simple Telegram bot using long polling."""

    def __init__(self, config: dict = None):
        self.config = config or load_config()
        self.running = False

        tg = self.config.get("notifications", {}).get("telegram", {})
        self.bot_token = tg.get("bot_token", "")
        self.chat_id = str(tg.get("chat_id", ""))
        self.api_base = f"https://api.telegram.org/bot{self.bot_token}"

        if not self.bot_token or "YOUR" in self.bot_token:
            print("ERROR: Telegram bot_token not configured in config.yaml")
            sys.exit(1)

        self.offset = 0  # Track last processed update

        signal.signal(signal.SIGINT, self._shutdown)
        signal.signal(signal.SIGTERM, self._shutdown)

    def _shutdown(self, signum, frame):
        print("\nShutting down Telegram bot...")
        self.running = False

    def start(self):
        """Start the bot polling loop."""
        # Verify bot token
        try:
            resp = req.get(f"{self.api_base}/getMe", timeout=10)
            bot_info = resp.json()
            if not bot_info.get("ok"):
                print(f"ERROR: Invalid bot token: {bot_info}")
                sys.exit(1)
            bot_name = bot_info["result"]["username"]
            print(f"Telegram bot @{bot_name} started. Listening for commands...")
        except Exception as e:
            print(f"ERROR: Cannot connect to Telegram API: {e}")
            sys.exit(1)

        self.running = True
        while self.running:
            try:
                self._poll()
            except Exception as e:
                print(f"Polling error: {e}")
                time.sleep(5)

        print("Telegram bot stopped.")

    def _poll(self):
        """Long-poll for new messages."""
        try:
            resp = req.get(
                f"{self.api_base}/getUpdates",
                params={"offset": self.offset, "timeout": 30},
                timeout=35,
            )
            data = resp.json()
        except req.exceptions.Timeout:
            return
        except Exception:
            time.sleep(2)
            return

        if not data.get("ok"):
            return

        for update in data.get("result", []):
            self.offset = update["update_id"] + 1
            msg = update.get("message", {})
            chat_id = str(msg.get("chat", {}).get("id", ""))
            text = msg.get("text", "").strip()

            # Only respond to the configured chat
            if chat_id != self.chat_id:
                continue

            if not text.startswith("/"):
                continue

            self._handle_command(chat_id, text)

    def _handle_command(self, chat_id: str, text: str):
        """Route commands to handlers."""
        parts = text.split()
        command = parts[0].lower().split("@")[0]  # Strip @botname suffix
        args = parts[1:]

        handlers = {
            "/positions": self._cmd_positions,
            "/pos": self._cmd_positions,
            "/equity": self._cmd_equity,
            "/readiness": self._cmd_readiness,
            "/ready": self._cmd_readiness,
            "/journal": self._cmd_journal,
            "/help": self._cmd_help,
            "/start": self._cmd_help,
        }

        handler = handlers.get(command)
        if handler:
            try:
                response = handler(args)
            except Exception as e:
                print(f"Command error ({command}): {e}")
                response = f"Error processing {command}: {e}"
        else:
            response = f"Unknown command: {command}\nType /help for available commands."

        self._send(chat_id, response)

    def _send(self, chat_id: str, text: str):
        """Send a message. Falls back to plain text if Markdown fails."""
        try:
            resp = req.post(
                f"{self.api_base}/sendMessage",
                json={
                    "chat_id": chat_id,
                    "text": text,
                    "parse_mode": "Markdown",
                },
                timeout=10,
            )
            if not resp.json().get("ok"):
                # Retry without Markdown
                req.post(
                    f"{self.api_base}/sendMessage",
                    json={"chat_id": chat_id, "text": text},
                    timeout=10,
                )
        except Exception as e:
            print(f"Send error: {e}")

    def _cmd_help(self, args: list) -> str:
        """Show available commands."""
        return (
            "🤖 *CTS Trading Bot*\n\n"
            "Available commands:\n"
            "`/positions` — all open positions\n"
            "`/positions paper` — paper positions only\n"
            "`/positions live` — live positions only\n"
            "`/positions <strategy>` — filter by strategy\n"
            "`/equity` — equity summary per strategy\n"
            "`/readiness` — per-strategy paper→live readiness\n"
            "`/readiness <strategy>` — full gate detail for one strategy\n"
            "`/journal` — current version per strategy: holdout vs paper\n"
            "`/journal <strategy>` — recent Claude proposals and their results\n"
            "`/help` — this message"
        )

    def _cmd_positions(self, args: list) -> str:
        """Show open positions."""
        init_db()
        conn = get_connection()
        cur = conn.cursor()

        query = "SELECT * FROM trade_journal WHERE exit_time IS NULL"
        params = []

        # Parse filter args
        mode_filter = None
        strategy_filter = None
        for arg in args:
            a = arg.lower()
            if a in ("paper", "live"):
                mode_filter = a
            else:
                strategy_filter = a

        if mode_filter:
            query += " AND mode=?"
            params.append(mode_filter)
        if strategy_filter:
            query += " AND strategy=?"
            params.append(strategy_filter)

        query += " ORDER BY mode, strategy, pair"
        cur.execute(query, params)
        rows = cur.fetchall()
        conn.close()

        if not rows:
            filter_desc = ""
            if mode_filter:
                filter_desc += f" ({mode_filter})"
            if strategy_filter:
                filter_desc += f" [{strategy_filter}]"
            return f"No open positions{filter_desc}."

        lines = []
        current_mode = None
        current_strategy = None

        for row in rows:
            r = dict(row)

            if r["mode"] != current_mode:
                current_mode = r["mode"]
                icon = "🔴" if current_mode == "live" else "📄"
                lines.append(f"\n{icon} *{current_mode.upper()} TRADING*")

            if r["strategy"] != current_strategy:
                current_strategy = r["strategy"]
                lines.append(f"\n📊 _{current_strategy.upper()}_")

            target = f"{r['take_profit']:,.0f}" if r.get("take_profit") else "ATH"
            prot = r.get("protection_mode") or "—"
            old = "\n    _opened before the paper account_" \
                if r.get("account") == CARRIED_OVER else ""
            lines.append(
                f"  *{r['pair']}*\n"
                f"    Entry: {r['entry_price']:,.0f}\n"
                f"    SL: {r['stop_loss']:,.0f} | TP: {target}\n"
                f"    Size: {r['position_size']:.6f} | Prot: `{prot}`{old}"
            )

        lines.append(f"\n_Total: {len(rows)} position(s)_")
        return "\n".join(lines)

    def _cmd_equity(self, args: list) -> str:
        """Paper accounts, then open positions and recent results. Trades from before
        the accounts are listed apart and never added to an account's figures."""
        init_db()
        conn = get_connection()
        cur = conn.cursor()

        strategies = [r["strategy"] for r in conn.execute(
            "SELECT strategy FROM paper_accounts ORDER BY strategy")]
        accounts = [load_account(conn, s) for s in strategies]

        # Get open positions grouped by strategy
        cur.execute("""
            SELECT mode, strategy, COUNT(*) as count,
                   mode = 'paper' AND account IS NOT 'paper' as old,
                   GROUP_CONCAT(pair, ', ') as pairs
            FROM trade_journal
            WHERE exit_time IS NULL
            GROUP BY mode, old, strategy
            ORDER BY mode, old, strategy
        """)
        open_rows = cur.fetchall()

        # Get recent closed trades (last 7 days)
        cur.execute("""
            SELECT mode, strategy, COUNT(*) as count,
                   mode = 'paper' AND account IS NOT 'paper' as old,
                   SUM(CASE WHEN pnl_pct > 0 THEN 1 ELSE 0 END) as wins,
                   SUM(pnl_absolute) as total_pnl
            FROM trade_journal
            WHERE exit_time IS NOT NULL
                AND exit_time >= datetime('now', '-7 days')
            GROUP BY mode, old, strategy
            ORDER BY mode, old, strategy
        """)
        closed_rows = cur.fetchall()
        conn.close()

        lines = ["📊 *Equity Summary*\n"]

        if accounts:
            lines.append("*Paper Accounts* (open positions at cost):")
            for a in accounts:
                change = a["capital"] / a["initial_capital"] - 1
                lines.append(f"  📄 {a['strategy'].upper()}: {a['capital']:,.0f} IDR "
                             f"({change:+.2%}) | cash {a['cash']:,.0f} | {a['open']} open")
            lines.append("")

        if open_rows:
            lines.append("*Open Positions:*")
            for row in open_rows:
                r = dict(row)
                icon = "🔴" if r["mode"] == "live" else "📄"
                lines.append(
                    f"  {icon} {r['strategy'].upper()}: "
                    f"{r['count']} pos ({r['pairs']})"
                    + (" — _before the account_" if r["old"] else "")
                )
        else:
            lines.append("_No open positions_")

        if closed_rows:
            lines.append("\n*Last 7 Days (closed):*")
            for row in closed_rows:
                r = dict(row)
                icon = "🔴" if r["mode"] == "live" else "📄"
                wr = r["wins"] / r["count"] * 100 if r["count"] > 0 else 0
                pnl = r["total_pnl"] or 0
                emoji = "📈" if pnl > 0 else "📉"
                lines.append(
                    f"  {icon} {r['strategy'].upper()}: "
                    f"{r['count']} trades | WR: {wr:.0f}% | "
                    f"{emoji} {pnl:+,.0f} IDR"
                    + (" — _before the account_" if r["old"] else "")
                )
        else:
            lines.append("\n_No closed trades in last 7 days_")

        return "\n".join(lines)

    def _cmd_journal(self, args: list) -> str:
        """Research journal: holdout predictions vs paper results."""
        from src.execution.live_readiness import KNOWN_STRATEGIES
        from src.learning import journal

        init_db()
        if args:
            name = args[0].lower()
            if name not in KNOWN_STRATEGIES:
                return f"Unknown strategy: {name}\nKnown: {', '.join(KNOWN_STRATEGIES)}"
            text = journal.format_strategy(journal.build_journal(name, limit=5))
        else:
            text = journal.format_overview(journal.overview())
        text = text.replace("`", "'")  # a backtick would end the code block
        if len(text) > TELEGRAM_TEXT_LIMIT:
            text = text[:TELEGRAM_TEXT_LIMIT] + "\n…"
        return f"```\n{text}\n```"

    def _cmd_readiness(self, args: list) -> str:
        """Show live-trading readiness per strategy."""
        from src.execution.live_readiness import (
            KNOWN_STRATEGIES, build_report, format_text, short_summary,
        )

        # Single-strategy form
        if args:
            name = args[0].lower()
            if name not in KNOWN_STRATEGIES:
                known = ", ".join(KNOWN_STRATEGIES)
                return f"Unknown strategy: {name}\nKnown: {known}"
            try:
                report = build_report(name)
            except Exception as e:
                return f"Error evaluating {name}: {type(e).__name__}"
            return f"```\n{format_text(report)}\n```"

        # Multi-strategy form
        lines = ["📊 *Live-Readiness*\n"]
        status_counts = {"READY": 0, "WATCH": 0, "BLOCKED": 0, "INSUFFICIENT_DATA": 0}

        for strategy in KNOWN_STRATEGIES:
            try:
                report = build_report(strategy)
            except Exception:
                lines.append(f"*{strategy}*: ⚠️ error")
                continue
            lines.append(f"*{strategy}*: {short_summary(report)}")
            status_counts[report["status"]] += 1

        lines.append(
            f"\n_{status_counts['READY']} READY | "
            f"{status_counts['WATCH']} WATCH | "
            f"{status_counts['BLOCKED']} BLOCKED | "
            f"{status_counts['INSUFFICIENT_DATA']} INSUFFICIENT_DATA_"
        )
        return "\n".join(lines)


if __name__ == "__main__":
    bot = TelegramBot()
    bot.start()
