"""Propose -> verify -> promote.

Claude's proposal (parameters plus a filter set) only replaces the current
version if it beats it on a recent holdout window that neither the analyzer
nor Claude saw, after trading costs. See
docs/superpowers/specs/2026-11-07-walk-forward-promotion-design.md.
"""
import copy
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from src.backtest.engine import BacktestEngine
from src.data.candles import last_closed_index
from src.indicators.regime import DEFAULT_REGIME_PAIR, regime_pair
from src.data.database import get_connection, load_ohlcv, load_latest_parameters, save_parameters
from src.learning.regime_gate import gate_enabled
from src.learning.filter_rules import (
    load_active_filters, parse_analyzer_filters, parse_claude_filter_rules,
    select_filters, init_filter_rules_table,
)

DEFAULTS = {
    "holdout_days": 90,
    "min_holdout_trades": 20,
    "min_trade_ratio": 0.5,
    "min_expectancy_gain": 0.0005,
    "min_expectancy": 0.001,   # a promoted version must earn at least 0.10%/trade after costs
    "max_drawdown_worsening": 0.05,
}


def promotion_config(config: dict) -> dict:
    cfg = dict(DEFAULTS)
    cfg.update((config.get("learning", {}) or {}).get("promotion", {}) or {})
    return cfg


def holdout_start(config: dict, now: datetime = None) -> pd.Timestamp:
    """Start of the holdout window, naive UTC like the OHLCV index."""
    if now is None:
        now = datetime.now(timezone.utc).replace(tzinfo=None)
    return pd.Timestamp(now - timedelta(days=promotion_config(config)["holdout_days"]))


# ── Evaluation ──────────────────────────────────────────────────────────

def evaluate_bundle(strategy: str, params: dict, filters: list, dfs: dict,
                    timeframe: str, trade_start, costs: dict,
                    initial_capital: float, btc_df: pd.DataFrame = None,
                    gate: bool = False) -> dict:
    """Backtest one bundle on the holdout window of every pair.

    Indicators warm up on the full history; entries start at ``trade_start``.
    ``btc_df`` feeds the btc_* regime features (default: ``dfs["BTC/IDR"]``).
    ``gate`` applies the regime gate on top of ``filters``.
    Nothing is written to the database.
    """
    if btc_df is None:
        btc_df = dfs.get(DEFAULT_REGIME_PAIR)
    pnls, drawdowns, per_pair = [], [], {}
    for pair, df in dfs.items():
        engine = BacktestEngine(strategy, copy.deepcopy(params), initial_capital,
                                costs=costs, filters=filters, gate=gate)
        res = engine.run(df.copy(), pair, timeframe, trade_start=trade_start,
                         btc_df=btc_df)
        trades = [t["pnl_pct"] for t in engine.trades]
        pnls.extend(trades)
        per_pair[pair] = len(trades)
        if trades:
            drawdowns.append(float(res.get("max_drawdown", 0.0)))
    return {
        "trades": len(pnls),
        "expectancy": float(np.mean(pnls)) if pnls else 0.0,
        "win_rate": float(np.mean([p > 0 for p in pnls])) if pnls else 0.0,
        "max_drawdown": max(drawdowns) if drawdowns else 0.0,
        "per_pair": per_pair,
    }


def describe_rule(cfg: dict) -> str:
    """The promotion rule in plain words, from the effective config (for Claude's prompt)."""
    return (
        f"They replace it only if they produce at least {cfg['min_holdout_trades']} holdout "
        f"trades and keep at least {cfg['min_trade_ratio']:.0%} of the current version's trades, "
        f"expectancy per trade improves by at least {cfg['min_expectancy_gain']:.2%}, and max "
        f"drawdown is not more than {cfg['max_drawdown_worsening'] * 100:g} points worse. If the "
        f"current version itself has fewer than {cfg['min_holdout_trades']} holdout trades, only "
        f"the trade count and the floor below apply. In every case the proposal's expectancy "
        f"must be at least {cfg['min_expectancy']:+.2%} per trade after costs."
    )


def decide(incumbent: dict, candidate: dict, cfg: dict, changed: bool) -> tuple[bool, str]:
    """Apply the promotion rule. Returns (promote, reason)."""
    if not changed:
        return False, "no change proposed"
    if candidate["trades"] < cfg["min_holdout_trades"]:
        return False, (f"only {candidate['trades']} holdout trades "
                       f"(need {cfg['min_holdout_trades']})")
    if candidate["expectancy"] < cfg["min_expectancy"]:
        weak = " (current version has too few holdout trades)" \
            if incumbent["trades"] < cfg["min_holdout_trades"] else ""
        return False, (f"expectancy {candidate['expectancy']:+.3%} is below the "
                       f"{cfg['min_expectancy']:+.2%} floor{weak}")
    if incumbent["trades"] >= cfg["min_holdout_trades"]:
        if candidate["trades"] < cfg["min_trade_ratio"] * incumbent["trades"]:
            return False, (f"keeps only {candidate['trades'] / incumbent['trades']:.0%} of the "
                           f"current version's trades (need {cfg['min_trade_ratio']:.0%})")
        needed = incumbent["expectancy"] + cfg["min_expectancy_gain"]
        if candidate["expectancy"] < needed:
            return False, (f"expectancy {candidate['expectancy']:+.3%} vs current "
                           f"{incumbent['expectancy']:+.3%} (need ≥ {needed:+.3%})")
        if candidate["max_drawdown"] > incumbent["max_drawdown"] + cfg["max_drawdown_worsening"]:
            return False, (f"max drawdown {candidate['max_drawdown']:.1%} vs current "
                           f"{incumbent['max_drawdown']:.1%}")
        return True, (f"expectancy {candidate['expectancy']:+.3%} vs current "
                      f"{incumbent['expectancy']:+.3%} on {candidate['trades']} holdout trades")
    return True, (f"expectancy {candidate['expectancy']:+.3%} on {candidate['trades']} "
                  f"holdout trades (current version had {incumbent['trades']})")


# ── Candidate construction ──────────────────────────────────────────────

def candidate_filters(review: dict, findings: dict, limit) -> list:
    """Claude's and the analyzer's proposed rules, capped like live filters."""
    rules = []
    for rule in parse_claude_filter_rules(review.get("filter_rules") or []):
        rules.append(dict(rule, rule_type=rule.get("type", "skip"), source="claude_review"))
    for rule in parse_analyzer_filters((findings or {}).get("suggested_filters") or []):
        rules.append(dict(rule, rule_type=rule.get("type", "skip"), source="analyzer"))
    return select_filters(rules, limit)


def _filter_key(rules: list) -> set:
    def thr(v):
        try:
            return round(float(v), 10)
        except (TypeError, ValueError):
            return str(v)
    return {(r["feature"], r["operator"], thr(r["threshold"])) for r in rules}


def invalid_parameters(inc_params: dict, cand_params: dict, path: str = "") -> list:
    """Candidate values that turn a positive incumbent number into something else.

    Periods, multipliers and thresholds in these strategies are positive; a zero,
    negative or non-numeric replacement either crashes the indicator or lets it
    read future bars.
    """
    bad = []
    for key, old in inc_params.items():
        if key == "risk" or key not in cand_params:
            continue
        new, name = cand_params[key], f"{path}{key}"
        if isinstance(old, dict):
            if isinstance(new, dict):
                bad.extend(invalid_parameters(old, new, f"{name}."))
            else:
                bad.append(name)
        elif isinstance(old, (int, float)) and not isinstance(old, bool) and old > 0:
            if isinstance(new, bool) or not isinstance(new, (int, float)) or new <= 0:
                bad.append(name)
            elif isinstance(old, int) and isinstance(new, float) and not new.is_integer():
                bad.append(name)
    return bad


# Old versions carry a nested "filters" dict in their parameters. No strategy reads
# it (filter rules live in the filter_rules table), but Claude kept editing it, so
# it is dropped wherever parameters are shown, compared or saved.
# "risk" goes the same way: old versions hold a copy of the risk settings (some edited
# by Claude), but risk limits come only from the config, so no proposal can raise them.
LEGACY_PARAM_KEYS = ("filters", "risk")


def drop_legacy(params: dict) -> dict:
    """``params`` without the unused legacy keys."""
    return {k: v for k, v in (params or {}).items() if k not in LEGACY_PARAM_KEYS}


def bundle_changed(inc_params: dict, inc_filters: list,
                   cand_params: dict, cand_filters: list) -> bool:
    strip = lambda p: {k: v for k, v in drop_legacy(p).items() if k != "risk"}
    return (json.dumps(strip(inc_params), sort_keys=True, default=str)
            != json.dumps(strip(cand_params), sort_keys=True, default=str)
            or _filter_key(inc_filters) != _filter_key(cand_filters))


# ── Persistence ─────────────────────────────────────────────────────────

def replace_active_filters(strategy: str, rules: list, conn=None, commit: bool = True):
    """Make ``rules`` the strategy's only active filters.

    Pass ``commit=False`` to make it part of a larger transaction.
    """
    own = conn is None
    if own:
        conn = get_connection()
    init_filter_rules_table(conn)
    conn.execute("UPDATE filter_rules SET active = 0 WHERE strategy = ?", (strategy,))
    for r in rules:
        conn.execute("""
            INSERT INTO filter_rules
            (strategy, feature, operator, threshold, rule_type, effect_size, source, rationale)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (strategy, r["feature"], r["operator"], str(r["threshold"]),
              r.get("rule_type", "skip"), r.get("effect_size"),
              r.get("source", "promotion"), r.get("rationale", "")))
    if commit:
        conn.commit()
    if own:
        conn.close()


def record_evaluation(session_id: int, evaluation: dict):
    if session_id is None:
        return
    conn = get_connection()
    conn.execute("UPDATE learning_sessions SET evaluation_json = ?, applied = ? WHERE id = ?",
                 (json.dumps(evaluation, default=str), int(bool(evaluation.get("promoted"))),
                  session_id))
    conn.commit()
    conn.close()


def _as_list(value) -> list:
    return value if isinstance(value, list) else []


def load_recent_evaluations(strategy: str, n: int = 3) -> list:
    """Last ``n`` evaluated proposals, newest first, for Claude's prompt."""
    conn = get_connection()
    # Iterate the cursor (no fetchall): read only as far back as needed to
    # find n usable rows.
    rows = conn.execute("""
        SELECT created_at, recommendations_json, evaluation_json FROM learning_sessions
        WHERE strategy = ? AND evaluation_json IS NOT NULL
        ORDER BY id DESC
    """, (strategy,))
    history = []
    for row in rows:
        if len(history) >= n:
            break
        try:
            rec = json.loads(row["recommendations_json"] or "{}")
            ev = json.loads(row["evaluation_json"])
        except (TypeError, json.JSONDecodeError):
            continue
        if not isinstance(rec, dict) or not isinstance(ev, dict):
            continue
        evaluated = "candidate" in ev
        if evaluated and not isinstance(ev["candidate"], dict):
            continue
        incumbent = ev.get("incumbent")
        # Claude's fields can be null or malformed; a bad row must not break
        # every later cycle's prompt.
        proposed = [str(f.get("rule") or "") if isinstance(f, dict) else str(f)
                    for f in _as_list(rec.get("filter_rules")) if f is not None]
        proposed = [f for f in proposed if f]
        history.append({
            "created_at": row["created_at"],
            "parameter_changes": [c for c in _as_list(rec.get("parameter_changes"))
                                  if isinstance(c, dict)],
            # The filter set that was actually backtested (Claude's rules merged
            # with the analyzer's and capped), not just what Claude wrote.
            "filter_rules": [str(f) for f in _as_list(ev.get("candidate_filters"))
                             if f is not None]
            if evaluated else proposed,
            "evaluated": evaluated,
            # Whether Claude's proposal won; a no-filters promotion isn't its win.
            "promoted": bool(ev.get("promoted")) and not ev.get("filters_removed"),
            "filters_removed": bool(ev.get("promoted") and ev.get("filters_removed")),
            "reason": ev.get("reason", ""),
            "incumbent": incumbent if isinstance(incumbent, dict) else {},
            "candidate": ev.get("candidate", {}),
        })
    conn.close()
    return history


# ── Orchestration ───────────────────────────────────────────────────────

def load_closed_candles(config: dict, end=None) -> tuple[dict, pd.DataFrame]:
    """Closed candles of every trading pair, and of the regime pair.

    Returns ``({pair: df}, btc_df)``; ``btc_df`` is empty when the regime pair has
    no data (as in paper trading, nothing stands in for it). With ``end``, only
    candles strictly before it are kept.
    """
    timeframe = config["trading"]["timeframes"][0]
    conn = get_connection()
    try:
        def closed(pair):
            df = load_ohlcv(conn, pair, timeframe)
            # The newest stored candle may still be forming; judge on closed bars only.
            last = last_closed_index(df, timeframe) if not df.empty else None
            df = df.iloc[:last + 1] if last is not None else None
            if df is not None and end is not None:
                df = df[df.index < end]
            return df if df is not None and not df.empty else None

        dfs = {}
        for pair in config["trading"]["pairs"]:
            df = closed(pair)
            if df is not None:
                dfs[pair] = df
        btc_pair = regime_pair(config)
        btc_df = dfs[btc_pair] if btc_pair in dfs else closed(btc_pair)
    finally:
        conn.close()
    return dfs, (btc_df if btc_df is not None else pd.DataFrame())


def run_promotion(strategy: str, review: dict, findings: dict, config: dict,
                  trade_start, dry_run: bool = False) -> dict:
    """Evaluate Claude's proposal against the current version and promote it if better."""
    from src.backtest.costs import trading_costs
    from src.learning.filter_rules import _configured_filter_limit

    cfg = promotion_config(config)
    risk = config.get("risk", {})
    timeframe = config["trading"]["timeframes"][0]
    capital = config.get("simulation", {}).get("initial_capital", 10_000_000)

    conn = get_connection()
    inc_params = load_latest_parameters(conn, strategy)
    if inc_params is None:
        inc_params = copy.deepcopy(config.get("strategy", {}).get(strategy, {}))
    # Both versions are judged under the regime gate as it stands (decided separately).
    gate = gate_enabled(strategy, config, conn=conn)
    conn.close()
    inc_params = drop_legacy(inc_params)
    dfs, btc_df = load_closed_candles(config)
    btc_pair = regime_pair(config)

    inc_filters = load_active_filters(strategy)
    proposed = review.get("updated_parameters")
    cand_params = drop_legacy(copy.deepcopy(proposed)) if isinstance(proposed, dict) and proposed \
        else copy.deepcopy(inc_params)
    cand_filters = candidate_filters(review, findings, _configured_filter_limit())

    costs = trading_costs(config)
    empty = {"trades": 0, "expectancy": 0.0, "win_rate": 0.0, "max_drawdown": 0.0,
             "per_pair": {}}
    incumbent = evaluate_bundle(strategy, dict(inc_params, risk=risk), inc_filters, dfs,
                                timeframe, trade_start, costs, capital, btc_df=btc_df,
                                gate=gate)
    bad = invalid_parameters(inc_params, cand_params)
    candidate, failure = empty, None
    btc_rules = sorted({f["feature"] for f in cand_filters if f["feature"].startswith("btc_")})
    if bad:
        failure = f"invalid parameter values: {', '.join(bad[:5])}"
    elif btc_rules and btc_df.empty:
        # Without the regime pair these rules would be skipped, not tested.
        failure = f"no {btc_pair} candles to evaluate {', '.join(btc_rules)}"
    else:
        try:
            candidate = evaluate_bundle(strategy, dict(cand_params, risk=risk), cand_filters,
                                        dfs, timeframe, trade_start, costs, capital,
                                        btc_df=btc_df, gate=gate)
        except Exception as e:  # a malformed proposal must not abort the cycle
            failure = f"candidate backtest failed: {type(e).__name__}: {e}"
    if failure:
        promote, reason = False, failure
    else:
        changed = bundle_changed(inc_params, inc_filters, cand_params, cand_filters)
        promote, reason = decide(incumbent, candidate, cfg, changed)

    evaluation = {
        "holdout_start": str(trade_start),
        "regime_gate": gate,
        "costs": costs,  # holdout results are only comparable under the same costs
        "incumbent": incumbent,
        "candidate": candidate,
        "candidate_filters": [f"{f['feature']} {f['operator']} {f['threshold']}"
                              for f in cand_filters],
    }

    # The proposal lost. Old filters can starve a strategy so badly that no
    # proposal wins on its few trades; try the current params with no filters
    # under the same rule (unless that is exactly what was just tested).
    save_params, save_filters, saved = cand_params, cand_filters, candidate
    source, notes = "claude_auto_review", json.dumps(review.get("key_insights", []))
    already_tested = not failure and not bundle_changed(inc_params, [], cand_params, cand_filters)
    if not promote and inc_filters and not already_tested:
        no_filters = evaluate_bundle(strategy, dict(inc_params, risk=risk), [], dfs,
                                     timeframe, trade_start, costs, capital, btc_df=btc_df,
                                     gate=gate)
        evaluation["no_filters"] = no_filters
        ok, why = decide(incumbent, no_filters, cfg, changed=True)
        if ok:
            promote, reason = True, f"all filters removed: {why} (proposal rejected: {reason})"
            evaluation["filters_removed"] = True
            save_params, save_filters, saved = inc_params, [], no_filters
            source, notes = "no_filter_fallback", json.dumps(["all filters removed"])

    evaluation.update({"promoted": promote and not dry_run, "would_promote": promote,
                       "reason": reason})
    if promote and not dry_run:
        # One transaction: paper traders must never see the new params with the
        # old filters (or the reverse), and a crash must not leave half a bundle.
        conn = get_connection()
        try:
            version = save_parameters(
                conn, strategy, save_params, source=source,
                performance={"holdout": saved, "win_rate": saved["win_rate"]},
                notes=notes, commit=False,
            )
            # Version numbers restart after --reset-params; the row id doesn't.
            param_id = conn.execute(
                "SELECT id FROM strategy_parameters WHERE strategy = ? AND version = ? "
                "ORDER BY id DESC LIMIT 1", (strategy, version)).fetchone()[0]
            replace_active_filters(strategy, save_filters, conn=conn, commit=False)
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
        evaluation["version"], evaluation["param_id"] = version, param_id
    return evaluation
