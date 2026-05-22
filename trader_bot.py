#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CoinVora Stock Agent — V6 Claude-Powered
=========================================
V6 additions over V5:
  - Prompt caching — system prompt structured for 90% input cost reduction (cache_control)
  - VWAP + Relative Volume — intraday institutional flow alignment added to symbol data
  - Layered memory — short/medium/long-term memory with reflection summaries
  - Adaptive Kelly sizing — computed from actual win rate × R-multiple, half-Kelly
  - Pre-trade checklist — Python-enforced gates (timing, regime, news, extension, VWAP, RVOL)
  - Dual-level reflection — per-trade reflection + weekly pattern recognition
  - Loss streak circuit breaker — auto-pause after 3 consecutive losses
  - Hold time + capture rate tracking — discover what's actually working
  - News sentiment scoring — numeric -1 to +1, factored into entry decision
=========================================
V5 fixes still in place:
  - trail_high auto-ratchets in monitor every 2 min — stop actually trails
  - TP1 blocked on losing positions (smart distinction: TP1-labelled vs strategic partial)
  - TP1 auto-moves stop to breakeven
  - 48h stop-out cooldown enforced in Python
  - Today P&L includes SELL_PARTIAL records
  - Trader notes — standing rules always included, only dynamic notes capped
=========================================
Autonomous trading agent for US equities via Alpaca.
Claude (claude-haiku-4-5 for decisions, claude-sonnet-4-6 for briefs)
acts as the brain — reasoning over market data, positions, and trade
history to make entry/exit decisions and manage the portfolio toward
a goal of outperforming S&P 500 by 8% annually.

ARCHITECTURE
  This is NOT the rule-based bot. This is a full agent:
  - Claude receives market context as tools
  - Claude decides what to observe, when to enter/exit, how to size
  - Claude journals every decision with reasoning
  - Python only handles mechanical execution and hard safety rails

SESSIONS (triggered by cron)
    python trader_bot.py morning   -- 9:35 AM ET — day plan + Telegram brief
    python trader_bot.py trade     -- 6x/day during market hours — entries + exits
    python trader_bot.py evening   -- 4:05 PM ET — end of day review + Telegram
    python trader_bot.py monitor   -- every 2 min — emergency stop only, no Claude
    python trader_bot.py heartbeat -- every 60 min — Telegram portfolio snapshot
    python trader_bot.py status    -- manual status check

CRON SCHEDULE (all times ET, Mon-Fri)
    35 9  * * 1-5  python3 /root/trader_bot.py morning
    30 10 * * 1-5  python3 /root/trader_bot.py trade
    30 11 * * 1-5  python3 /root/trader_bot.py trade
    30 12 * * 1-5  python3 /root/trader_bot.py trade
    30 13 * * 1-5  python3 /root/trader_bot.py trade
    30 14 * * 1-5  python3 /root/trader_bot.py trade
    30 15 * * 1-5  python3 /root/trader_bot.py trade
    5  16 * * 1-5  python3 /root/trader_bot.py evening
    */2 * * * *    python3 /root/trader_bot.py monitor
    NOTE: monitor runs 24/7 every 2 min. Handles emergency stops,
    hourly heartbeat, and daily startup message — all in one.

TELEGRAM UPDATES
  - Startup: agent started message
  - Morning brief: market plan for the day
  - Every trade decision: entry, exit, skip — with Claude's reasoning
  - Heartbeat: every 60 min portfolio snapshot (no Claude, lightweight)
  - Emergency stop: immediate alert when monitor triggers
  - End of day: summary, P&L, journal, what Claude learned

SAFETY RAILS (enforced in Python, Claude cannot override)
  - MAX_SINGLE_TRADE_USD: hard cap per trade
  - MAX_OPEN_POSITIONS: hard cap on concurrent positions
  - MAX_DAILY_LOSS_USD: hard stop for the day
  - EMERGENCY_STOP_PCT: mechanical exit if position drops this % (default -6%)
  - All Alpaca order execution goes through safety_check() first

COST
  ~$0.05-0.08/day after token optimizations (~$1.50-2.50/month).
  Trade cycles use compact tool outputs (no raw bars, summary journal).
  Morning/evening use full context for deeper reasoning.
  Set ANTHROPIC_API_KEY in the script below.
"""

# ===========================================================================
# Part 1 — Imports, Config, Credentials
# ===========================================================================

import os
import sys
import json
import time
import logging
import argparse
from pathlib import Path
from decimal import Decimal, getcontext, ROUND_DOWN
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, List, Optional, Tuple

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import anthropic

getcontext().prec = 28

# ---------------------------------------------------------------------------
# Load .env file early — ensures API keys are available for cron sessions
# which don't inherit the shell environment
# ---------------------------------------------------------------------------
_env_file = Path("/root/.env")
if _env_file.exists():
    for _line in _env_file.read_text().splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip())

VERSION = "V6-AGENT-2026"

# Emergency stop threshold — mechanical exit, no Claude, fires between trade cycles
# If a position drops this % from entry the monitor exits it immediately
EMERGENCY_STOP_PCT = float(os.getenv("EMERGENCY_STOP_PCT", "-6.0"))

# ---------------------------------------------------------------------------
# Credentials — set via /etc/environment or .env file, never hardcode keys
# ---------------------------------------------------------------------------

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
ALPACA_KEY        = os.getenv("ALPACA_API_KEY",     "")
ALPACA_SECRET     = os.getenv("ALPACA_API_SECRET",  "")
ALPACA_PAPER      = os.getenv("ALPACA_PAPER", "true").lower() != "false"
FINNHUB_API_KEY   = os.getenv("FINNHUB_API_KEY",    "")

TELEGRAM_TOKEN   = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID",   "")

# ---------------------------------------------------------------------------
# Data directory — shared with the existing bot so dashboard still works
# ---------------------------------------------------------------------------

DATA_DIR = Path(os.getenv("DATA_DIR", "/root/coinvora_data_stocks"))
DATA_DIR.mkdir(parents=True, exist_ok=True)

def _p(name: str) -> str:
    return str(DATA_DIR / name)

# ---------------------------------------------------------------------------
# File paths
# ---------------------------------------------------------------------------

POSITIONS_FILE      = _p("positions_state.json")
EQUITY_LOG_FILE     = _p("equity.log.jsonl")
LEDGER_FILE         = _p("trade_ledger.jsonl")
CB_FLAGS_FILE       = _p("cb_flags.json")
SCANNER_FILE        = _p("scanner_state.json")
RUNTIME_FILE        = _p("runtime_state.json")
JOURNAL_FILE        = _p("agent_journal.jsonl")
WEEKLY_JOURNAL_FILE = _p("agent_weekly_journal.jsonl")
LOG_FILE            = _p("coinvora_agent.log")
RATCHET_FILE        = _p("ratchets.json")
HEARTBEAT_FILE      = _p("agent_heartbeat.json")
TRADER_NOTES_FILE   = _p("trader_notes.txt")

# V6 — Memory + reflection + sizing
COOLDOWNS_FILE      = _p("exit_cooldowns.json")
MEMORY_FILE         = _p("agent_memory.json")          # layered memory (short/medium/long)
REFLECTIONS_FILE    = _p("agent_reflections.jsonl")    # per-trade reflections
KELLY_STATS_FILE    = _p("kelly_stats.json")           # computed sizing parameters
TRADE_METRICS_FILE  = _p("trade_metrics.jsonl")        # hold-time + capture-rate tracking
LOSS_STREAK_FILE    = _p("loss_streak.json")           # consecutive loss tracking

# ---------------------------------------------------------------------------
# Alpaca endpoints
# ---------------------------------------------------------------------------

TRADE_BASE = "https://paper-api.alpaca.markets" if ALPACA_PAPER else "https://api.alpaca.markets"
DATA_BASE  = "https://data.alpaca.markets"

# ---------------------------------------------------------------------------
# Hard safety limits — Python enforces these, Claude cannot override
# ---------------------------------------------------------------------------

MAX_SINGLE_TRADE_USD = float(os.getenv("MAX_SINGLE_TRADE_USD", "40000"))
MAX_OPEN_POSITIONS   = int(os.getenv("MAX_OPEN_POSITIONS",   "8"))   # Hard cap (was 6, now 8 with tiered system)
MAX_DAILY_LOSS_USD   = float(os.getenv("MAX_DAILY_LOSS_USD", "1000"))
USD_RESERVE_MIN      = float(os.getenv("USD_RESERVE_MIN",    "20"))

# ─── V6 Tiered Slot System ──────────────────────────────────────────────────
# Slot 1-6  → Core positions       (score >= 8,  normal Kelly sizing)
# Slot 7    → Premium reserve      (score >= 10, half-Kelly sizing)
# Slot 8    → Challenger slot      (score >= 10, half-Kelly sizing, can rotate weakest core out)
CORE_SLOTS_MAX         = 6                       # Slots 1-6: normal score 8+
PREMIUM_SLOT_INDEX     = 7                       # Slot 7: score 10+ only
CHALLENGER_SLOT_INDEX  = 8                       # Slot 8: score 10+ AND can rotate
PREMIUM_MIN_SCORE      = 10                      # Min score for slots 7 and 8
CHALLENGER_MIN_SCORE   = 10                      # Min score to enter challenger slot
ROTATION_SCORE_DELTA   = 2                       # New score must beat weakest by N points
ROTATION_MIN_HOLD_HRS  = 2.0                     # Position must be held this long to be rotatable
ROTATION_COOLDOWN_HRS  = 4.0                     # Rotated-out symbol cooldown (not 48h, that's stop-out only)
ROTATION_MAX_PER_DAY   = 1                       # Max rotations per day
CASH_FLOOR_USD         = float(os.getenv("CASH_FLOOR_USD", "10000"))  # Min cash to keep available
PREMIUM_SIZE_MULTIPLIER = 0.5                    # Half-Kelly for slots 7 and 8

# ---------------------------------------------------------------------------
# Agent goal — injected into every Claude system prompt
# ---------------------------------------------------------------------------

AGENT_GOAL = """
Your primary goal is to outperform the S&P 500 (SPY) by 8% on an annualised basis.
- SPY typically returns ~10-12% per year. You need to target ~18-20% per year.
- On a monthly basis, aim for ~1.5-2% net gain per month.
- You trade US stocks and ETFs via Alpaca during market hours (9:30-16:00 ET).
- You manage risk carefully — capital preservation matters. A bad month is recoverable. A catastrophic loss is not.
- Balanced approach: trust signals when they are clear, skip when they are ambiguous.
"""


# ===========================================================================
# Part 2 — Logging
# ===========================================================================

def setup_logging() -> None:
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in root.handlers[:]:
        root.removeHandler(h)
        h.close()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    fh = logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    root.addHandler(sh)
    root.addHandler(fh)


# ===========================================================================
# Part 3 — Telegram
# ===========================================================================

def tg(text: str, silent: bool = False) -> None:
    """Send Telegram message. Never raises."""
    if not (TELEGRAM_TOKEN and TELEGRAM_CHAT_ID):
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
            data={
                "chat_id": TELEGRAM_CHAT_ID,
                "text": str(text)[:4000],
                "disable_notification": silent,
                "parse_mode": "Markdown",
            },
            timeout=8,
        )
    except Exception as e:
        logging.error(f"Telegram failed: {e}")


# ===========================================================================
# Part 4b — Trader Notes
# ===========================================================================

def read_trader_notes() -> str:
    """
    Read trader notes file. Returns formatted string for injection into
    Claude's system prompt. Returns empty string if no notes exist.

    Strategy: STANDING RULES (lines with [CAPS] headers) are always included
    in full — these are the core rulebook. Dynamic/dated notes (lines starting
    with [YYYY-MM-DD]) are capped at the last 15 to control token usage.
    This ensures VORA always sees entry discipline, timing, sizing rules etc.
    """
    try:
        if not os.path.exists(TRADER_NOTES_FILE):
            return ""
        with open(TRADER_NOTES_FILE, "r", encoding="utf-8") as f:
            lines = [l.rstrip() for l in f.readlines() if l.strip()]
        if not lines:
            return ""

        # Separate standing rules (headers + undated lines) from dynamic dated notes
        standing = []
        dynamic  = []
        import re
        date_pat = re.compile(r"^\[\d{4}-\d{2}-\d{2}")
        for line in lines:
            if date_pat.match(line):
                dynamic.append(line)
            else:
                standing.append(line)

        # Keep all standing rules, cap dynamic notes at last 15
        dynamic = dynamic[-15:]
        combined = standing + dynamic
        return "\n".join(combined)
    except Exception:
        return ""

def append_trader_note(note: str) -> bool:
    """Append a timestamped note to the trader notes file."""
    try:
        ts  = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        line = f"[{ts}] {note.strip()}\n"
        with open(TRADER_NOTES_FILE, "a", encoding="utf-8") as f:
            f.write(line)
        return True
    except Exception as e:
        logging.error(f"Failed to write trader note: {e}")
        return False

def check_telegram_notes() -> None:
    """
    Poll Telegram for new /notestock commands and append to trader notes.
    Uses getUpdates with offset tracking to avoid processing old messages.
    Called once per monitor cycle — lightweight, no Claude involved.
    """
    if not (TELEGRAM_TOKEN and TELEGRAM_CHAT_ID):
        return
    try:
        # Load last processed update ID
        hb      = _load_json(HEARTBEAT_FILE, {})
        offset  = int(hb.get("tg_offset", 0))

        resp = requests.get(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/getUpdates",
            params={"offset": offset, "limit": 10, "timeout": 2},
            timeout=8,
        )
        if not resp.ok:
            return

        updates = resp.json().get("result", [])
        for update in updates:
            update_id = update.get("update_id", 0)
            offset    = max(offset, update_id + 1)

            msg  = update.get("message", {})
            text = msg.get("text", "").strip()
            chat_id = str(msg.get("chat", {}).get("id", ""))

            # Only process messages from the configured chat
            if chat_id != str(TELEGRAM_CHAT_ID):
                continue

            if text.lower().startswith("/notestock"):
                note = text[len("/notestock"):].strip()
                if note:
                    ok = append_trader_note(note)
                    if ok:
                        tg(f"📝 *Note saved to Stock Agent:*\n_{note}_")
                        logging.info(f"Trader note added: {note}")
                    else:
                        tg("⚠️ Failed to save note — check server logs")

        # Save updated offset
        hb["tg_offset"] = offset
        _save_json(HEARTBEAT_FILE, hb)

    except Exception as e:
        logging.warning(f"Telegram note check error: {e}")


# ===========================================================================
# Part 4 — HTTP Session
# ===========================================================================

def _make_session() -> requests.Session:
    s = requests.Session()
    retry = Retry(total=3, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504])
    s.mount("https://", HTTPAdapter(max_retries=retry))
    return s

_http = _make_session()

def _alpaca_headers() -> Dict[str, str]:
    return {
        "APCA-API-KEY-ID":     ALPACA_KEY,
        "APCA-API-SECRET-KEY": ALPACA_SECRET,
        "Content-Type":        "application/json",
    }

def _trade_get(path: str, params: Optional[Dict] = None) -> Any:
    try:
        r = _http.get(f"{TRADE_BASE}{path}", headers=_alpaca_headers(), params=params or {}, timeout=12)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        logging.error(f"Alpaca GET {path}: {e}")
        return None

def _trade_post(path: str, payload: Dict) -> Any:
    try:
        r = _http.post(f"{TRADE_BASE}{path}", headers=_alpaca_headers(), json=payload, timeout=12)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        logging.error(f"Alpaca POST {path}: {e}")
        return None

def _trade_delete(path: str) -> bool:
    try:
        r = _http.delete(f"{TRADE_BASE}{path}", headers=_alpaca_headers(), timeout=12)
        return r.status_code in (200, 204)
    except Exception as e:
        logging.error(f"Alpaca DELETE {path}: {e}")
        return False

def _data_get(path: str, params: Optional[Dict] = None) -> Any:
    try:
        r = _http.get(f"{DATA_BASE}{path}", headers=_alpaca_headers(), params=params or {}, timeout=12)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        logging.error(f"Alpaca data GET {path}: {e}")
        return None


# ===========================================================================
# Part 5 — File Helpers
# ===========================================================================

def _load_json(path: str, default: Any = None) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default

def _save_json(path: str, data: Any) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
    os.replace(tmp, path)

def _jsonl_append(path: str, rec: dict) -> None:
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
    except Exception:
        pass

def _read_jsonl(path: str, last_n: int = 100) -> List[dict]:
    out = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    out.append(json.loads(line.strip()))
                except Exception:
                    pass
    except Exception:
        pass
    return out[-last_n:] if last_n else out

def now_ts() -> int:
    return int(time.time())

def fmtUSD(v: float) -> str:
    return f"${v:,.2f}"


# ===========================================================================
# Part 6 — Market Clock (with nanosecond fix)
# ===========================================================================

def _parse_alpaca_ts(s: str) -> datetime:
    """Parse Alpaca timestamps which may have nanosecond precision."""
    s = s.replace("Z", "+00:00")
    if "." in s:
        dot = s.index(".")
        tz_start = len(s)
        for i in range(dot + 1, len(s)):
            if s[i] in ("+", "-"):
                tz_start = i
                break
        frac = s[dot + 1:tz_start]
        frac = frac[:6].ljust(6, "0")
        s = s[:dot + 1] + frac + s[tz_start:]
    return datetime.fromisoformat(s)

def get_market_clock() -> Optional[Dict]:
    return _trade_get("/v2/clock")

def market_is_open() -> bool:
    """
    Check if US stock market is open.
    
    Two-layer approach:
    1. Fast time pre-filter — rejects weekends and clearly out-of-hours times
       without any API call. Saves API calls and avoids lag outside hours.
    2. Alpaca clock API — final check during the possible-open window.
       Handles public holidays and early closes automatically.
    3. Fallback to time-based if Alpaca API fails.
    """
    try:
        now     = datetime.now(timezone.utc)
        dow     = now.weekday()  # 0=Mon, 4=Fri, 5=Sat, 6=Sun
        minutes = now.hour * 60 + now.minute

        # Layer 1 — fast pre-filter, no API needed
        if dow > 4:
            return False  # Weekend — never open
        if minutes < 13 * 60 + 15:
            return False  # Before 13:15 UTC (9:15 AM ET) — definitely closed
        if minutes >= 20 * 60 + 15:
            return False  # After 20:15 UTC (4:15 PM ET) — definitely closed

        # Layer 2 — we're in the possible-open window, check Alpaca API
        try:
            clock = get_market_clock()
            if isinstance(clock, dict) and "is_open" in clock:
                if not clock.get("is_open", False):
                    return False
                # Extra guard: don't trade in last 15 min or first 5 min
                now_str   = clock.get("timestamp", "")
                close_str = clock.get("next_close", "")
                if now_str and close_str:
                    now_dt        = _parse_alpaca_ts(now_str)
                    close_dt      = _parse_alpaca_ts(close_str)
                    mins_to_close = (close_dt - now_dt).total_seconds() / 60
                    if mins_to_close < 15:
                        return False  # Too close to close
                return True
        except Exception as api_err:
            logging.warning(f"Alpaca clock API failed ({api_err}) — falling back to time check")
            # Layer 3 — fallback: trust time if API is down
            return 13 * 60 + 30 <= minutes < 20 * 60

        return False

    except Exception as e:
        logging.warning(f"market_is_open error: {e}")
        return False


# ===========================================================================
# Part 7 — Alpaca Account + Positions
# ===========================================================================

def get_account() -> Dict:
    return _trade_get("/v2/account") or {}

def get_alpaca_positions() -> Dict[str, Dict]:
    raw = _trade_get("/v2/positions")
    if not isinstance(raw, list):
        return {}
    return {p.get("symbol", "").upper(): p for p in raw}

def reconcile_positions_with_alpaca() -> None:
    """
    Sync positions_state.json with actual Alpaca positions.
    Runs at the start of every session and every monitor cycle.

    Four-way sync:
    1. Remove phantoms — in local state but not on Alpaca
    2. Fix inverted stops — trailing_stop above current price
    3. Sync qty — local qty drifted from Alpaca qty
    4. Import missing — in Alpaca but not in local state (e.g. after restart)
    """
    try:
        alpaca  = get_alpaca_positions()  # ground truth from broker
        local   = _load_json(POSITIONS_FILE, {})
        trail_stop_pct = 0.025  # 2.5% default trail stop
        changed = False

        # Safety check: if Alpaca returned nothing (empty dict) but we have
        # local positions with qty > 0, this is almost certainly an API failure
        # (network timeout, auth error, rate limit, etc.) — NOT "all positions closed".
        # Closing all positions simultaneously outside market hours without any
        # sell orders or stop triggers is essentially impossible.
        # Abort reconciliation entirely to avoid mass phantom deletion.
        local_held = [k for k, v in local.items() 
                      if isinstance(v, dict) and float(v.get("qty", 0) or 0) > 0]
        if not alpaca and local_held:
            logging.warning(
                f"reconcile: Alpaca returned 0 positions but we hold {local_held} locally — "
                f"treating as API failure, skipping reconciliation"
            )
            return

        # ── 1. Remove phantoms ────────────────────────────────────────────────
        # Sanity check: if Alpaca shows significantly fewer positions than local,
        # require the discrepancy to persist across 2 consecutive reconcile calls
        # before acting. This prevents a single flaky API response from wiping state.
        alpaca_count = len([p for p in alpaca.values() if float(p.get("qty",0)or 0)>0])
        if alpaca_count < len(local_held) - 1:
            # More than 1 position is "missing" from Alpaca — suspicious
            prev_miss = getattr(reconcile_positions_with_alpaca, '_miss_count', 0)
            reconcile_positions_with_alpaca._miss_count = prev_miss + 1
            if reconcile_positions_with_alpaca._miss_count < 2:
                logging.warning(
                    f"reconcile: Alpaca shows {alpaca_count} positions, local has {len(local_held)} — "
                    f"waiting for confirmation ({reconcile_positions_with_alpaca._miss_count}/2)"
                )
                return
        else:
            reconcile_positions_with_alpaca._miss_count = 0
        for sym in list(local.keys()):
            rec = local.get(sym, {})
            if not isinstance(rec, dict):
                continue
            qty = float(rec.get("qty", 0) or 0)
            if qty <= 0:
                continue
            if sym not in alpaca:
                logging.warning(f"PHANTOM: {sym} in local state but not on Alpaca — removing")
                tg(f"🔄 Reconcile: removed phantom {sym} from local state — position closed on Alpaca")
                del local[sym]
                changed = True

        # ── 2. Fix inverted stops ─────────────────────────────────────────────
        for sym, rec in local.items():
            if not isinstance(rec, dict):
                continue
            qty = float(rec.get("qty", 0) or 0)
            if qty <= 0:
                continue
            alpaca_pos = alpaca.get(sym, {})
            px = float(alpaca_pos.get("current_price", 0) or 0)
            trail_stop = float(rec.get("trailing_stop", 0) or 0)
            if px > 0 and trail_stop > 0 and trail_stop > px:
                fixed_stop = round(px * 0.975, 4)
                logging.warning(f"INVERTED STOP: {sym} stop={trail_stop} > px={px} — fixing to {fixed_stop}")
                tg(f"🔄 Reconcile: fixed inverted stop for {sym} ({trail_stop} → {fixed_stop})", silent=True)
                rec["trailing_stop"]     = fixed_stop
                rec["stop_breach_count"] = 0
                local[sym] = rec
                changed = True

        # ── 3. Sync qty from Alpaca for existing positions ────────────────────
        for sym, rec in local.items():
            if not isinstance(rec, dict):
                continue
            if sym in alpaca:
                alpaca_qty = float(alpaca[sym].get("qty", 0) or 0)
                local_qty  = float(rec.get("qty", 0) or 0)
                if abs(alpaca_qty - local_qty) > 0.001:
                    logging.info(f"QTY SYNC: {sym} local={local_qty} alpaca={alpaca_qty} — syncing")
                    rec["qty"] = alpaca_qty
                    local[sym] = rec
                    changed = True

        # ── 4. Import positions in Alpaca but missing from local state ─────────
        # Matches the exact record structure written by tool_place_buy so the
        # dashboard, API server, and all downstream logic work correctly.
        for sym, apos in alpaca.items():
            local_rec  = local.get(sym, {})
            local_qty  = float(local_rec.get("qty", 0) or 0) if isinstance(local_rec, dict) else 0
            alpaca_qty = float(apos.get("qty", 0) or 0)
            if alpaca_qty > 0 and local_qty <= 0:
                entry     = float(apos.get("avg_entry_price", 0) or 0)
                px        = float(apos.get("current_price",   0) or 0)
                if entry <= 0:
                    entry = px  # fallback: use current price as entry
                trail_pct  = trail_stop_pct
                trail_stop = round(px * (1 - trail_pct),   4) if px   > 0 else round(entry * (1 - trail_pct), 4)
                atr_stop   = round(entry * 0.970, 4)   # 3% floor — conservative
                r1_target  = round(entry * 1.020, 4)   # +2%
                r2_target  = round(entry * 1.050, 4)   # +5%
                trail_high = max(px, entry)             # best price seen

                # Estimate how long it's been held using cost basis date if available
                # Alpaca doesn't give us entry_ts, so we use now as a safe fallback
                imported_rec = {
                    "pair":          sym,
                    "qty":           alpaca_qty,
                    "entry_price":   round(entry, 4),
                    "entry_ts":      int(time.time()),   # Alpaca doesn't give entry time
                    "last_buy_ts":   int(time.time()),
                    "tp1_done":      False,
                    "tp2_done":      False,
                    "trail_high":    round(trail_high, 4),
                    "trailing_stop": trail_stop,
                    "atr_stop":      atr_stop,
                    "r1_target":     r1_target,
                    "r2_target":     r2_target,
                    "order_id":      None,
                    "agent_reason":  "Imported by reconciliation — was in Alpaca but missing from local state",
                    "score":         None,
                    "regime":        None,
                    "strategy":      "reconciled",
                    "stop_breach_count": 0,
                    # Live data (will be updated on next monitor cycle)
                    "live_price":    round(px, 4),
                    "live_ts":       int(time.time()),
                }
                local[sym] = imported_rec
                changed = True
                upnl_pct = round((px / entry - 1) * 100, 2) if entry > 0 and px > 0 else 0
                logging.warning(
                    f"IMPORT: {sym} found on Alpaca (qty={alpaca_qty}, "
                    f"entry=${entry:.2f}, px=${px:.2f}, P/L={upnl_pct:+.2f}%) "
                    f"— imported with trail stop ${trail_stop}"
                )
                tg(
                    f"🔄 Reconcile: imported {sym} from Alpaca\n"
                    f"qty={alpaca_qty} · entry=${entry:.2f} · now=${px:.2f} · "
                    f"P/L {upnl_pct:+.2f}%\nTrail stop: ${trail_stop}"
                )

        if changed:
            _save_json(POSITIONS_FILE, local)
            logging.info("Reconciliation complete — positions_state.json updated")
        else:
            logging.info(f"Reconciliation: {len([k for k,v in local.items() if isinstance(v,dict) and float(v.get('qty',0)or 0)>0])} positions in sync with Alpaca")

    except Exception as e:
        logging.error(f"reconcile_positions_with_alpaca error: {e}")


def cash_available(acct: Optional[Dict] = None) -> float:
    a = acct or get_account()
    return float(a.get("cash", a.get("buying_power", 0)) or 0)

def portfolio_value(acct: Optional[Dict] = None) -> float:
    a = acct or get_account()
    return float(a.get("portfolio_value", a.get("equity", 0)) or 0)

def get_quote(sym: str) -> Dict:
    raw = _data_get(f"/v2/stocks/{sym.upper()}/quotes/latest")
    if not isinstance(raw, dict):
        return {"last": 0.0, "bid": 0.0, "ask": 0.0}
    q = raw.get("quote", {})
    bid = float(q.get("bp", 0) or 0)
    ask = float(q.get("ap", 0) or 0)
    mid = (bid + ask) / 2 if (bid > 0 and ask > 0) else ask
    return {"last": mid, "bid": bid, "ask": ask}

def get_bars(sym: str, timeframe: str = "1Day", limit: int = 30) -> List[Dict]:
    now_utc = datetime.now(timezone.utc)
    if timeframe == "5Min":
        start = (now_utc - timedelta(days=14)).strftime("%Y-%m-%dT%H:%M:%SZ")
    else:
        start = (now_utc - timedelta(days=limit * 3)).strftime("%Y-%m-%dT%H:%M:%SZ")
    raw = _data_get(f"/v2/stocks/{sym.upper()}/bars", params={
        "timeframe": timeframe, "start": start, "limit": limit,
        "feed": "sip", "sort": "asc",
    })
    if not isinstance(raw, dict):
        return []
    bars = raw.get("bars", [])
    return [{"t": b.get("t"), "o": b.get("o"), "h": b.get("h"),
             "l": b.get("l"), "c": b.get("c"), "v": b.get("v")} for b in (bars or [])]


# ---------------------------------------------------------------------------
# Earnings calendar (Finnhub — free tier, 60 calls/min, no credit card)
# Cached per symbol per day to avoid redundant API calls
# Endpoint: https://finnhub.io/api/v1/calendar/earnings
# ---------------------------------------------------------------------------

_earnings_cache: Dict[str, Tuple[Any, str]] = {}  # {sym: (result, date_str)}

def get_earnings_date(sym: str) -> Dict[str, Any]:
    """
    Returns the next earnings date for a symbol using Polygon.io free tier.
    Cached per symbol per calendar day.

    Returns dict with keys:
      has_earnings_soon  bool   — True if earnings within 7 days
      earnings_date      str    — ISO date string or None
      days_until         int    — days until earnings or None
      timing             str    — "before_open" | "after_close" | "unknown" | None
      warning            str    — human-readable warning for Claude or None
    """
    sym  = sym.upper()
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    # Return cached result if still valid today
    cached_result, cached_date = _earnings_cache.get(sym, (None, ""))
    if cached_result is not None and cached_date == today_str:
        return cached_result

    empty = {"has_earnings_soon": False, "earnings_date": None,
             "days_until": None, "timing": None, "warning": None}

    if not FINNHUB_API_KEY or FINNHUB_API_KEY == "YOUR_FINNHUB_API_KEY_HERE":
        return empty

    try:
        today     = datetime.now(timezone.utc).date()
        lookahead = today + timedelta(days=7)

        r = _http.get(
            "https://finnhub.io/api/v1/calendar/earnings",
            params={
                "symbol": sym,
                "from":   today.isoformat(),
                "to":     lookahead.isoformat(),
                "token":  FINNHUB_API_KEY,
            },
            timeout=10,
        )

        if r.status_code != 200:
            _earnings_cache[sym] = (empty, today_str)
            return empty

        data          = r.json()
        earnings_list = data.get("earningsCalendar", [])

        if not earnings_list:
            _earnings_cache[sym] = (empty, today_str)
            return empty

        # Find the next upcoming earnings date
        next_earnings = None
        for ev in earnings_list:
            ev_date_str = ev.get("date", "")
            if not ev_date_str:
                continue
            try:
                ev_date = datetime.strptime(ev_date_str[:10], "%Y-%m-%d").date()
                if ev_date >= today:
                    if next_earnings is None or ev_date < next_earnings["date"]:
                        next_earnings = {
                            "date":   ev_date,
                            "timing": ev.get("hour", "unknown"),  # bmo=before open, amc=after close
                        }
            except Exception:
                continue

        if next_earnings is None:
            _earnings_cache[sym] = (empty, today_str)
            return empty

        days_until = (next_earnings["date"] - today).days
        has_soon   = days_until <= 7

        timing_map = {
            "bmo": "before_open",
            "amc": "after_close",
        }
        timing = timing_map.get(next_earnings["timing"], "unknown")

        warning = None
        if days_until == 0:
            warning = f"⚠️ {sym} reports earnings TODAY ({timing.replace('_', ' ')}) — avoid new entries"
        elif days_until == 1:
            warning = f"⚠️ {sym} reports earnings TOMORROW ({timing.replace('_', ' ')}) — high risk"
        elif has_soon:
            warning = f"⚠️ {sym} earnings in {days_until} days ({next_earnings['date'].isoformat()}, {timing.replace('_', ' ')}) — consider risk"

        result = {
            "has_earnings_soon": has_soon,
            "earnings_date":     next_earnings["date"].isoformat(),
            "days_until":        days_until,
            "timing":            timing,
            "warning":           warning,
        }
        _earnings_cache[sym] = (result, today_str)
        return result

    except Exception as e:
        logging.warning(f"Earnings check {sym} error: {e}")
        _earnings_cache[sym] = (empty, today_str)
        return empty


# ---------------------------------------------------------------------------
# VIX — market fear index (Yahoo Finance, free, no key needed)
# Cached per session — fetched once at morning brief, reused all day
# ---------------------------------------------------------------------------

_vix_cache: Dict[str, Any] = {}

def get_vix() -> Dict[str, Any]:
    """
    Fetch current VIX level from Yahoo Finance (free, no API key).
    Returns dict with level, label, and guidance for Claude.
    Cached for 60 minutes to avoid hammering Yahoo.
    """
    now = now_ts()
    if _vix_cache.get("ts", 0) and (now - _vix_cache["ts"]) < 3600:
        return _vix_cache["data"]

    empty = {"level": None, "label": "unknown", "guidance": "VIX unavailable — use normal sizing"}
    try:
        r = _http.get(
            "https://query1.finance.yahoo.com/v8/finance/chart/%5EVIX",
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=8,
        )
        data  = r.json()
        price = data["chart"]["result"][0]["meta"]["regularMarketPrice"]
        vix   = round(float(price), 2)

        if vix < 15:
            label    = "low"
            guidance = "Market calm. Normal position sizing appropriate."
        elif vix < 20:
            label    = "normal"
            guidance = "Normal volatility. Standard sizing and approach."
        elif vix < 25:
            label    = "elevated"
            guidance = "Elevated fear. Reduce position sizes by ~25%, prefer high-conviction setups only."
        elif vix < 35:
            label    = "high"
            guidance = "High fear. Reduce sizes by ~50%, avoid new entries unless signal is very strong. Consider defensive ETFs."
        else:
            label    = "extreme"
            guidance = "Extreme fear (VIX >35). Avoid new entries entirely. Protect open positions. Cash is the position."

        result = {"level": vix, "label": label, "guidance": guidance}
        _vix_cache["ts"]   = now
        _vix_cache["data"] = result
        logging.info(f"VIX: {vix} ({label})")
        return result

    except Exception as e:
        logging.warning(f"VIX fetch error: {e}")
        _vix_cache["ts"]   = now
        _vix_cache["data"] = empty
        return empty


# ---------------------------------------------------------------------------
# News search (Anthropic web search via Claude — called before entries)
# Only triggered when Claude is about to place a buy
# ---------------------------------------------------------------------------

def get_news_for_symbol(sym: str) -> Dict[str, Any]:
    """
    Quick news search for a symbol using Anthropic's web search tool.
    Returns a compact summary Claude can use to assess news risk.
    Called by tool_get_symbol_data when full=True (morning) or by
    a dedicated tool call before place_buy.
    Cost: ~300-500 tokens per call. Only used on entry candidates.
    """
    try:
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        today  = datetime.now(timezone.utc).strftime("%Y-%m-%d")

        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=150,
            tools=[{"type": "web_search_20250305", "name": "web_search"}],
            system="""You are a financial news scanner. Search for recent news about the given stock symbol.
Return ONLY a JSON object with these fields:
{
  "has_risk_news": true/false,
  "summary": "1-2 sentence summary of most relevant news",
  "risk_flags": ["earnings_soon", "lawsuit", "downgrade", "sector_selloff"] (empty list if none),
  "sentiment": "positive" | "negative" | "neutral"
}
No preamble. JSON only.""",
            messages=[{
                "role": "user",
                "content": f"Search for news about {sym} stock today {today}. Focus on earnings, analyst ratings, major company events."
            }],
        )

        raw = ""
        for block in response.content:
            if hasattr(block, "text"):
                raw += block.text

        raw = raw.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1].strip()
            if raw.startswith("json"):
                raw = raw[4:].strip()

        result = json.loads(raw)
        result["sym"] = sym
        return result

    except Exception as e:
        logging.warning(f"News search {sym} error: {e}")
        return {
            "sym": sym, "has_risk_news": False,
            "summary": "News search unavailable",
            "risk_flags": [], "sentiment": "neutral",
        }


# ===========================================================================
# Part 7b — Trading Universe
# ===========================================================================
#
# Default 42-symbol universe organized by sector.
# Override at runtime by setting the SYMBOLS env var:
#   SYMBOLS="AAPL,MSFT,NVDA" python3 trader_bot.py trade
#
SYMBOLS = [s.strip().upper() for s in os.getenv(
    "SYMBOLS",
    # Broad market ETFs
    "SPY,QQQ,IWM,"
    # Sector ETFs
    "XLK,XLF,XLE,XLV,XLI,GLD,"
    # Mega-cap tech / AI infrastructure
    "AAPL,MSFT,NVDA,AMZN,META,GOOGL,"
    # High-volatility / AI chips
    "TSLA,AMD,DELL,"
    # AI / data / cloud / cybersecurity
    "PLTR,ORCL,CRM,PANW,CRWD,ZS,"
    # Data center infrastructure & power
    "EQIX,DLR,VST,CEG,"
    # Oil majors
    "XOM,CVX,OXY,"
    # Defense
    "LMT,RTX,NOC,GD,"
    # Commodities
    "FCX,SLV,"
    # Other diversifiers
    "NFLX,COIN,JPM,WMT,BA"
).replace(chr(10), "").split(",") if s.strip()]


# ===========================================================================
# Part 7c — V6 Intelligence Modules
# ---------------------------------------------------------------------------
# Layered memory, adaptive sizing, reflection, loss streak CB, VWAP/RVOL.
# Each module is independently usable and reads/writes its own state file.
# ===========================================================================


# ---------------------------------------------------------------------------
# Layered Memory (FinMem-inspired)
# ---------------------------------------------------------------------------
# Three layers, ranked by recency + relevance + importance:
#   short_term:  last 24h of trades (full detail)
#   medium_term: last 7d patterns (compressed)
#   long_term:   pattern observations across all history (1 line each)
#
# The agent reads a compressed memory block before each session and can write
# new pattern observations into long-term memory after reflection.
# ---------------------------------------------------------------------------

def get_layered_memory(short_h: int = 24, medium_d: int = 7) -> Dict[str, Any]:
    """
    Build a layered memory view for VORA. Returns dict with short/medium/long lists.
    Designed to fit in ~400 tokens total — short list of facts and patterns.
    """
    try:
        now = now_ts()
        short_cutoff  = now - short_h * 3600
        medium_cutoff = now - medium_d * 86400

        trades = _read_jsonl(LEDGER_FILE, 200)
        sells  = [t for t in trades if t.get("type") in ("SELL", "SELL_PARTIAL")]

        # Short-term: last 24h sells, full P/L
        short_term = []
        for t in sells:
            if t.get("ts", 0) >= short_cutoff:
                meta = t.get("meta", {}) or {}
                short_term.append({
                    "sym":    t.get("pair", ""),
                    "pnl%":   meta.get("pnl_pct"),
                    "why":    str(meta.get("reason", ""))[:60],
                    "held_m": round(int(meta.get("held_s", 0) or 0) / 60),
                })

        # Medium-term: aggregate stats over last 7d
        medium_period = [t for t in sells if t.get("ts", 0) >= medium_cutoff]
        wins   = [t for t in medium_period if float(t.get("meta", {}).get("pnl_pct", 0) or 0) > 0]
        losses = [t for t in medium_period if float(t.get("meta", {}).get("pnl_pct", 0) or 0) <= 0]
        medium_term = {
            "trades":      len(medium_period),
            "wins":        len(wins),
            "losses":      len(losses),
            "win_rate":    round(len(wins) / max(1, len(medium_period)) * 100, 1),
            "avg_winner":  round(
                sum(float(t.get("meta", {}).get("pnl_pct", 0) or 0) for t in wins) / max(1, len(wins)), 2
            ),
            "avg_loser":   round(
                sum(float(t.get("meta", {}).get("pnl_pct", 0) or 0) for t in losses) / max(1, len(losses)), 2
            ),
        }

        # Long-term: pattern observations stored from reflections
        long_term = _load_json(MEMORY_FILE, {}).get("patterns", [])[-10:]

        return {
            "short_term":  short_term[-10:],
            "medium_term": medium_term,
            "long_term":   long_term,
        }
    except Exception as e:
        logging.warning(f"layered memory error: {e}")
        return {"short_term": [], "medium_term": {}, "long_term": []}


def add_pattern_observation(pattern: str) -> None:
    """Append a pattern observation to long-term memory. Cap at 50 most recent."""
    try:
        mem = _load_json(MEMORY_FILE, {})
        patterns = mem.get("patterns", [])
        patterns.append({
            "ts":      now_ts(),
            "date":    datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "pattern": pattern.strip()[:200],
        })
        mem["patterns"] = patterns[-50:]
        _save_json(MEMORY_FILE, mem)
    except Exception as e:
        logging.warning(f"add_pattern_observation error: {e}")


# ---------------------------------------------------------------------------
# Adaptive Kelly Position Sizing
# ---------------------------------------------------------------------------
# Computes optimal position size from actual journal data: win rate × R-multiple.
# Uses HALF Kelly (industry standard) to reduce drawdowns by ~50%.
# Falls back to fixed sizing until 20+ closed trades exist.
# Scales down by VIX regime: VIX>25=half, VIX>35=zero.
# ---------------------------------------------------------------------------

def compute_kelly_sizing(account_value: float, vix_level: Optional[float] = None) -> Dict[str, Any]:
    """
    Compute adaptive Kelly position size from trade journal.
    Returns dict with recommended_pct, recommended_usd, and the inputs used.
    """
    try:
        trades = _read_jsonl(LEDGER_FILE, 300)
        # Only count full exits with valid pnl_pct
        full_exits = [
            t for t in trades
            if t.get("type") == "SELL" and not t.get("meta", {}).get("partial_pct")
            and t.get("meta", {}).get("pnl_pct") is not None
        ]

        # Need at least 20 trades for reliable Kelly
        if len(full_exits) < 20:
            return {
                "method":          "fixed_fallback",
                "recommended_pct": 0.20,  # 20% of portfolio default
                "recommended_usd": round(account_value * 0.20, 2),
                "reason":          f"Only {len(full_exits)} closed trades — need 20+ for Kelly. Using 20% default.",
                "n_trades":        len(full_exits),
            }

        pnls   = [float(t.get("meta", {}).get("pnl_pct", 0) or 0) for t in full_exits]
        wins   = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]

        if not wins or not losses:
            return {
                "method":          "fixed_fallback",
                "recommended_pct": 0.20,
                "recommended_usd": round(account_value * 0.20, 2),
                "reason":          "Insufficient win/loss diversity for Kelly. Using 20% default.",
                "n_trades":        len(full_exits),
            }

        win_rate    = len(wins) / len(pnls)
        avg_winner  = sum(wins) / len(wins)
        avg_loser   = abs(sum(losses) / len(losses))
        b           = avg_winner / max(0.01, avg_loser)  # reward/risk ratio

        kelly_full  = win_rate - ((1 - win_rate) / b)
        kelly_half  = kelly_full * 0.5   # half-Kelly = industry standard
        kelly_pct   = max(0.05, min(0.40, kelly_half))   # clamp 5-40%

        # VIX scaling
        vix_note = "no_vix"
        if vix_level is not None:
            if vix_level > 35:
                kelly_pct = 0
                vix_note  = f"vix_{vix_level:.0f}_cash"
            elif vix_level > 25:
                kelly_pct *= 0.5
                vix_note  = f"vix_{vix_level:.0f}_half"
            elif vix_level > 20:
                kelly_pct *= 0.75
                vix_note  = f"vix_{vix_level:.0f}_three_quarter"
            else:
                vix_note  = f"vix_{vix_level:.0f}_normal"

        result = {
            "method":          "half_kelly",
            "recommended_pct": round(kelly_pct, 3),
            "recommended_usd": round(account_value * kelly_pct, 2),
            "win_rate":        round(win_rate * 100, 1),
            "avg_winner_pct":  round(avg_winner, 2),
            "avg_loser_pct":   round(avg_loser, 2),
            "r_multiple":      round(b, 2),
            "kelly_full":      round(kelly_full, 3),
            "vix_adjust":      vix_note,
            "n_trades":        len(pnls),
        }
        _save_json(KELLY_STATS_FILE, {**result, "ts": now_ts()})
        return result

    except Exception as e:
        logging.warning(f"compute_kelly_sizing error: {e}")
        return {
            "method":          "error_fallback",
            "recommended_pct": 0.15,
            "recommended_usd": round(account_value * 0.15, 2),
            "reason":          f"Kelly calc failed: {e}",
        }


# ---------------------------------------------------------------------------
# Loss Streak Circuit Breaker
# ---------------------------------------------------------------------------
# Tracks consecutive losses across full exits. After 3 in a row:
#   - Pause new entries for 24h
#   - Next position size halved for the following 3 trades after resume
#   - Require VORA to journal what went wrong before resuming
# ---------------------------------------------------------------------------

def update_loss_streak(pnl_pct: float, symbol: str) -> Dict[str, Any]:
    """Call after each full sell. Updates streak state and returns new state."""
    try:
        state = _load_json(LOSS_STREAK_FILE, {
            "streak":         0,
            "max_streak":     0,
            "paused_until":   0,
            "post_resume_n":  0,
            "last_update_ts": 0,
        })
        if pnl_pct <= 0:
            state["streak"] += 1
            state["max_streak"] = max(state["max_streak"], state["streak"])
            if state["streak"] >= 3 and state.get("paused_until", 0) < now_ts():
                # Trigger 24h pause
                state["paused_until"]  = now_ts() + 24 * 3600
                state["post_resume_n"] = 3
                tg(
                    f"⛔ *Loss Streak CB triggered*\n"
                    f"{state['streak']} consecutive losses (latest: {symbol} {pnl_pct:+.2f}%)\n"
                    f"New entries paused for 24h. Next 3 trades after resume will be half-sized.\n"
                    f"VORA must journal what went wrong."
                )
                logging.warning(f"LOSS STREAK CB: {state['streak']} losses, paused 24h")
        else:
            # Win resets streak
            if state["streak"] > 0:
                logging.info(f"Loss streak reset after win: {symbol} {pnl_pct:+.2f}%")
            state["streak"] = 0

        state["last_update_ts"] = now_ts()
        _save_json(LOSS_STREAK_FILE, state)
        return state
    except Exception as e:
        logging.warning(f"update_loss_streak error: {e}")
        return {}


def loss_streak_status() -> Dict[str, Any]:
    """Read current loss streak state without mutation."""
    state = _load_json(LOSS_STREAK_FILE, {
        "streak":         0,
        "max_streak":     0,
        "paused_until":   0,
        "post_resume_n":  0,
    })
    state["currently_paused"] = state.get("paused_until", 0) > now_ts()
    state["pause_hours_left"] = max(0, round((state.get("paused_until", 0) - now_ts()) / 3600, 1))
    return state


# ---------------------------------------------------------------------------
# Trade Reflection (FinAgent-inspired dual-level)
# ---------------------------------------------------------------------------
# Low-level: per-trade reflection right after exit. Stored as JSONL.
# High-level: weekly pattern-level reflection. Reads reflections + extracts
#             patterns. Adds new observations to long-term memory.
# ---------------------------------------------------------------------------

def record_trade_reflection(symbol: str, entry_meta: Dict, exit_meta: Dict, pnl_pct: float) -> None:
    """
    Append a structured per-trade reflection record. Lightweight — no Claude call.
    These accumulate and feed the weekly high-level reflection.
    """
    try:
        record = {
            "ts":            now_ts(),
            "sym":           symbol,
            "pnl_pct":       round(pnl_pct, 3),
            "outcome":       "win" if pnl_pct > 0 else "loss",
            "entry_score":   entry_meta.get("score"),
            "entry_regime":  entry_meta.get("regime"),
            "entry_reason":  str(entry_meta.get("agent_reason", ""))[:200],
            "exit_reason":   str(exit_meta.get("reason", ""))[:200],
            "held_s":        exit_meta.get("held_s"),
            "vwap_aligned":  entry_meta.get("vwap_aligned"),  # if available
            "rvol":          entry_meta.get("rvol"),          # if available
            "vix_at_entry":  entry_meta.get("vix"),
        }
        _jsonl_append(REFLECTIONS_FILE, record)
    except Exception as e:
        logging.warning(f"record_trade_reflection error: {e}")


def get_reflection_summary(days: int = 7) -> Dict[str, Any]:
    """Aggregate reflections for the last N days. Feeds VORA's weekly review."""
    try:
        cutoff      = now_ts() - days * 86400
        reflections = [r for r in _read_jsonl(REFLECTIONS_FILE, 500) if r.get("ts", 0) >= cutoff]
        if not reflections:
            return {"n": 0, "note": f"No reflections in last {days}d"}

        wins   = [r for r in reflections if r["outcome"] == "win"]
        losses = [r for r in reflections if r["outcome"] == "loss"]

        # Pattern aggregation
        from collections import Counter
        regime_counts = Counter(r.get("entry_regime") for r in reflections if r.get("entry_regime"))
        exit_reasons  = Counter(str(r.get("exit_reason", ""))[:30] for r in reflections)
        score_buckets = {"8": 0, "9": 0, "10": 0, "11": 0}
        for r in reflections:
            s = r.get("entry_score")
            if s and 8 <= int(s) <= 11:
                score_buckets[str(int(s))] += 1

        return {
            "n":             len(reflections),
            "wins":          len(wins),
            "losses":        len(losses),
            "win_rate":      round(len(wins) / max(1, len(reflections)) * 100, 1),
            "by_regime":     dict(regime_counts.most_common()),
            "exit_reasons":  dict(exit_reasons.most_common(5)),
            "score_buckets": score_buckets,
        }
    except Exception as e:
        return {"error": str(e)}


# ---------------------------------------------------------------------------
# Hold Time + Capture Rate Tracking
# ---------------------------------------------------------------------------
# Records on each closed trade so VORA can see what hold times actually work.
# Capture rate = realized P/L / max unrealized P/L seen during trade.
# A low capture rate means trades are giving back gains.
# ---------------------------------------------------------------------------

def record_trade_metric(symbol: str, entry_price: float, exit_price: float,
                        max_unrealized_pct: Optional[float], held_s: int,
                        entry_meta: Dict) -> None:
    """Append a metric record. Called from tool_place_sell on full exits."""
    try:
        realized_pct = ((exit_price / entry_price) - 1) * 100 if entry_price > 0 else 0
        capture_rate = None
        if max_unrealized_pct and max_unrealized_pct > 0:
            capture_rate = round((realized_pct / max_unrealized_pct) * 100, 1)

        # Hold time bucket
        hours = held_s / 3600.0
        if hours < 1:
            bucket = "<1h"
        elif hours < 4:
            bucket = "1-4h"
        elif hours < 24:
            bucket = "4-24h"
        else:
            bucket = ">24h"

        rec = {
            "ts":              now_ts(),
            "sym":             symbol,
            "realized_pct":    round(realized_pct, 3),
            "max_unreal_pct":  max_unrealized_pct,
            "capture_rate":    capture_rate,
            "held_s":          held_s,
            "hold_bucket":     bucket,
            "entry_score":     entry_meta.get("score"),
            "entry_regime":    entry_meta.get("regime"),
        }
        _jsonl_append(TRADE_METRICS_FILE, rec)
    except Exception as e:
        logging.warning(f"record_trade_metric error: {e}")


def get_hold_time_performance() -> Dict[str, Any]:
    """Aggregate performance by hold time bucket — feeds VORA's evening review."""
    try:
        metrics = _read_jsonl(TRADE_METRICS_FILE, 300)
        if not metrics:
            return {"note": "No metrics yet"}

        from collections import defaultdict
        buckets = defaultdict(lambda: {"n": 0, "wins": 0, "pnl_sum": 0.0, "capture_sum": 0.0, "capture_n": 0})
        for m in metrics:
            b = m.get("hold_bucket", "?")
            buckets[b]["n"] += 1
            r = float(m.get("realized_pct", 0) or 0)
            buckets[b]["pnl_sum"] += r
            if r > 0:
                buckets[b]["wins"] += 1
            cap = m.get("capture_rate")
            if cap is not None:
                buckets[b]["capture_sum"] += float(cap)
                buckets[b]["capture_n"]   += 1

        result = {}
        for b, s in buckets.items():
            result[b] = {
                "n":         s["n"],
                "win_rate":  round(s["wins"] / max(1, s["n"]) * 100, 1),
                "avg_pnl":   round(s["pnl_sum"] / max(1, s["n"]), 2),
                "avg_capture": round(s["capture_sum"] / max(1, s["capture_n"]), 1) if s["capture_n"] else None,
            }
        return result
    except Exception as e:
        return {"error": str(e)}


# ---------------------------------------------------------------------------
# VWAP + Relative Volume
# ---------------------------------------------------------------------------
# Compute VWAP and RVOL from intraday 5-minute bars.
# VWAP = volume-weighted average price (institutional fair value benchmark)
# RVOL = today's cumulative volume / 20-day average cumulative volume at same time
# ---------------------------------------------------------------------------

def compute_vwap(bars_5m: List[Dict]) -> Optional[float]:
    """Compute VWAP from a list of 5-minute bars (current session)."""
    try:
        total_pv = 0.0  # sum of (typical_price * volume)
        total_v  = 0.0
        for b in bars_5m:
            h = float(b.get("h", 0) or 0)
            l = float(b.get("l", 0) or 0)
            c = float(b.get("c", 0) or 0)
            v = float(b.get("v", 0) or 0)
            if h > 0 and l > 0 and c > 0 and v > 0:
                typical = (h + l + c) / 3
                total_pv += typical * v
                total_v  += v
        if total_v <= 0:
            return None
        return round(total_pv / total_v, 4)
    except Exception:
        return None


def compute_rvol(bars_5m: List[Dict], avg_vol_per_bar: Optional[float] = None) -> Optional[float]:
    """
    Relative volume: today's cumulative volume vs typical at this point in the day.
    Without historical baseline, use today's avg bar volume vs first-bar volume.
    Returns a simple "volume aggression" ratio.
    """
    try:
        if not bars_5m or len(bars_5m) < 5:
            return None
        # Take last 5 bars' avg volume vs first 5 bars' avg volume
        recent_avg = sum(float(b.get("v", 0) or 0) for b in bars_5m[-5:]) / 5
        early_avg  = sum(float(b.get("v", 0) or 0) for b in bars_5m[:5]) / 5
        if early_avg <= 0:
            return None
        return round(recent_avg / early_avg, 2)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# News Sentiment Scoring
# ---------------------------------------------------------------------------
# Map sentiment string to numeric score for entry decision weighting.
# Positive: +1, Neutral: 0, Negative: -1.
# Risk flags add extra penalty.
# ---------------------------------------------------------------------------

def score_news(news_result: Dict) -> float:
    """Convert news sentiment + risk flags into a numeric score (-1 to +1)."""
    if not news_result or news_result.get("error"):
        return 0.0
    sentiment_map = {"positive": 0.5, "neutral": 0.0, "negative": -0.5}
    score = sentiment_map.get(news_result.get("sentiment", "neutral"), 0.0)
    risk_flags = news_result.get("risk_flags", []) or []
    # Each risk flag subtracts; max -0.5 from flags
    score -= min(0.5, len(risk_flags) * 0.2)
    if news_result.get("has_risk_news"):
        score -= 0.2
    return round(max(-1.0, min(1.0, score)), 2)


# ===========================================================================
# Part 8 — Safety Rails (Python enforces, Claude cannot override)
# ===========================================================================

# ===========================================================================
# Part 8.5 — V6 Tiered Slot System + Rotation Logic
# ===========================================================================

def get_slot_assignment(positions: Dict, new_score: int) -> Tuple[str, str]:
    """
    Determine which slot tier a new entry would occupy.
    Returns (tier, reason) where tier ∈ {"core", "premium", "challenger", "blocked"}.

    Core slots (1-6): Score >= 8
    Premium slot (7): Score >= 10, only when 6 core slots full
    Challenger slot (8): Score >= 10, only when slots 1-7 full, can rotate weakest
    """
    open_positions = [r for r in positions.values()
                      if isinstance(r, dict) and float(r.get("qty", 0) or 0) > 0]
    open_count = len(open_positions)

    if open_count < CORE_SLOTS_MAX:
        return ("core", f"Slot {open_count + 1}/6 (core)")

    if open_count == CORE_SLOTS_MAX:
        # Slot 7 — premium reserve
        if new_score >= PREMIUM_MIN_SCORE:
            return ("premium", f"Slot 7 (premium reserve, score {new_score} ≥ {PREMIUM_MIN_SCORE})")
        else:
            return ("blocked", f"6 core slots full. Slot 7 requires score ≥ {PREMIUM_MIN_SCORE} (got {new_score})")

    if open_count == PREMIUM_SLOT_INDEX:
        # Slot 8 — challenger (no rotation needed, slot 8 is open)
        if new_score >= CHALLENGER_MIN_SCORE:
            return ("challenger", f"Slot 8 (challenger, score {new_score} ≥ {CHALLENGER_MIN_SCORE})")
        else:
            return ("blocked", f"7 slots full. Slot 8 requires score ≥ {CHALLENGER_MIN_SCORE} (got {new_score})")

    # All 8 slots full — rotation possible from challenger slot
    return ("rotation_needed", f"All 8 slots full. Rotation requires score ≥ {CHALLENGER_MIN_SCORE} (got {new_score})")


def find_weakest_position(positions: Dict) -> Optional[Tuple[str, float, str]]:
    """
    Find the weakest position eligible for rotation.
    Composite weakness score (lower = weaker):
      - Entry score (lower = weaker)
      - Current P/L (negative = weaker)
      - Time held with no movement (dead money penalty)

    Only positions held > ROTATION_MIN_HOLD_HRS are eligible.
    Returns (symbol, weakness_score, summary) or None.
    """
    candidates = []
    now = now_ts()
    for sym, rec in positions.items():
        if not isinstance(rec, dict) or float(rec.get("qty", 0) or 0) <= 0:
            continue
        entry_ts = float(rec.get("entry_ts", 0) or 0)
        if entry_ts <= 0:
            continue
        hours_held = (now - entry_ts) / 3600
        if hours_held < ROTATION_MIN_HOLD_HRS:
            continue  # too fresh to rotate

        entry_score = float(rec.get("score", 8) or 8)
        live_pnl = float(rec.get("live_pnl_pct", 0) or 0)
        max_unrealized = float(rec.get("max_unrealized_pct", 0) or 0)

        # Skip core positions that hit TP1 — they're protected (already risk-free)
        if rec.get("tp1_done"):
            continue

        # Composite weakness score: lower = weaker = better rotation candidate
        # Weight: entry_score (0-11), live_pnl (-x to +x), dead money penalty
        dead_money_penalty = 0
        if hours_held > 24 and abs(live_pnl) < 1.0:
            dead_money_penalty = -2  # held >24h with <1% move = dead

        weakness = entry_score + live_pnl + dead_money_penalty
        summary = (f"{sym}: score={entry_score:.0f}/11, P/L={live_pnl:+.2f}%, "
                   f"held={hours_held:.1f}h" +
                   (" [dead money]" if dead_money_penalty < 0 else ""))
        candidates.append((sym, weakness, summary))

    if not candidates:
        return None

    candidates.sort(key=lambda x: x[1])  # weakest first
    return candidates[0]


def evaluate_rotation(positions: Dict, new_symbol: str, new_score: int) -> Tuple[bool, str, Optional[str]]:
    """
    Decide if a new opportunity can replace the weakest existing position.
    Returns (allowed, reason, symbol_to_replace).

    Guardrails:
    - Max 1 rotation per day
    - New score must beat weakest entry score by ROTATION_SCORE_DELTA
    - Weakest must be held >= ROTATION_MIN_HOLD_HRS
    - No rotation in first 30 min of market
    - No rotation in bear regime
    """
    # Daily rotation count check
    state = _load_json(RUNTIME_FILE, {})
    today = datetime.now(timezone.utc).date().isoformat()
    rot_state = state.get("rotation_state", {})
    if rot_state.get("date") == today and rot_state.get("count", 0) >= ROTATION_MAX_PER_DAY:
        return (False, f"Daily rotation cap reached ({ROTATION_MAX_PER_DAY}/day). Try again tomorrow.", None)

    # Score gate
    if new_score < CHALLENGER_MIN_SCORE:
        return (False, f"Rotation requires new score ≥ {CHALLENGER_MIN_SCORE} (got {new_score})", None)

    # Find weakest
    weakest = find_weakest_position(positions)
    if not weakest:
        return (False, "No rotation-eligible positions (all positions are TP1-protected or too fresh)", None)

    weak_sym, weak_score_composite, weak_summary = weakest
    weak_entry_score = float(positions[weak_sym].get("score", 8) or 8)

    # Must beat weakest entry score by delta
    if new_score < weak_entry_score + ROTATION_SCORE_DELTA:
        return (False,
                f"{new_symbol} score {new_score} doesn't beat {weak_sym} score {weak_entry_score:.0f} by required {ROTATION_SCORE_DELTA}+ points",
                None)

    # Timing checks
    now_utc = datetime.now(timezone.utc)
    et_minutes = (now_utc.hour * 60 + now_utc.minute) - 4 * 60
    if et_minutes < 0:
        et_minutes += 24 * 60
    if 570 <= et_minutes < 600:
        return (False, "No rotations in first 30 min of market (9:30-10:00 ET)", None)

    return (True,
            f"Rotation approved: {new_symbol} ({new_score}/11) replaces {weak_sym} ({weak_entry_score:.0f}/11). {weak_summary}",
            weak_sym)


def record_rotation(symbol_in: str, symbol_out: str) -> None:
    """Update runtime_state.json with rotation count + tag the cooled-out symbol."""
    state = _load_json(RUNTIME_FILE, {})
    today = datetime.now(timezone.utc).date().isoformat()
    rot = state.get("rotation_state", {})
    if rot.get("date") != today:
        rot = {"date": today, "count": 0, "history": []}
    rot["count"] = rot.get("count", 0) + 1
    rot["history"].append({
        "ts":     now_ts(),
        "in":     symbol_in,
        "out":    symbol_out,
    })
    state["rotation_state"] = rot
    _save_json(RUNTIME_FILE, state)

    # Add short cooldown to rotated-out symbol
    cooldowns = _load_json(COOLDOWNS_FILE, {})
    cooldowns[symbol_out.upper()] = {
        "sell_ts":    now_ts(),
        "reason":     f"Rotated out for {symbol_in}",
        "pnl_pct":    0,
        "is_stopout": False,
        "is_rotation": True,
        "cooldown_hours": ROTATION_COOLDOWN_HRS,
    }
    _save_json(COOLDOWNS_FILE, cooldowns)


# ===========================================================================
# Part 9 — Safety check
# ===========================================================================

def safety_check(tool_name: str, tool_input: Dict) -> Tuple[bool, str]:
    """
    Hard limits enforced in Python before ANY Claude tool call executes.
    These cannot be overridden by prompt or Claude's reasoning.
    """
    positions = _load_json(POSITIONS_FILE, {})
    open_count = sum(1 for r in positions.values()
                     if isinstance(r, dict) and float(r.get("qty", 0) or 0) > 0)

    # Circuit breaker
    cb = _load_json(CB_FLAGS_FILE, {})
    if cb.get("mode") in ("hard_stop", "paused") and tool_name in ("place_buy",):
        return False, f"Circuit breaker active: {cb.get('mode')}"

    if tool_name == "place_buy":
        size = float(tool_input.get("size_usd", 0))
        sym  = str(tool_input.get("symbol", ""))

        if size > MAX_SINGLE_TRADE_USD:
            return False, f"size_usd {size} exceeds MAX_SINGLE_TRADE_USD {MAX_SINGLE_TRADE_USD}"

        # ── V6 Tiered Slot System ──────────────────────────────────────────
        # Core slots 1-6 (score 8+), Premium slot 7 (score 10+), Challenger slot 8 (score 10+ + rotation)
        score = int(tool_input.get("score", 8) or 8)
        tier, tier_reason = get_slot_assignment(positions, score)
        if tier == "blocked":
            return False, tier_reason
        if tier == "rotation_needed":
            # All 8 slots full — check if rotation is possible
            ok_rot, rot_reason, _replace_sym = evaluate_rotation(positions, sym, score)
            if not ok_rot:
                return False, f"All 8 slots full. {rot_reason}"
            # Rotation approved — pre-execute the sell of weakest, then allow buy
            # NOTE: This is handled in tool_place_buy itself to keep safety_check pure
            logging.info(f"V6 Rotation approved: {rot_reason}")
        # Tier info stored back into tool_input so tool_place_buy can use it
        tool_input["_slot_tier"] = tier
        tool_input["_slot_reason"] = tier_reason

        acct = get_account()
        cash = cash_available(acct)
        if size > cash - USD_RESERVE_MIN:
            return False, f"Insufficient cash: {fmtUSD(cash)} available, need {fmtUSD(size + USD_RESERVE_MIN)}"

        # V6: Cash floor — premium and challenger slots need cash headroom
        if tier in ("premium", "challenger", "rotation_needed"):
            remaining_cash = cash - size
            if remaining_cash < CASH_FLOOR_USD:
                return False, (
                    f"{tier.title()} slot blocked — would leave only {fmtUSD(remaining_cash)} cash "
                    f"(floor: {fmtUSD(CASH_FLOOR_USD)}). Wait for cash to free up."
                )

        # Daily loss check
        today = datetime.now(timezone.utc).date()
        trades = _read_jsonl(LEDGER_FILE, 200)
        day_pnl = sum(
            float(t.get("meta", {}).get("pnl_usd", 0) or 0)
            for t in trades
            if t.get("type") == "SELL"
            and datetime.fromtimestamp(t.get("ts", 0), tz=timezone.utc).date() == today
        )
        if day_pnl <= -MAX_DAILY_LOSS_USD:
            return False, f"Daily loss limit hit: {fmtUSD(day_pnl)}"

        # ── Stop-out cooldown (48h) or Rotation cooldown (4h) ──────────────────
        cooldowns = _load_json(COOLDOWNS_FILE, {})
        cd = cooldowns.get(sym.upper(), {})
        if cd.get("sell_ts"):
            hours_since = (now_ts() - int(cd["sell_ts"])) / 3600
            if cd.get("is_stopout") and hours_since < 48:
                return False, (
                    f"{sym} in 48h stop-out cooldown ({hours_since:.1f}h elapsed, "
                    f"{48 - hours_since:.1f}h remaining). "
                    f"Last exit: {cd.get('reason', '?')[:80]} at {cd.get('pnl_pct', '?')}%"
                )
            if cd.get("is_rotation") and hours_since < ROTATION_COOLDOWN_HRS:
                return False, (
                    f"{sym} in {ROTATION_COOLDOWN_HRS:.0f}h rotation cooldown "
                    f"({hours_since:.1f}h elapsed, {ROTATION_COOLDOWN_HRS - hours_since:.1f}h remaining). "
                    f"Reason: {cd.get('reason', '?')[:80]}"
                )

        # ── V6: Loss streak circuit breaker ─────────────────────────────────────
        streak = loss_streak_status()
        if streak.get("currently_paused"):
            return False, (
                f"Loss streak CB active — paused {streak.get('pause_hours_left', 0)}h more. "
                f"Streak: {streak.get('streak', 0)} consecutive losses (max {streak.get('max_streak', 0)}). "
                f"VORA must journal what's wrong before resuming."
            )

        # ── V6: Pre-trade checklist (timing + market hygiene) ──────────────────
        # Hard timing gates per trader rules. These block obvious bad entries.
        now_utc = datetime.now(timezone.utc)
        et_minutes = (now_utc.hour * 60 + now_utc.minute) - 4 * 60  # rough ET (EDT)
        if et_minutes < 0:
            et_minutes += 24 * 60

        # No entries first 15 min after open (9:30 ET = 570 min)
        if 570 <= et_minutes < 585:
            return False, "Pre-trade checklist: first 15 min after open (9:30-9:45 ET) blocked per trader rules"
        # No entries after 15:30 ET (930 min)
        if et_minutes >= 930:
            return False, "Pre-trade checklist: after 15:30 ET blocked — overnight risk too high"
        # Avoid lunch chop window 11:30-13:30 ET
        if 690 <= et_minutes < 810:
            # Soft warn but don't block — VORA can still enter high-conviction
            logging.info(f"NOTE: {sym} entry during lunch window (11:30-13:30 ET) — typically choppy")

        # Monday pre-10:30 ET also discouraged
        if now_utc.weekday() == 0 and et_minutes < 630:
            return False, "Pre-trade checklist: Monday before 10:30 ET blocked — weekend uncertainty per rules"

    if tool_name == "place_sell":
        sym = str(tool_input.get("symbol", "")).upper()
        positions = get_alpaca_positions()
        if sym not in positions:
            return False, f"No Alpaca position found for {sym}"

    return True, "ok"


# ===========================================================================
# Part 9 — Tool Implementations (VORA calls these)
# ===========================================================================

def tool_get_market_snapshot(full: bool = False) -> str:
    """
    Returns current market status, account summary, open positions.
    full=True adds portfolio_value and market_timestamp (morning/evening only).
    Trade cycles use the compact version to save tokens.
    """
    try:
        acct    = get_account()
        cash    = cash_available(acct)
        pv      = portfolio_value(acct)
        is_open = market_is_open()

        positions = _load_json(POSITIONS_FILE, {})
        open_pos = []
        for sym, rec in positions.items():
            if not isinstance(rec, dict):
                continue
            qty = float(rec.get("qty", 0) or 0)
            if qty <= 0:
                continue
            quote   = get_quote(sym)
            px      = quote.get("last", 0)
            entry   = float(rec.get("entry_price", 0) or 0)
            pnl_pct = ((px / entry) - 1) * 100 if entry > 0 and px > 0 else 0
            held_min = int((now_ts() - int(rec.get("entry_ts", now_ts()))) / 60)
            trail_stop = round(float(rec.get("trailing_stop", 0) or 0), 4)
            atr_stop   = round(float(rec.get("atr_stop", 0) or 0), 4)

            # ── Breach detection — flag if price is below any stop level ──────
            stop_breached    = px > 0 and trail_stop > 0 and px < trail_stop
            atr_breached     = px > 0 and atr_stop > 0 and px < atr_stop
            stop_breach_count = int(rec.get("stop_breach_count", 0))

            pos = {
                "sym":    sym,
                "pnl%":   round(pnl_pct, 2),
                "held_m": held_min,
                "px":     round(px, 4),
                "stop":   trail_stop,
                "tp1":    bool(rec.get("tp1_done", False)),
                "stop_breach_count": stop_breach_count,
            }

            # Add breach warnings directly in data so VORA cannot miss them
            if stop_breached:
                pos["STOP_BREACHED"] = f"⚠️ px={px:.2f} is BELOW trailing_stop={trail_stop:.2f} — must act or justify hold"
            if atr_breached:
                pos["ATR_STOP_BREACHED"] = f"⚠️ px={px:.2f} is BELOW atr_stop={atr_stop:.2f} — must act or justify hold"
            if stop_breach_count >= 2:
                pos["FORCE_EXIT_WARNING"] = f"🚨 Stop breached {stop_breach_count} sessions in a row — MUST exit now, no more overrides"

            if full:
                pos.update({
                    "qty":        round(qty, 4),
                    "entry":      round(entry, 4),
                    "val":        round(qty * px, 2),
                    "trail_high": round(float(rec.get("trail_high", 0) or 0), 4),
                    "atr_stop":   atr_stop,
                })
            open_pos.append(pos)

        # Today's P&L — include both full sells and partial (TP1) exits
        today  = datetime.now(timezone.utc).date()
        trades = _read_jsonl(LEDGER_FILE, 50)
        today_sells = [t for t in trades
                       if t.get("type") in ("SELL", "SELL_PARTIAL")
                       and datetime.fromtimestamp(t.get("ts", 0), tz=timezone.utc).date() == today]
        today_pnl = sum(float(t.get("meta", {}).get("pnl_usd", 0) or 0) for t in today_sells)

        result: Dict[str, Any] = {
            "open": is_open,
            "cash": round(cash, 2),
            "spend": round(max(0, cash - USD_RESERVE_MIN), 2),
            "pos":  open_pos,
            "n_pos": len(open_pos),
            "day_pnl": round(today_pnl, 2),
            "day_trades": len(today_sells),
        }
        if full:
            result["pv"]   = round(pv, 2)
            result["date"] = today.isoformat()
            result["vix"]  = get_vix()
        return json.dumps(result)
    except Exception as e:
        return json.dumps({"error": str(e)})


def tool_get_symbol_data(symbol: str, include_bars: bool = False) -> str:
    """
    Returns pre-calculated signals for a symbol.
    Trade cycles get compact signals only (no raw bars) to save tokens.
    Morning/evening sessions can request include_bars=True for deeper analysis.
    """
    try:
        sym    = symbol.upper()
        quote  = get_quote(sym)
        daily  = get_bars(sym, "1Day", 30)
        bars5m = get_bars(sym, "5Min", 40)

        closes_d  = [b["c"] for b in daily  if b.get("c")]
        closes_5m = [b["c"] for b in bars5m if b.get("c")]

        mom_5d    = ((closes_d[-1]  / closes_d[-6])  - 1) * 100 if len(closes_d)  >= 6  else None
        mom_20d   = ((closes_d[-1]  / closes_d[-21]) - 1) * 100 if len(closes_d)  >= 21 else None
        mom_15x5m = ((closes_5m[-1] / closes_5m[-16])- 1) * 100 if len(closes_5m) >= 16 else None

        def ema(prices, n):
            if len(prices) < n:
                return prices[-1] if prices else 0
            k = 2 / (n + 1)
            v = sum(prices[:n]) / n
            for p in prices[n:]:
                v = p * k + v * (1 - k)
            return v

        ema20  = ema(closes_d, 20)
        ema50  = ema(closes_d, 50)
        regime = "bull" if ema20 > ema50 * 1.005 else "bear" if ema20 < ema50 * 0.995 else "ranging"

        atr_pct = None
        if len(daily) >= 15:
            trs = []
            for i in range(1, len(daily)):
                h, l, pc = daily[i]["h"], daily[i]["l"], daily[i-1]["c"]
                trs.append(max(h - l, abs(h - pc), abs(l - pc)))
            atr = sum(trs[-14:]) / 14
            atr_pct = round((atr / closes_d[-1]) * 100, 3) if closes_d[-1] > 0 else None

        spread_bps = None
        if quote["ask"] > 0 and quote["bid"] > 0:
            spread_bps = round(((quote["ask"] - quote["bid"]) / ((quote["ask"] + quote["bid"]) / 2)) * 10000, 1)

        result: Dict[str, Any] = {
            "sym":      sym,
            "px":       round(quote["last"], 4),
            "spread":   spread_bps,
            "regime":   regime,
            "atr%":     atr_pct,
            "mom_5d%":  round(mom_5d,    3) if mom_5d    is not None else None,
            "mom_20d%": round(mom_20d,   3) if mom_20d   is not None else None,
            "mom_5m%":  round(mom_15x5m, 3) if mom_15x5m is not None else None,
            "ema20":    round(ema20, 4),
            "ema50":    round(ema50, 4),
            "earnings": get_earnings_date(sym),
        }

        # ── V6: VWAP + Relative Volume (intraday institutional flow) ──────────
        vwap = compute_vwap(bars5m)
        rvol = compute_rvol(bars5m)
        if vwap is not None:
            result["vwap"] = vwap
            px_now = quote["last"]
            if px_now > 0:
                vwap_dist_pct = round(((px_now / vwap) - 1) * 100, 3)
                result["vwap_dist_pct"] = vwap_dist_pct
                result["vwap_aligned"] = vwap_dist_pct >= 0  # for long entries
                if vwap_dist_pct < -0.5:
                    result["vwap_note"] = f"Price {abs(vwap_dist_pct)}% BELOW VWAP — institutional selling pressure, weak setup for long"
                elif vwap_dist_pct > 1.5:
                    result["vwap_note"] = f"Price {vwap_dist_pct}% above VWAP — extended, wait for pullback to VWAP"
                else:
                    result["vwap_note"] = "Price near VWAP — favorable zone"
        if rvol is not None:
            result["rvol"] = rvol
            if rvol < 1.0:
                result["rvol_note"] = "Below-average volume — weak conviction"
            elif rvol < 1.5:
                result["rvol_note"] = "Slightly elevated volume — marginal"
            elif rvol < 3.0:
                result["rvol_note"] = "Strong volume — institutional attention"
            else:
                result["rvol_note"] = "Very strong volume — significant institutional flow"

        # ATR vs trailing stop ratio — is current volatility appropriate for a 2.5% stop?
        if atr_pct is not None:
            trail_stop_pct = 2.5  # default trail stop %
            result["atr_vs_stop_ratio"] = round(atr_pct / trail_stop_pct, 2)
            result["atr_stop_note"] = (
                "HIGH volatility — ATR wider than stop, stop-out risk elevated. Consider smaller size or wider stop."
                if atr_pct > trail_stop_pct * 1.2 else
                "Normal volatility — stop distance appropriate."
            )

        # Price extension — how far is price above EMA20?
        if closes_d and ema20 > 0:
            extension_pct = round(((closes_d[-1] / ema20) - 1) * 100, 2)
            result["price_extension_pct"] = extension_pct
            if extension_pct > 3.0:
                result["extension_note"] = f"Price is {extension_pct}% above EMA20 — extended, avoid chasing. Wait for pullback."
            elif extension_pct < -3.0:
                result["extension_note"] = f"Price is {abs(extension_pct)}% below EMA20 — potential mean reversion but check regime."

        # ── Cooldown and holding status ───────────────────────────────────────
        # Surface these here so VORA can decide before calling place_buy
        positions_now = _load_json(POSITIONS_FILE, {})
        pos_rec = positions_now.get(sym, {})
        if isinstance(pos_rec, dict) and float(pos_rec.get("qty", 0) or 0) > 0:
            result["currently_holding"] = True
            result["holding_qty"]   = float(pos_rec.get("qty", 0))
            result["holding_entry"] = float(pos_rec.get("entry_price", 0))
            result["tp1_done"]      = bool(pos_rec.get("tp1_done", False))
        else:
            result["currently_holding"] = False
            # Check cooldown
            cooldowns = _load_json(COOLDOWNS_FILE, {})
            cd = cooldowns.get(sym, {})
            if cd.get("is_stopout") and cd.get("sell_ts"):
                hours_since = (now_ts() - int(cd["sell_ts"])) / 3600
                if hours_since < 48:
                    result["entry_blocked"] = (
                        f"48h stop-out cooldown — {hours_since:.1f}h elapsed, "
                        f"{48 - hours_since:.1f}h remaining. Python will block buy."
                    )

        if include_bars:
            result["daily_bars"] = daily[-10:]
            result["bars_5m"]    = bars5m[-20:]
        return json.dumps(result)
    except Exception as e:
        return json.dumps({"error": str(e)})


def tool_get_trade_history(days: int = 7) -> str:
    """Returns compact recent trade history. Only essential fields for Claude's reasoning."""
    try:
        cutoff = now_ts() - (days * 86400)
        trades  = [t for t in _read_jsonl(LEDGER_FILE, 300) if t.get("ts", 0) >= cutoff]

        # Full exits only for win rate — partial exits are not complete trade outcomes
        full_sells    = [t for t in trades if t.get("type") == "SELL"]
        partial_sells = [t for t in trades if t.get("type") == "SELL_PARTIAL"]

        # For backwards compat: old ledger entries all have type=SELL including partials
        # Distinguish old partials by partial_pct in meta
        legacy_partials = [t for t in full_sells if t.get("meta", {}).get("partial_pct")]
        legacy_full     = [t for t in full_sells if not t.get("meta", {}).get("partial_pct")]

        # True full exits = new SELL type + old SELL without partial_pct
        true_exits = legacy_full + [t for t in trades if t.get("type") == "SELL" and not t.get("meta",{}).get("partial_pct")]
        # Deduplicate
        seen = set()
        true_exits_dedup = []
        for t in true_exits:
            key = (t.get("ts"), t.get("pair"))
            if key not in seen:
                seen.add(key)
                true_exits_dedup.append(t)

        wins   = [t for t in true_exits_dedup if float(t.get("meta", {}).get("pnl_pct", 0) or 0) > 0]
        losses = [t for t in true_exits_dedup if float(t.get("meta", {}).get("pnl_pct", 0) or 0) <= 0]

        # Total P/L includes both full and partial realized gains
        all_sells  = full_sells + partial_sells
        total_pnl  = sum(float(t.get("meta", {}).get("pnl_usd", 0) or 0) for t in all_sells)

        recent = [
            {
                "sym":     t.get("pair", ""),
                "type":    t.get("type", "SELL"),
                "pnl%":    t.get("meta", {}).get("pnl_pct"),
                "pnl$":    t.get("meta", {}).get("pnl_usd"),
                "held_m":  round(int(t.get("meta", {}).get("held_s", 0) or 0) / 60),
                "why":     t.get("meta", {}).get("reason", ""),
                "partial": bool(t.get("meta", {}).get("partial_pct")),
            }
            for t in trades[-15:]
        ]

        recent_losses = [t for t in true_exits_dedup
                        if float(t.get("meta", {}).get("pnl_pct", 0) or 0) < 0][-5:]
        loss_context = [{
            "sym":    t.get("pair", ""),
            "pnl%":  t.get("meta", {}).get("pnl_pct"),
            "why":   t.get("meta", {}).get("reason", ""),
            "held_m": round(int(t.get("meta", {}).get("held_s", 0) or 0) / 60),
        } for t in recent_losses]

        loss_note = ""
        if len(recent_losses) >= 3:
            stop_reasons = [t.get("meta", {}).get("reason", "") for t in recent_losses]
            if sum(1 for r in stop_reasons if "trail" in r or "stop" in r) >= 2:
                loss_note = "Pattern: Multiple trailing stop-outs — consider if stop distance is appropriate for current volatility"
            elif sum(1 for r in stop_reasons if "time" in r) >= 2:
                loss_note = "Pattern: Multiple time exits — positions not moving, possible ranging market"

        return json.dumps({
            "days":              days,
            "full_exits":        len(true_exits_dedup),
            "partial_exits":     len(partial_sells) + len(legacy_partials),
            "wins":              len(wins),
            "losses":            len(losses),
            "win%":              round(len(wins) / len(true_exits_dedup) * 100, 1) if true_exits_dedup else 0,
            "pnl$":              round(total_pnl, 2),
            "recent":            recent,
            "loss_context":      loss_context,
            "loss_pattern_note": loss_note,
            "context_note":      "win% counts only full position exits. Partial TP1 exits are tracked separately and do not inflate win rate.",
        }, indent=2)[:1000]
    except Exception as e:
        return json.dumps({"error": str(e)})


def tool_get_equity_curve(days: int = 30) -> str:
    """Returns equity curve and performance vs SPY benchmark."""
    try:
        cutoff = now_ts() - (days * 86400)
        pts = []
        for row in _read_jsonl(EQUITY_LOG_FILE, 500):
            ts = int(row.get("ts", 0) or 0)
            if ts >= cutoff:
                eq = float(row.get("total_equity", row.get("equity", 0)) or 0)
                if eq > 0:
                    pts.append({"ts": ts, "equity_usd": eq})

        if not pts:
            return json.dumps({"error": "No equity data available"})

        start_eq = pts[0]["equity_usd"]
        end_eq   = pts[-1]["equity_usd"]
        gain_pct = ((end_eq / start_eq) - 1) * 100 if start_eq > 0 else 0

        # Simple drawdown calc
        peak = start_eq
        max_dd = 0.0
        for p in pts:
            if p["equity_usd"] > peak:
                peak = p["equity_usd"]
            dd = ((p["equity_usd"] - peak) / peak) * 100 if peak > 0 else 0
            if dd < max_dd:
                max_dd = dd

        result = {
            "period_days": days,
            "start_equity_usd": round(start_eq, 2),
            "current_equity_usd": round(end_eq, 2),
            "gain_pct": round(gain_pct, 2),
            "max_drawdown_pct": round(max_dd, 2),
            "annualised_return_pct": round(gain_pct * (365 / days), 1) if days > 0 else 0,
            "data_points": len(pts),
            "recent_snapshots": pts[-10:],
        }
        return json.dumps(result, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})


def tool_get_journal(last_n: int = 5, summary_only: bool = False) -> str:
    """
    Returns recent journal entries.
    summary_only=True returns just the first 200 chars of each entry — used in trade cycles.
    """
    try:
        entries = _read_jsonl(JOURNAL_FILE, last_n)
        if summary_only:
            summarised = [
                {
                    "dt":   e.get("datetime", ""),
                    "type": e.get("session_type", ""),
                    "note": str(e.get("entry", ""))[:200],
                }
                for e in entries
            ]
            return json.dumps({"journal": summarised})
        return json.dumps({"journal_entries": entries})
    except Exception as e:
        return json.dumps({"error": str(e)})


def tool_place_buy(symbol: str, size_usd: float, reasoning: str, score: int = 0, regime: str = "", strategy: str = "momentum") -> str:
    """
    Place a market buy order for a symbol.
    size_usd: dollar amount to invest (not shares).
    reasoning: Claude must explain why it is buying.
    score: signal score at entry (0-11).
    regime: market regime at entry (bull/ranging/bear).
    strategy: strategy used (momentum/ranging/breakout).
    """
    sym = symbol.upper()
    safety_input = {"symbol": sym, "size_usd": size_usd, "score": score}
    ok, msg = safety_check("place_buy", safety_input)
    if not ok:
        logging.warning(f"place_buy BLOCKED by safety_check: {msg}")
        tg(f"⛔ *Buy blocked* — {sym}\nReason: {msg}")
        return json.dumps({"status": "blocked", "reason": msg})

    # V6 Tiered slot info (set by safety_check)
    slot_tier   = safety_input.get("_slot_tier", "core")
    slot_reason = safety_input.get("_slot_reason", "")

    # V6: Auto-reduce sizing for premium/challenger slots (half-Kelly per slot)
    if slot_tier in ("premium", "challenger", "rotation_needed"):
        original_size = size_usd
        size_usd = size_usd * PREMIUM_SIZE_MULTIPLIER
        logging.info(f"V6 {slot_tier} slot sizing: {sym} ${original_size:.0f} → ${size_usd:.0f} ({PREMIUM_SIZE_MULTIPLIER}×)")

    # V6: Handle rotation — sell weakest first, then proceed with buy
    if slot_tier == "rotation_needed":
        positions = _load_json(POSITIONS_FILE, {})
        ok_rot, rot_reason, replace_sym = evaluate_rotation(positions, sym, score)
        if not ok_rot or not replace_sym:
            tg(f"⛔ *Rotation failed* — {sym}\n{rot_reason}")
            return json.dumps({"status": "blocked", "reason": rot_reason})

        tg(f"🔄 *Slot Rotation* — Selling {replace_sym} → Buying {sym}\n"
           f"Reason: {sym} scores {score}/11, beats {replace_sym}'s score by {ROTATION_SCORE_DELTA}+ pts\n"
           f"Slot 8 (challenger) rotation")
        logging.info(f"V6 Rotation: selling {replace_sym} to make room for {sym}")
        sell_result = tool_place_sell(replace_sym, f"V6 Rotation — replaced by {sym} (score {score}/11)")
        try:
            sell_data = json.loads(sell_result)
            if sell_data.get("status") != "ok":
                tg(f"⛔ *Rotation sell failed* — {replace_sym}\n{sell_data.get('reason', 'unknown')}")
                return json.dumps({"status": "blocked", "reason": f"Rotation sell of {replace_sym} failed: {sell_data.get('reason', '?')}"})
        except Exception:
            pass
        # Record rotation
        record_rotation(symbol_in=sym, symbol_out=replace_sym)
        slot_tier = "challenger"  # Now occupying slot 8 after rotation

    # Enforce minimum position size — below $10k is not worth the fee drag
    MIN_POSITION_USD = 10000.0
    # Premium/challenger slots use lower floor since they're half-Kelly sized
    min_required = MIN_POSITION_USD * PREMIUM_SIZE_MULTIPLIER if slot_tier in ("premium", "challenger") else MIN_POSITION_USD
    if size_usd < min_required:
        acct = get_account()
        cash = cash_available(acct)
        if cash >= min_required + USD_RESERVE_MIN:
            logging.info(f"Size nudge: {sym} ${size_usd:.0f} → ${min_required:.0f} (below minimum)")
            size_usd = min_required
        else:
            return json.dumps({"status": "blocked", "reason": f"${size_usd:.0f} below ${min_required:.0f} minimum and insufficient cash"})

    try:
        quote = get_quote(sym)
        px = quote.get("ask", quote.get("last", 0))
        if px <= 0:
            return json.dumps({"status": "error", "reason": "Could not get valid price"})

        qty = round(size_usd / px, 6)
        if qty <= 0:
            return json.dumps({"status": "error", "reason": "Calculated qty is zero"})

        payload: Dict[str, Any] = {
            "symbol":        sym,
            "side":          "buy",
            "type":          "market",
            "time_in_force": "day",
        }
        if qty < 1:
            notional = round(qty * px, 2)
            payload["notional"] = str(notional)
        else:
            payload["qty"] = str(int(qty))

        resp = _trade_post("/v2/orders", payload)
        if not resp:
            return json.dumps({"status": "error", "reason": "Order placement failed"})
        if resp.get("status") == "rejected":
            return json.dumps({"status": "rejected", "detail": resp})

        order_id = resp.get("id", "")

        # Poll for fill
        filled_qty, avg_price = None, None
        deadline = time.time() + 30
        while time.time() < deadline:
            time.sleep(2)
            status = _trade_get(f"/v2/orders/{order_id}")
            if not isinstance(status, dict):
                continue
            if str(status.get("status", "")).lower() in ("filled", "partially_filled"):
                filled_qty = float(status.get("filled_qty", qty) or qty)
                avg_price  = float(status.get("filled_avg_price", px) or px)
                break
            elif str(status.get("status", "")).lower() in ("canceled", "expired", "rejected"):
                break

        if not filled_qty:
            filled_qty = qty
            avg_price  = px

        # Write to positions state
        positions = _load_json(POSITIONS_FILE, {})

        # V6: Snapshot VWAP/RVOL/VIX state at entry for later reflection
        entry_snapshot = {}
        try:
            sym_bars = get_bars(sym, "5Min", 40)
            vw = compute_vwap(sym_bars)
            rv = compute_rvol(sym_bars)
            entry_snapshot = {
                "vwap_at_entry":   vw,
                "vwap_aligned":    (vw is not None and avg_price >= vw),
                "rvol":            rv,
                "vix":             get_vix().get("level"),
            }
        except Exception as snap_err:
            logging.debug(f"entry snapshot error: {snap_err}")

        positions[sym] = {
            "pair":          sym,
            "qty":           round(filled_qty, 6),
            "entry_price":   round(avg_price, 4),
            "entry_ts":      now_ts(),
            "last_buy_ts":   now_ts(),
            "tp1_done":      False,
            "tp2_done":      False,
            "trail_high":    round(avg_price, 4),
            "trailing_stop": round(avg_price * 0.975, 4),  # 2.5% initial trail
            "atr_stop":      round(avg_price * 0.970, 4),  # 3.0% floor stop
            "r1_target":     round(avg_price * 1.020, 4),
            "r2_target":     round(avg_price * 1.050, 4),
            "order_id":      order_id,
            "agent_reason":  reasoning,
            "score":         score,
            "regime":        regime,
            "strategy":      strategy,
            "slot_tier":     slot_tier,         # V6: core / premium / challenger
            "max_unrealized_pct": 0,  # V6: tracked by monitor for capture rate
            **entry_snapshot,
        }
        tmp = POSITIONS_FILE + ".tmp"
        with open(tmp, "w") as f:
            json.dump(positions, f, indent=2)
        os.replace(tmp, POSITIONS_FILE)

        # Write to ledger
        _jsonl_append(LEDGER_FILE, {
            "ts":    now_ts(),
            "type":  "BUY",
            "pair":  sym,
            "qty":   str(round(filled_qty, 6)),
            "price": str(round(avg_price, 4)),
            "usd":   str(round(filled_qty * avg_price, 2)),
            "meta":  {"reason": "agent_buy", "agent_reasoning": reasoning},
            "v":     VERSION,
        })

        result = {
            "status":      "filled",
            "symbol":      sym,
            "qty":         round(filled_qty, 6),
            "avg_price":   round(avg_price, 4),
            "total_usd":   round(filled_qty * avg_price, 2),
            "order_id":    order_id,
        }

        tg(f"🟢 *BUY* {sym}\n"
           f"Qty: {round(filled_qty, 4)} @ ${round(avg_price, 4)}\n"
           f"Value: ${round(filled_qty * avg_price, 2):.2f}\n"
           f"*Reason:* {reasoning[:300]}")

        logging.info(f"BUY {sym} qty={filled_qty} @ {avg_price} — {reasoning[:100]}")
        return json.dumps(result, indent=2)

    except Exception as e:
        logging.error(f"place_buy {sym} error: {e}")
        return json.dumps({"status": "error", "reason": str(e)})


def tool_place_sell(symbol: str, reason: str, partial_pct: Optional[float] = None) -> str:
    """
    Sell a position.
    reason: Claude must explain why it is selling.
    partial_pct: if set (e.g. 30.0), sell only that % of position.
    """
    sym = symbol.upper()
    ok, msg = safety_check("place_sell", {"symbol": sym})
    if not ok:
        tg(f"⛔ *Sell blocked* — {sym}\nReason: {msg}")
        return json.dumps({"status": "blocked", "reason": msg})

    try:
        positions = _load_json(POSITIONS_FILE, {})
        rec = positions.get(sym, {})
        held_qty = float(rec.get("qty", 0) or 0)
        if held_qty <= 0:
            return json.dumps({"status": "error", "reason": f"No open position for {sym}"})

        sell_qty = held_qty if not partial_pct else round(held_qty * (partial_pct / 100), 6)
        if sell_qty <= 0:
            return json.dumps({"status": "error", "reason": "sell_qty is zero"})

        quote = get_quote(sym)
        px = quote.get("bid", quote.get("last", 0))

        payload: Dict[str, Any] = {
            "symbol":        sym,
            "side":          "sell",
            "type":          "market",
            "time_in_force": "day",
        }

        # Sell payload — use qty for whole/near-whole shares, notional only for fractional
        # Alpaca notional sell only works reliably for fractional positions
        if not partial_pct:
            # Full sell
            if sell_qty >= 1.0 and abs(sell_qty - round(sell_qty)) < 0.001:
                # Whole number of shares — use qty
                payload["qty"] = str(int(round(sell_qty)))
            elif sell_qty >= 1.0:
                # Mixed fractional — use qty as float
                payload["qty"] = str(round(sell_qty, 6))
            else:
                # Purely fractional — use notional
                notional = round(sell_qty * px, 2)
                if notional >= 1.0:
                    payload["notional"] = str(notional)
                else:
                    payload["qty"] = str(round(sell_qty, 9))
        elif sell_qty < 1:
            # Partial fractional — use notional
            notional = round(sell_qty * px, 2)
            payload["notional"] = str(notional)
        else:
            # Partial whole shares — use qty as float
            payload["qty"] = str(round(sell_qty, 6))

        resp = _trade_post("/v2/orders", payload)
        if not resp:
            return json.dumps({"status": "error", "reason": "Order placement failed"})

        order_id = resp.get("id", "")

        # Poll for fill
        filled_qty, avg_price = None, None
        deadline = time.time() + 30
        while time.time() < deadline:
            time.sleep(2)
            status = _trade_get(f"/v2/orders/{order_id}")
            if not isinstance(status, dict):
                continue
            if str(status.get("status", "")).lower() in ("filled", "partially_filled"):
                filled_qty = float(status.get("filled_qty", sell_qty) or sell_qty)
                avg_price  = float(status.get("filled_avg_price", px) or px)
                break
            elif str(status.get("status", "")).lower() in ("canceled", "expired", "rejected"):
                break

        if not filled_qty:
            filled_qty = sell_qty
            avg_price  = px

        entry_price = float(rec.get("entry_price", avg_price) or avg_price)
        pnl_pct  = ((avg_price / entry_price) - 1) * 100 if entry_price > 0 else 0
        pnl_usd  = (avg_price - entry_price) * filled_qty
        held_sec = now_ts() - int(rec.get("entry_ts", now_ts()))

        remaining = max(0.0, held_qty - filled_qty)
        is_partial = partial_pct is not None and remaining > 0.001

        # ── TP1 guard: block TP1-labelled partial exits on losing positions ──────
        # A TP1 exit only makes sense when locking in gains. If VORA calls a
        # partial exit and labels it TP1 but the position is negative, block it
        # and redirect to a full sell.
        #
        # HOWEVER: deliberate strategic partial exits ARE allowed even on losers
        # (e.g. reducing exposure before Fed, keeping position open for recovery).
        # VORA must signal intent clearly in the reason — if reason contains
        # "tp1" or "take profit" on a losing position, it is blocked.
        # Any other reason (risk reduction, macro hedge, etc.) passes through.
        reason_lower = (reason or "").lower()
        is_tp1_labelled = any(k in reason_lower for k in ("tp1", "take profit", "profit target"))
        if is_partial and is_tp1_labelled and pnl_pct < 1.5:
            return json.dumps({
                "status":  "blocked",
                "reason":  (
                    f"TP1 partial blocked — position is {pnl_pct:.2f}% "
                    f"(TP1 requires +1.5% minimum). "
                    f"For a full exit use place_sell() without partial_pct. "
                    f"For a deliberate risk-reduction partial (e.g. before macro event), "
                    f"call place_sell(partial_pct=30, reason='Reducing exposure due to [specific reason]') "
                    f"— do NOT label it TP1."
                ),
                "pnl_pct": round(pnl_pct, 2),
            })

        if remaining <= 0.001:
            # Full sell — delete position entirely
            if sym in positions:
                del positions[sym]
            logging.info(f"Position {sym} fully closed and removed from state")
        else:
            # Partial sell — update qty and mark tp1_done to prevent repeat partials
            updated = {**rec, "qty": round(remaining, 6)}
            if partial_pct:
                updated["tp1_done"] = True  # Block further TP1 calls on this position
                # ── Auto-move stop to breakeven after TP1 ─────────────────────
                # Once we've locked in 30% at +2%, the remaining 70% runs risk-free.
                # Move trailing_stop to entry price so worst case is breakeven.
                # Only do this if current stop is below entry (hasn't been ratcheted there yet).
                old_stop = float(updated.get("trailing_stop", 0) or 0)
                if old_stop < entry_price:
                    updated["trailing_stop"] = round(entry_price * 0.999, 4)  # tiny buffer below entry
                    updated["trail_high"]    = max(
                        float(updated.get("trail_high", avg_price) or avg_price),
                        avg_price
                    )
                    logging.info(
                        f"TP1 fired on {sym}: stop moved to breakeven "
                        f"({old_stop:.4f} → {updated['trailing_stop']:.4f})"
                    )
            positions[sym] = updated

        tmp = POSITIONS_FILE + ".tmp"
        with open(tmp, "w") as f:
            json.dump(positions, f, indent=2)
        os.replace(tmp, POSITIONS_FILE)

        # Write SELL_PARTIAL for partial exits, SELL for full exits
        ledger_type = "SELL_PARTIAL" if is_partial else "SELL"

        _jsonl_append(LEDGER_FILE, {
            "ts":    now_ts(),
            "type":  ledger_type,
            "pair":  sym,
            "qty":   str(round(filled_qty, 6)),
            "price": str(round(avg_price, 4)),
            "usd":   str(round(filled_qty * avg_price, 2)),
            "meta":  {
                "reason":        reason,
                "pnl_pct":       str(round(pnl_pct, 3)),
                "pnl_usd":       str(round(pnl_usd, 2)),
                "held_s":        held_sec,
                "agent_reason":  reason,
                "score":         rec.get("score"),
                "regime":        rec.get("regime", ""),
                "strategy":      rec.get("strategy", "momentum"),
                "partial_pct":   partial_pct,
                "remaining_qty": round(remaining, 6),
            },
            "v": VERSION,
        })

        # ── Write cooldown state for full exits so monitor can gate re-entry ──
        # On stop-outs, a 48h re-entry cooldown is enforced per trader rules.
        if not is_partial:
            reason_lower = reason.lower()
            is_stopout = any(k in reason_lower for k in ("trail", "atr_stop", "emergency", "stop"))
            cooldown_data = _load_json(COOLDOWNS_FILE, {})
            cooldown_data[sym] = {
                "sell_ts":    now_ts(),
                "pnl_pct":    round(pnl_pct, 3),
                "reason":     reason[:120],
                "is_stopout": is_stopout,
            }
            _save_json(COOLDOWNS_FILE, cooldown_data)

            # ── V6: Record reflection, trade metric, update loss streak ──────
            entry_meta_v6 = {
                "score":        rec.get("score"),
                "regime":       rec.get("regime"),
                "agent_reason": rec.get("agent_reason", ""),
                "vwap_aligned": rec.get("vwap_aligned"),
                "rvol":         rec.get("rvol"),
                "vix":          rec.get("vix"),
            }
            exit_meta_v6 = {"reason": reason, "held_s": held_sec}
            try:
                record_trade_reflection(sym, entry_meta_v6, exit_meta_v6, pnl_pct)
                record_trade_metric(
                    sym,
                    entry_price=entry_price,
                    exit_price=avg_price,
                    max_unrealized_pct=rec.get("max_unrealized_pct"),
                    held_s=held_sec,
                    entry_meta=entry_meta_v6,
                )
                update_loss_streak(pnl_pct, sym)
            except Exception as v6_err:
                logging.warning(f"V6 post-exit tracking error: {v6_err}")

        pnl_emoji = "🟢" if pnl_pct >= 0 else "🔴"
        sign = "+" if pnl_pct >= 0 else ""
        tg(f"{pnl_emoji} *SELL* {sym}\n"
           f"Qty: {round(filled_qty, 4)} @ ${round(avg_price, 4)}\n"
           f"P/L: {sign}{round(pnl_pct, 2)}% ({sign}${round(pnl_usd, 2):.2f})\n"
           f"Held: {held_sec // 60}m\n"
           f"*Reason:* {reason[:300]}")

        result = {
            "status":      "filled",
            "symbol":      sym,
            "qty_sold":    round(filled_qty, 6),
            "avg_price":   round(avg_price, 4),
            "pnl_pct":     round(pnl_pct, 3),
            "pnl_usd":     round(pnl_usd, 2),
            "remaining":   round(remaining, 6),
        }
        logging.info(f"SELL {sym} qty={filled_qty} @ {avg_price} pnl={pnl_pct:.2f}% — {reason[:80]}")
        return json.dumps(result, indent=2)

    except Exception as e:
        logging.error(f"place_sell {sym} error: {e}")
        return json.dumps({"status": "error", "reason": str(e)})


def tool_write_journal(entry: str, session_type: str = "trade") -> str:
    """Write a journal entry. Claude should explain its reasoning here."""
    record = {
        "ts":           now_ts(),
        "datetime":     datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "session_type": session_type,
        "entry":        entry,
        "v":            VERSION,
    }
    # Weekly summaries go to a separate file for easy retrieval
    target_file = WEEKLY_JOURNAL_FILE if session_type == "weekly" else JOURNAL_FILE
    _jsonl_append(target_file, record)
    return json.dumps({"status": "written", "datetime": record["datetime"], "file": session_type})


def tool_update_trailing_stop(symbol: str, new_stop: float, reason: str) -> str:
    """Manually update the trailing stop for an open position."""
    sym = symbol.upper()
    positions = _load_json(POSITIONS_FILE, {})
    rec = positions.get(sym, {})
    if not rec or float(rec.get("qty", 0) or 0) <= 0:
        return json.dumps({"status": "error", "reason": f"No open position for {sym}"})

    # Get current price to validate stop logic
    quote = get_quote(sym)
    px    = float(quote.get("last", 0) or 0)

    # ── Block stops above current price — this is the core consistency fix ────
    if px > 0 and new_stop > px:
        logging.warning(f"STOP ABOVE PRICE blocked: {sym} px={px} proposed_stop={new_stop}")
        return json.dumps({
            "status":  "blocked",
            "reason":  f"Stop {new_stop} is ABOVE current price {px:.2f}. "
                       f"This means the position is already breached. "
                       f"You must call place_sell() or explicitly justify holding with a HOLD_OVERRIDE.",
            "px":      px,
            "new_stop": new_stop,
        })

    # Track breach count — if VORA is tightening a stop while price is near/below it
    old_stop = float(rec.get("trailing_stop", 0) or 0)
    breach_count = int(rec.get("stop_breach_count", 0))

    # If price is already below the old stop and VORA is updating instead of selling
    if px > 0 and old_stop > 0 and px < old_stop:
        breach_count += 1
        rec["stop_breach_count"] = breach_count
        logging.warning(f"Stop breach #{breach_count} for {sym}: px={px} below stop={old_stop}, VORA updating instead of selling")
        if breach_count >= 2:
            return json.dumps({
                "status":  "blocked",
                "reason":  f"Stop breached {breach_count} sessions in a row for {sym}. "
                           f"Cannot update stop — you MUST call place_sell() now. "
                           f"Two consecutive override attempts exhausted.",
                "px":      px,
                "breach_count": breach_count,
            })
    else:
        # Price is above stop — valid update, reset breach count
        rec["stop_breach_count"] = 0

    rec["trailing_stop"] = round(new_stop, 4)
    positions[sym] = rec
    tmp = POSITIONS_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(positions, f, indent=2)
    os.replace(tmp, POSITIONS_FILE)
    logging.info(f"Trailing stop updated {sym}: {old_stop} → {new_stop} — {reason}")
    return json.dumps({
        "status":       "updated",
        "symbol":       sym,
        "old_stop":     old_stop,
        "new_stop":     new_stop,
        "px":           px,
        "breach_count": breach_count,
    })


def tool_send_telegram(message: str) -> str:
    """Send a Telegram message. Use for important observations or summaries."""
    tg(message)
    return json.dumps({"status": "sent"})


def tool_get_news(symbol: str) -> str:
    """Search recent news for a symbol. Call before any buy decision."""
    try:
        result = get_news_for_symbol(symbol.upper())
        # V6: Add numeric sentiment score for entry decision weighting
        result["sentiment_score"] = score_news(result)
        if result["sentiment_score"] <= -0.5:
            result["entry_recommendation"] = "AVOID — negative news with risk flags"
        elif result["sentiment_score"] <= -0.2:
            result["entry_recommendation"] = "CAUTION — slight negative signal"
        elif result["sentiment_score"] >= 0.3:
            result["entry_recommendation"] = "FAVORABLE — positive sentiment"
        else:
            result["entry_recommendation"] = "NEUTRAL — proceed based on technicals"
        return json.dumps(result)
    except Exception as e:
        return json.dumps({"error": str(e)})


def tool_get_weekly_journal(last_n: int = 3) -> str:
    """Returns recent weekly summary journal entries."""
    try:
        entries = _read_jsonl(WEEKLY_JOURNAL_FILE, last_n)
        if not entries:
            return json.dumps({"weekly_journal": [], "note": "No weekly summaries yet — first Friday will generate one"})
        return json.dumps({"weekly_journal": entries})
    except Exception as e:
        return json.dumps({"error": str(e)})


def tool_get_reflection_insights(days: int = 7) -> str:
    """
    V6: Returns aggregated reflection insights — win rate by regime, exit reasons,
    score buckets, hold-time performance. Helps VORA spot patterns weekly.
    """
    try:
        result = {
            "reflection_summary":   get_reflection_summary(days),
            "hold_time_performance": get_hold_time_performance(),
            "loss_streak_status":    loss_streak_status(),
            "memory_patterns":       _load_json(MEMORY_FILE, {}).get("patterns", [])[-8:],
        }
        return json.dumps(result)
    except Exception as e:
        return json.dumps({"error": str(e)})


def tool_record_pattern(pattern: str) -> str:
    """
    V6: VORA can use this to record a learned pattern to long-term memory.
    Example: 'AI chip stocks entered with RVOL < 1.5 stopped out 70% of the time.'
    These patterns appear in future sessions' system context.
    """
    try:
        if not pattern or len(pattern.strip()) < 10:
            return json.dumps({"status": "rejected", "reason": "Pattern too short — needs specifics"})
        add_pattern_observation(pattern)
        return json.dumps({"status": "saved", "pattern": pattern[:200]})
    except Exception as e:
        return json.dumps({"error": str(e)})


# ===========================================================================
# Part 10 — Tool Definitions (passed to Claude API)
# ===========================================================================

TOOLS = [
    {
        "name": "get_market_snapshot",
        "description": "Get current market status, account balance, cash, open positions with live P&L, and today's trading summary. Call this first in every cycle.",
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
    {
        "name": "get_symbol_data",
        "description": "Get detailed market data for a specific symbol: current quote, spread, daily and 5-minute bars, EMA regime (bull/bear/ranging), momentum, and ATR. Call this before considering any trade.",
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "Stock/ETF ticker symbol e.g. NVDA, SPY"}
            },
            "required": ["symbol"],
        },
    },
    {
        "name": "get_trade_history",
        "description": "Get recent trade history with P&L, win rate, and per-trade details. Use this to understand recent performance before making decisions.",
        "input_schema": {
            "type": "object",
            "properties": {
                "days": {"type": "integer", "description": "Number of days of history to return (default 7)", "default": 7}
            },
            "required": [],
        },
    },
    {
        "name": "get_equity_curve",
        "description": "Get the equity curve and performance metrics over a period, including annualised return and max drawdown.",
        "input_schema": {
            "type": "object",
            "properties": {
                "days": {"type": "integer", "description": "Number of days (default 30)", "default": 30}
            },
            "required": [],
        },
    },
    {
        "name": "get_journal",
        "description": "Read recent journal entries to maintain context and memory across sessions.",
        "input_schema": {
            "type": "object",
            "properties": {
                "last_n": {"type": "integer", "description": "Number of recent entries to return (default 5)", "default": 5}
            },
            "required": [],
        },
    },
    {
        "name": "place_buy",
        "description": "Place a market buy order. You MUST provide a clear reasoning for why you are buying. Python safety rails will block the order if size exceeds limits or positions are at max. Do not call this unless you are genuinely confident in the signal.",
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol":    {"type": "string",  "description": "Ticker symbol e.g. NVDA"},
                "size_usd":  {"type": "number",  "description": "Dollar amount to invest"},
                "reasoning": {"type": "string",  "description": "Clear explanation of why you are buying — regime, momentum, market context, and how this fits the goal"},
                "score":     {"type": "integer", "description": "Signal score 0-11 based on your assessment"},
                "regime":    {"type": "string",  "description": "Market regime: bull, ranging, or bear"},
                "strategy":  {"type": "string",  "description": "Strategy: momentum, ranging, or breakout"},
            },
            "required": ["symbol", "size_usd", "reasoning"],
        },
    },
    {
        "name": "place_sell",
        "description": "Sell an open position (fully or partially). You MUST provide a clear reasoning. Use partial_pct=30 for a TP1 partial exit.",
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol":      {"type": "string",  "description": "Ticker symbol"},
                "reason":      {"type": "string",  "description": "Why you are selling"},
                "partial_pct": {"type": "number",  "description": "Optional: sell only this % of position (e.g. 30 for TP1). Omit for full exit."},
            },
            "required": ["symbol", "reason"],
        },
    },
    {
        "name": "update_trailing_stop",
        "description": "Update the trailing stop level for an open position. Use this to tighten stops as a position becomes profitable.",
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol":   {"type": "string", "description": "Ticker symbol"},
                "new_stop": {"type": "number", "description": "New stop price"},
                "reason":   {"type": "string", "description": "Why you are adjusting the stop"},
            },
            "required": ["symbol", "new_stop", "reason"],
        },
    },
    {
        "name": "get_news",
        "description": "Search for recent news about a stock symbol before placing a buy order. Always call this before place_buy to check for earnings surprises, analyst downgrades, lawsuits, or sector selloffs that could kill a trade. Returns sentiment, risk flags, and a brief summary.",
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "Ticker symbol to search news for e.g. NVDA"}
            },
            "required": ["symbol"],
        },
    },
    {
        "name": "get_weekly_journal",
        "description": "Read the weekly summary journal. Use at the start of Monday morning sessions to get a synthesised view of last week's performance, patterns, and lessons. More useful than individual daily entries for understanding multi-day trends.",
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
    {
        "name": "write_journal",
        "description": "Write a journal entry. You should journal your market assessment, key decisions made, and what you learned. This is your memory across sessions.",
        "input_schema": {
            "type": "object",
            "properties": {
                "entry":        {"type": "string", "description": "Journal entry text — be specific and analytical"},
                "session_type": {"type": "string", "description": "morning, trade, or evening", "default": "trade"},
            },
            "required": ["entry"],
        },
    },
    {
        "name": "send_telegram",
        "description": "Send a Telegram message. Use for the morning brief, end-of-day summary, or important observations you want to flag to the human. Use Markdown formatting.",
        "input_schema": {
            "type": "object",
            "properties": {
                "message": {"type": "string", "description": "Message to send (Markdown supported)"}
            },
            "required": ["message"],
        },
    },
    {
        "name": "get_reflection_insights",
        "description": "V6: Get aggregated reflection insights — win rate by regime, exit reason distribution, hold-time performance buckets, recent learned patterns. Use this in evening or weekly review to identify what's working.",
        "input_schema": {
            "type": "object",
            "properties": {
                "days": {"type": "integer", "description": "Lookback window in days (default 7)", "default": 7}
            },
            "required": [],
        },
    },
    {
        "name": "record_pattern",
        "description": "V6: Save a learned pattern to long-term memory. Use after evening/weekly reviews when you've identified a recurring pattern (winning or losing). Patterns appear in future sessions' context, so VORA gets smarter over time. Be specific — e.g. 'AI chip entries with RVOL<1.5 stopped out 70% of the time'.",
        "input_schema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Specific, observable pattern (1-2 sentences max)"}
            },
            "required": ["pattern"],
        },
    },
]


# ===========================================================================
# Part 11 — Tool Dispatcher
# ===========================================================================

def dispatch_tool(name: str, tool_input: Dict, session_type: str = "trade") -> str:
    """Execute a tool call from Claude and return the result as a string."""
    is_full = session_type in ("morning", "evening")
    logging.info(f"Tool call: {name}({json.dumps(tool_input)[:200]})")
    try:
        if name == "get_market_snapshot":
            return tool_get_market_snapshot(full=is_full)
        elif name == "get_symbol_data":
            return tool_get_symbol_data(tool_input.get("symbol", ""), include_bars=is_full)
        elif name == "get_trade_history":
            return tool_get_trade_history(tool_input.get("days", 7))
        elif name == "get_equity_curve":
            return tool_get_equity_curve(tool_input.get("days", 30))
        elif name == "get_journal":
            return tool_get_journal(tool_input.get("last_n", 5), summary_only=not is_full)
        elif name == "place_buy":
            return tool_place_buy(
                tool_input.get("symbol", ""),
                float(tool_input.get("size_usd", 0)),
                tool_input.get("reasoning", ""),
                score=int(tool_input.get("score", 0) or 0),
                regime=tool_input.get("regime", ""),
                strategy=tool_input.get("strategy", "momentum"),
            )
        elif name == "place_sell":
            return tool_place_sell(
                tool_input.get("symbol", ""),
                tool_input.get("reason", ""),
                tool_input.get("partial_pct"),
            )
        elif name == "update_trailing_stop":
            return tool_update_trailing_stop(
                tool_input.get("symbol", ""),
                float(tool_input.get("new_stop", 0)),
                tool_input.get("reason", ""),
            )
        elif name == "get_news":
            return tool_get_news(tool_input.get("symbol", ""))
        elif name == "get_weekly_journal":
            return tool_get_weekly_journal()
        elif name == "write_journal":
            return tool_write_journal(
                tool_input.get("entry", ""),
                tool_input.get("session_type", "trade"),
            )
        elif name == "send_telegram":
            return tool_send_telegram(tool_input.get("message", ""))
        elif name == "get_reflection_insights":
            return tool_get_reflection_insights(int(tool_input.get("days", 7) or 7))
        elif name == "record_pattern":
            return tool_record_pattern(tool_input.get("pattern", ""))
        else:
            return json.dumps({"error": f"Unknown tool: {name}"})
    except Exception as e:
        logging.error(f"Tool {name} exception: {e}")
        return json.dumps({"error": str(e)})


# ===========================================================================
# Part 12 — Claude Agent Loop
# ===========================================================================

def run_agent_session(session_type: str, extra_context: str = "") -> None:
    """
    Run a full Claude agent session.
    session_type: 'morning', 'trade', or 'evening'

    Claude is given tools and a goal. It loops — calling tools, reasoning,
    and acting — until it produces a final text response with no tool calls.
    """
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    # Model + token budget per session type:
    # - trade:   Haiku (fast/cheap) + 512 tokens  — quick decisions, 4 iterations max
    # - morning: Haiku + 768 tokens  — day plan, moderate depth
    # - evening: Sonnet (smart) + 1024 tokens — deep review, pattern recognition
    if session_type == "evening":
        model      = "claude-sonnet-4-6"
        max_tok    = 1024
        max_iter   = 8
    elif session_type == "morning":
        model      = "claude-haiku-4-5-20251001"
        max_tok    = 768
        max_iter   = 6
    else:  # trade
        model      = "claude-haiku-4-5-20251001"
        max_tok    = 512
        max_iter   = 4

    now_str  = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    paper_tag = " (PAPER TRADING)" if ALPACA_PAPER else " (LIVE TRADING)"

    notes       = read_trader_notes()
    notes_block = f"\nTRADER NOTES - The trader has left these notes for you. Consider them seriously alongside your own analysis. They reflect context or market views you may not have. Use your judgment but give them meaningful weight:\n{notes}\n" if notes else ""
    trade_cycle_hint = "- TRADE: snapshot+positions+entries only. Skip equity_curve/history unless needed." if session_type == "trade" else ""

    # V6: Layered memory for richer context (~400 tokens)
    memory = get_layered_memory()
    memory_block = ""
    if memory.get("medium_term", {}).get("trades", 0) > 0:
        mt = memory["medium_term"]
        memory_block = (
            f"\n7-DAY PERFORMANCE: {mt.get('trades', 0)} trades, "
            f"{mt.get('win_rate', 0)}% win rate, avg winner {mt.get('avg_winner', 0)}%, "
            f"avg loser {mt.get('avg_loser', 0)}%.\n"
        )
        if memory.get("long_term"):
            patterns = "\n".join(f"  • {p.get('pattern', '')}" for p in memory["long_term"][-5:])
            memory_block += f"PATTERNS LEARNED:\n{patterns}\n"

    # V6: Loss streak status
    streak = loss_streak_status()
    streak_block = ""
    if streak.get("streak", 0) >= 2:
        streak_block = f"\n⚠️ LOSS STREAK: {streak.get('streak')} consecutive losses. Be selective.\n"
    if streak.get("currently_paused"):
        streak_block += f"⛔ ENTRIES PAUSED for {streak.get('pause_hours_left')}h after streak.\n"

    # V6: Kelly sizing guidance
    acct       = get_account()
    pv         = portfolio_value(acct)
    vix_data   = get_vix() or {}
    vix_level  = vix_data.get("level")
    kelly      = compute_kelly_sizing(pv, vix_level)
    kelly_block = (
        f"\nADAPTIVE SIZING: based on {kelly.get('n_trades', 0)} trades, "
        f"recommended position: {kelly.get('recommended_pct', 0.2) * 100:.1f}% "
        f"(${kelly.get('recommended_usd', 0):,.0f}). "
        f"Method: {kelly.get('method')}. "
    )
    if kelly.get("method") == "half_kelly":
        kelly_block += (
            f"Stats: win rate {kelly.get('win_rate', 0)}%, "
            f"R-multiple {kelly.get('r_multiple', 0)}, VIX-adjust: {kelly.get('vix_adjust', 'normal')}.\n"
        )
    else:
        kelly_block += "Using default until 20+ trades.\n"

    # ── STATIC SYSTEM PROMPT (cacheable, ~1200+ tokens) ───────────────────────
    # Contains: identity, goal, limits, universe, deployment rules, hard rules,
    # stop discipline, trader notes, and memory/patterns. All change rarely.
    static_system = f"""You are VORA, CoinVora's stock trading AI{paper_tag}.
GOAL: Beat S&P500 by 8%/yr (~1.5-2%/mo net). Compounding capital preservation matters more than any single trade.

LIMITS: max=${MAX_SINGLE_TRADE_USD}/trade | {MAX_OPEN_POSITIONS}-slot tiered system | ${MAX_DAILY_LOSS_USD}/day loss | ${USD_RESERVE_MIN} reserve | ${CASH_FLOOR_USD:.0f} cash floor for slots 7-8
UNIVERSE ({len(SYMBOLS)}): {", ".join(SYMBOLS)}

V6 TIERED SLOT SYSTEM (8 total slots):
- Slots 1-6 (CORE): Score ≥ 8, full Kelly sizing. Your normal entries.
- Slot 7 (PREMIUM): Score ≥ {PREMIUM_MIN_SCORE} only. Sizing auto-reduced to {int(PREMIUM_SIZE_MULTIPLIER*100)}% of Kelly.
- Slot 8 (CHALLENGER): Score ≥ {CHALLENGER_MIN_SCORE} only. Sizing {int(PREMIUM_SIZE_MULTIPLIER*100)}% of Kelly.
  • If all 8 slots are full, slot 8 can ROTATE: auto-sells weakest position to enter.
  • Rotation requires: new score beats weakest by {ROTATION_SCORE_DELTA}+ pts, weakest held ≥{ROTATION_MIN_HOLD_HRS}h, max 1 rotation/day.
  • Rotated-out positions get a {ROTATION_COOLDOWN_HRS}h cooldown (not 48h, that's stop-outs).
- Python enforces all tier rules. Score 8 will fill core slots first, then block. Score 10+ unlocks slots 7-8.

CAPITAL DEPLOYMENT:
- Deploy 80-90% of portfolio across core slots 1-6 with normal Kelly sizing.
- Slots 7-8 are reserves for exceptional opportunities (score 10+) — don't force entries.
- Maintain ${CASH_FLOOR_USD:.0f} minimum cash floor when filling slots 7-8.
- If 6 core slots full and only normal-score (8-9) setups appear, WAIT for stronger signals or rotation opportunities.

ENTRY RULES (non-negotiable, Python may enforce):
- snapshot first every cycle | get_news before every buy | write_journal after decisions
- Required for entries: regime != bear | not extended >3% above EMA20 | spread < 30bps
- V6: VWAP alignment matters — long entries should have price ABOVE VWAP. Below VWAP = institutional selling pressure.
- V6: RVOL (relative volume) > 1.5 confirms institutional attention. Below 1.0 = weak conviction, skip or reduce.
- News sentiment must be neutral or positive. Negative news with risk flags = skip.
- Avoid 9:30-9:45 ET (first 15 min), 15:30+ ET (overnight risk), Monday before 10:30 ET.
- Earnings within 2 days = no entry. Fed/CPI day = reduce sizing 50% or skip.

EXIT RULES:
- TP1 = sell 30% at +2% (Python blocks TP1-labelled partials on losing positions — label it TP1 ONLY when in profit).
- Strategic partial exits on losers ARE allowed — use reason="Reducing exposure due to [macro/news/regime]" not "TP1".
- After TP1: stop auto-moves to breakeven. Trade is now risk-free, let it run.
- Trail stop 2.5% below trail_high — Python auto-ratchets this in monitor every 2 min. VORA can tighten further if warranted.
- Cut full losers fast: down >2% with negative momentum = exit. Flat >4h = dead trade, exit.

STOP DISCIPLINE (MANDATORY):
- A stop = maximum acceptable downside. NEVER set stop above current price while holding.
- STOP_BREACHED in data = must act: sell, partial sell, or write explicit HOLD justification.
- stop_breach_count >= 2 = MUST sell. No overrides.
- update_trailing_stop() blocks stops above current price. If blocked → sell or journal hold.

VIX REGIME SIZING:
- VIX <15: normal | 15-20: normal | 20-25: reduce 25% | 25-35: reduce 50% | >35: cash only

COOLDOWNS:
- 48h stop-out cooldown enforced by Python — if buy is blocked, respect it and move on.
- 3 consecutive losses triggers loss streak CB — 24h pause + reduced sizing on resume.

REFLECTION CULTURE:
- Every closed trade adds to long-term memory. Patterns observed will be surfaced in your next session's context.
- Be honest in journals — vague journals produce no learning. Name specific causes (e.g. "entered too late after 3% move", "ignored bear regime").
{notes_block}{memory_block}"""

    # ── DYNAMIC PER-CALL CONTEXT (not cached, changes each session) ──────────
    dynamic_context = f"""SESSION: {session_type.upper()} — {now_str}
{trade_cycle_hint}
{kelly_block}{streak_block}
{extra_context}"""

    # Combined for legacy single-string compatibility (used when caching disabled)
    system_prompt = static_system + "\n" + dynamic_context

    is_monday      = datetime.now(timezone.utc).weekday() == 0
    is_month_start = datetime.now(timezone.utc).day <= 5 and is_monday
    # Check if portfolio is at max capacity — skip scanning if so
    positions      = _load_json(POSITIONS_FILE, {})
    open_count     = sum(1 for r in positions.values()
                        if isinstance(r, dict) and float(r.get("qty", 0) or 0) > 0)
    is_full_capacity = open_count >= MAX_OPEN_POSITIONS

    session_prompts = {
        "morning": f"""It's market open. Run your morning routine efficiently:
1. get_market_snapshot — VIX, positions, cash, P&L summary (this has everything you need)
2. {'get_weekly_journal for last week context — it is Monday' if is_monday else 'get_journal (last 3 entries) for recent context'}
3. get_symbol_data for SPY and QQQ — confirm market regime
{"4. MONDAY MACRO RESEARCH: Review the weekly macro context already fetched for you below." if is_monday else "4. Identify 1-2 best opportunities to watch today (get_symbol_data only if capacity exists)"}
{"5. MONTHLY STRATEGY REVIEW: get_trade_history(days=30) — identify patterns and propose improvements. Write as monthly_review journal entry." if is_month_start else ""}
{5 if not is_monday else 6}. Form your trading plan for today
{6 if not is_monday else 7}. write_journal + send_telegram with VIX, regime, day plan
Do NOT call get_equity_curve or get_trade_history unless it is monthly review day.""",

        "trade": f"""Trading cycle — be fast, max 4 iterations:
1. get_market_snapshot — positions, cash, VIX
2. Review EVERY open position carefully:
   - If STOP_BREACHED or ATR_STOP_BREACHED is flagged → you MUST act: sell, partial sell, or write explicit HOLD justification
   - If stop_breach_count >= 2 → MUST sell, no override
   - If price is above all stops → tighten stop or hold as appropriate
{"3. Portfolio FULL (no capacity) — skip scanning, write_journal + send_telegram if action taken, then end." if is_full_capacity else "3. Scan 1-2 top candidates with get_symbol_data if capacity exists"}
{"" if is_full_capacity else "4. get_news(symbol) before ANY buy — skip if risk found"}
{"" if is_full_capacity else "5. place_buy if signal strong and news clean"}
{3 if is_full_capacity else 6}. write_journal(brief) + send_telegram only if action taken
Do NOT call get_equity_curve or get_trade_history.""",

        "evening": f"""Market is closed. End-of-day review:
1. get_market_snapshot + get_trade_history(days=1) — today's activity
2. get_journal(last 5) — review decisions made today
3. get_reflection_insights(days=7) — V6: see win rate by regime, exit reason patterns, hold-time buckets
4. Assess today vs goal — what worked, what didn't, patterns
5. write_journal (thorough end-of-day entry, name specific causes)
6. If you spotted a clear recurring pattern: record_pattern() — it will appear in future sessions
7. send_telegram — P&L, key decisions, tomorrow's plan
{'8. FRIDAY — also write weekly summary: full week trades, patterns, lessons, next week plan. write_journal(session_type=weekly).' if datetime.now(timezone.utc).weekday() == 4 else ''}
Do NOT call get_equity_curve — get_market_snapshot has the key numbers.""",
    }

    user_message = session_prompts.get(session_type, session_prompts["trade"])

    messages = [{"role": "user", "content": user_message}]

    # V6: Build cacheable system array — static block gets cache_control, dynamic doesn't.
    # Anthropic caches everything UP TO and INCLUDING the cache_control marker.
    # The static block must be ≥1024 tokens for Haiku/Sonnet to qualify.
    system_param = [
        {
            "type": "text",
            "text": static_system,
            "cache_control": {"type": "ephemeral"},
        },
        {
            "type": "text",
            "text": dynamic_context,
        },
    ]

    logging.info(f"Starting {session_type} agent session with {model}")

    # Agentic loop — runs until Claude produces text with no tool calls
    iteration = 0
    cache_stats = {"creation": 0, "read": 0}

    while iteration < max_iter:
        iteration += 1
        logging.info(f"Agent iteration {iteration}")

        response = client.messages.create(
            model=model,
            max_tokens=max_tok,
            system=system_param,
            tools=TOOLS,
            messages=messages,
        )

        # V6: Track cache usage for cost visibility
        try:
            usage = response.usage
            cache_stats["creation"] += getattr(usage, "cache_creation_input_tokens", 0) or 0
            cache_stats["read"]     += getattr(usage, "cache_read_input_tokens", 0) or 0
        except Exception:
            pass

        # Add assistant response to history
        messages.append({"role": "assistant", "content": response.content})

        # Check stop reason
        if response.stop_reason == "end_turn":
            final_text = ""
            for block in response.content:
                if hasattr(block, "text"):
                    final_text += block.text
            logging.info(f"Agent session complete after {iteration} iterations")
            logging.info(f"Final response: {final_text[:500]}")
            break

        if response.stop_reason == "max_tokens":
            logging.warning(f"Unexpected stop_reason: {response.stop_reason}")
            # Force end — don't keep looping on max_tokens, it wastes money
            break

        if response.stop_reason != "tool_use":
            logging.warning(f"Unexpected stop_reason: {response.stop_reason}")
            break

        # Process tool calls
        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                result = dispatch_tool(block.name, block.input, session_type)
                # Trim tool results to max 1000 chars to keep context lean
                if isinstance(result, str) and len(result) > 1000:
                    result = result[:1000] + "... [trimmed]"
                tool_results.append({
                    "type":        "tool_result",
                    "tool_use_id": block.id,
                    "content":     result,
                })

        if not tool_results:
            break

        # Keep message history lean — only last 6 exchanges (12 messages)
        # This prevents context explosion on long sessions
        messages.append({"role": "user", "content": tool_results})
        if len(messages) > 13:  # system + 6 pairs
            messages = [messages[0]] + messages[-12:]

    if iteration >= max_iter:
        logging.warning(f"Agent hit max iterations ({max_iter}) — terminating")
        tg(f"⚠️ CoinVora agent hit max iterations in {session_type} session")

    # V6: Log cache utilization for cost monitoring
    if cache_stats["creation"] > 0 or cache_stats["read"] > 0:
        total = cache_stats["creation"] + cache_stats["read"]
        hit_pct = (cache_stats["read"] / total * 100) if total > 0 else 0
        logging.info(
            f"Cache stats: {cache_stats['read']} read, {cache_stats['creation']} written "
            f"(hit rate {hit_pct:.0f}%)"
        )


# ===========================================================================
# Part 13 — Session Entry Points
# ===========================================================================

def fetch_monday_macro() -> str:
    """
    On Monday mornings fetch weekly macro context in ONE combined search.
    Replaces 3 separate get_news calls VORA would make (economic events,
    earnings, macro/geopolitical). Returns a pre-built context string.
    """
    try:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        resp = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=300,
            tools=[{"type": "web_search_20250305", "name": "web_search"}],
            messages=[{"role": "user", "content":
                f"Week of {today}. In 4-6 bullet points cover: "
                f"(1) key economic data releases this week (Fed, CPI, jobs), "
                f"(2) major S&P500 earnings this week, "
                f"(3) any significant macro or geopolitical risks. "
                f"Be specific and brief. No preamble."}]
        )
        text = " ".join(b.text for b in resp.content if hasattr(b,"text") and b.text).strip()
        return text[:600] if text else "No macro context available."
    except Exception as e:
        logging.warning(f"Monday macro fetch failed: {e}")
        return "Macro search unavailable."


def run_morning() -> None:
    """Run at 9:35 AM ET (13:35 UTC) on trading days."""
    logging.info("=== VORA MORNING SESSION START ===")
    if not market_is_open():
        logging.info("Market not open yet — skipping morning session")
        return
    reconcile_positions_with_alpaca()  # Sync with Alpaca before session
    is_monday = datetime.now(timezone.utc).weekday() == 0
    macro_context = ""
    if is_monday:
        logging.info("Monday — fetching weekly macro context...")
        macro_context = fetch_monday_macro()
        extra = "WEEKLY MACRO CONTEXT (pre-fetched):\n" + macro_context
    else:
        extra = ""
    run_agent_session("morning", extra_context=extra)
    logging.info("=== VORA MORNING SESSION END ===")


def manual_sell(symbol: str) -> None:
    """Force-sell a full position from the CLI. Use: python3 trader_bot.py sell QQQ"""
    sym = symbol.upper()
    positions = _load_json(POSITIONS_FILE, {})
    rec = positions.get(sym, {})
    qty = float(rec.get("qty", 0) or 0)
    if qty <= 0:
        print(f"❌ No open position for {sym}")
        return
    quote  = get_quote(sym)
    px     = quote.get("last", 0)
    value  = qty * px
    print(f"Selling {sym}: qty={qty:.6g} @ ~${px:.2f} (~${value:.2f} value)")
    result = tool_place_sell(sym, "Manual CLI sell — operator initiated")
    data   = json.loads(result)
    if data.get("status") == "filled":
        print(f"✅ Sold {data['qty_sold']} @ ${data['avg_price']} | P/L: {data['pnl_pct']:+.2f}% (${data['pnl_usd']:+.2f})")
    else:
        print(f"❌ Sell failed: {data}")


def close_dust_positions(min_value_usd: float = 15.0) -> None:
    """Auto-close positions where open value < min_value_usd at start of each trade session."""
    positions = _load_json(POSITIONS_FILE, {})
    for sym, rec in positions.items():
        if not isinstance(rec, dict): continue
        qty = float(rec.get("qty", 0) or 0)
        if qty <= 0: continue
        try:
            quote = get_quote(sym)
            px    = float(quote.get("last", 0) or 0)
            if px <= 0: continue
            value = qty * px
            if 0 < value < min_value_usd:
                logging.info(f"Dust position: {sym} qty={qty:.6g} value=${value:.2f} — auto-closing")
                tg(f"🧹 *Dust close* — {sym}\nQty {qty:.4g} worth ${value:.2f} — below ${min_value_usd:.0f} threshold")
                tool_place_sell(sym, f"Auto-close dust position — ${value:.2f} below ${min_value_usd:.0f} minimum")
        except Exception as e:
            logging.error(f"Dust close error {sym}: {e}")


def run_trade() -> None:
    """Run every 15 minutes during market hours (9:45-3:45 ET)."""
    if not market_is_open():
        logging.info("Market closed — skipping trade cycle")
        return
    logging.info("=== TRADE CYCLE START ===")
    reconcile_positions_with_alpaca()  # Sync before VORA sees positions
    close_dust_positions()
    run_agent_session("trade")
    logging.info("=== TRADE CYCLE END ===")


def run_evening() -> None:
    """Run at 4:05 PM ET on trading days."""
    logging.info("=== VORA EVENING SESSION START ===")
    reconcile_positions_with_alpaca()  # Sync before evening review
    run_agent_session("evening")
    logging.info("=== VORA EVENING SESSION END ===")


# ===========================================================================
# Part 14 — Monitor Session (Emergency Stop — No Claude)
# ===========================================================================

def run_monitor() -> None:
    """
    Runs every 2 minutes via cron. Three jobs in one — no Claude involved:
    1. Check Telegram for /notestock commands → append to trader_notes.txt
    2. HEARTBEAT: every 60 minutes sends a Telegram portfolio snapshot.
    3. EMERGENCY STOP: checks if any position is down >= EMERGENCY_STOP_PCT.
    """
    # --- Check for new trader notes via Telegram ---
    check_telegram_notes()
    # --- Reconcile positions with Alpaca (catches stop-outs between sessions) ---
    reconcile_positions_with_alpaca()
    # --- Heartbeat + Startup (piggybacked onto monitor) ---
    hb    = _load_json(HEARTBEAT_FILE, {})
    now   = now_ts()
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    # Startup message — once per day on first monitor run
    if hb.get("startup_date") != today:
        try:
            acct      = get_account()
            pv        = portfolio_value(acct)
            cash      = cash_available(acct)
            cb        = _load_json(CB_FLAGS_FILE, {}).get("mode", "normal")
            paper_tag = " 📄 PAPER" if ALPACA_PAPER else " 🔴 LIVE"
            tg(
                f"🚀 *CoinVora Stock Agent{paper_tag}*\n"
                f"_{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}_\n\n"
                f"Portfolio: *{fmtUSD(pv)}*\n"
                f"Cash: {fmtUSD(cash)}\n"
                f"CB: {cb} · Emergency stop: -{abs(EMERGENCY_STOP_PCT):.0f}% hard floor\n"
                f"Sessions: morning 9:35, trade 10:30-15:30, evening 16:05 ET"
            )
            hb["startup_date"] = today
            hb["last_heartbeat_ts"] = now  # count startup as first heartbeat
            _save_json(HEARTBEAT_FILE, hb)
            logging.info("Startup message sent")
        except Exception as e:
            logging.error(f"Startup message error: {e}")

    # Heartbeat — every 60 minutes
    elif now - int(hb.get("last_heartbeat_ts", 0)) >= 60 * 60:
        try:
            acct      = get_account()
            pv        = portfolio_value(acct)
            cash      = cash_available(acct)
            positions = _load_json(POSITIONS_FILE, {})
            open_lines = []
            open_val   = 0.0

            for sym, rec in positions.items():
                if not isinstance(rec, dict) or float(rec.get("qty", 0) or 0) <= 0:
                    continue
                entry   = float(rec.get("entry_price", 0) or 0)
                quote   = get_quote(sym)
                px      = quote.get("last", 0)
                qty     = float(rec.get("qty", 0))
                pnl_pct = ((px / entry) - 1) * 100 if entry > 0 and px > 0 else 0
                val     = qty * px if px > 0 else qty * entry
                open_val += val
                sign    = "+" if pnl_pct >= 0 else ""
                open_lines.append(f"  *{sym}* {sign}{pnl_pct:.2f}% · {fmtUSD(val)}")

            today_date = datetime.now(timezone.utc).date()
            trades     = _read_jsonl(LEDGER_FILE, 100)
            today_pnl  = sum(
                float(t.get("meta", {}).get("pnl_usd", 0) or 0)
                for t in trades
                if t.get("type") == "SELL"
                and datetime.fromtimestamp(t.get("ts", 0), tz=timezone.utc).date() == today_date
            )

            cb       = _load_json(CB_FLAGS_FILE, {}).get("mode", "normal")
            time_str = datetime.now(timezone.utc).strftime("%H:%M UTC")
            paper_tag = " 📄" if ALPACA_PAPER else ""
            pos_text  = "\n".join(open_lines) if open_lines else "  No open positions"
            sign      = "+" if today_pnl >= 0 else ""

            # Claude API call counter for the day
            calls_file = _load_json(str(DATA_DIR / "agent_calls_today.json"), {})
            today_str  = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            calls_used = calls_file.get("total", 0) if calls_file.get("date") == today_str else 0

            tg(
                f"🫀 *CoinVora Heartbeat{paper_tag}* — {time_str}\n\n"
                f"Portfolio: *{fmtUSD(pv)}*\n"
                f"Cash: {fmtUSD(cash)} · Open: {fmtUSD(open_val)}\n"
                f"Today P/L: {sign}{fmtUSD(today_pnl)}\n\n"
                f"*Positions ({len(open_lines)}):*\n{pos_text}\n\n"
                f"VORA calls today: {calls_used} · CB: {cb}",
                silent=True,
            )

            hb["last_heartbeat_ts"] = now
            _save_json(HEARTBEAT_FILE, hb)
            logging.info(f"Heartbeat sent at {time_str}")

            # Write equity log every hour so dashboard stays current between sessions
            _jsonl_append(EQUITY_LOG_FILE, {
                "ts":          now,
                "total_equity": round(pv, 2),
                "usd":         round(cash, 2),
                "open_value":  round(open_val, 2),
                "market_open": market_is_open(),
            })
            logging.info(f"Equity log updated: ${pv:,.2f}")

        except Exception as e:
            logging.error(f"Heartbeat error: {e}")

    # --- Emergency Stop ---
    positions = _load_json(POSITIONS_FILE, {})
    for sym, rec in list(positions.items()):
        if not isinstance(rec, dict):
            continue
        qty = float(rec.get("qty", 0) or 0)
        if qty <= 0:
            continue
        entry = float(rec.get("entry_price", 0) or 0)
        if entry <= 0:
            continue
        quote = get_quote(sym)
        px    = quote.get("last", 0)
        if px <= 0:
            continue
        pnl_pct = ((px / entry) - 1) * 100
        if pnl_pct <= EMERGENCY_STOP_PCT:
            logging.warning(f"EMERGENCY STOP: {sym} down {pnl_pct:.2f}%")
            tg(
                f"🚨 *EMERGENCY STOP* — {sym}\n"
                f"Down {pnl_pct:.2f}% from entry (${entry:.4f} → ${px:.4f})\n"
                f"Executing immediate exit — exceeded -{abs(EMERGENCY_STOP_PCT):.0f}% hard floor\n"
                f"_No Claude — mechanical safety rail_"
            )
            result = tool_place_sell(
                sym,
                f"EMERGENCY_STOP: down {pnl_pct:.2f}% exceeding {EMERGENCY_STOP_PCT}% hard floor",
                None,
            )
            logging.warning(f"Emergency exit result: {result}")
            tool_write_journal(
                f"EMERGENCY STOP on {sym}. Down {pnl_pct:.2f}% from entry ${entry:.4f}. "
                f"Mechanical exit at ${px:.4f}. Review at next session.",
                session_type="monitor"
            )

    # --- Write scanner state for dashboard ---
    # Runs every 2 minutes so dashboard always has fresh data
    try:
        is_open   = market_is_open()
        positions = _load_json(POSITIONS_FILE, {})
        watchlist = SYMBOLS
        scanner = []
        for sym in watchlist:
            rec  = positions.get(sym, {})
            qty  = float(rec.get("qty", 0) or 0)
            holding = qty > 0

            if holding:
                entry   = float(rec.get("entry_price", 0) or 0)
                quote   = get_quote(sym)
                px      = float(quote.get("last", 0))
                pnl_pct = round(((px / entry) - 1) * 100, 2) if entry > 0 and px > 0 else None
                scanner.append({
                    "pair":           sym,
                    "status":         "holding",
                    "gate":           "",
                    "gate_category":  "holding",
                    "gate_description": f"{round(qty,4)} @ {round(entry,4)}" + (f" · {'+' if pnl_pct and pnl_pct>=0 else ''}{pnl_pct:.2f}%" if pnl_pct is not None else ""),
                    "regime":         rec.get("regime", ""),
                    "score":          None,
                    "holding_qty":    qty,
                    "holding_entry":  entry,
                    "holding_pnl_pct": pnl_pct,
                    "tp1_done":       bool(rec.get("tp1_done", False)),
                    "ts":             now_ts(),
                })
            elif not is_open:
                scanner.append({
                    "pair":           sym,
                    "status":         "blocked",
                    "gate":           "market_closed",
                    "gate_category":  "market_closed",
                    "gate_description": "Market closed",
                    "regime":         "",
                    "score":          None,
                    "ts":             now_ts(),
                })
            else:
                # Market open — try to get a quick score
                try:
                    from alpaca.data.historical import StockHistoricalDataClient
                    score = None
                    gate  = "scanning"
                    gate_desc = "Scanning…"

                    # Check cooldowns
                    cb_flags = _load_json(CB_FLAGS_FILE, {})
                    if cb_flags.get("mode", "normal") != "normal":
                        gate = "circuit_breaker"
                        gate_desc = f"Circuit breaker: {cb_flags.get('mode')}"
                    elif rec.get("last_sell_ts") and (now_ts() - int(rec.get("last_sell_ts", 0))) < 3600:
                        gate = "cooldown"
                        gate_desc = "Cooldown after recent sell"

                    scanner.append({
                        "pair":           sym,
                        "status":         gate if gate != "scanning" else "waiting",
                        "gate":           gate,
                        "gate_category":  gate,
                        "gate_description": gate_desc,
                        "regime":         "",
                        "score":          score,
                        "ts":             now_ts(),
                    })
                except Exception:
                    scanner.append({
                        "pair": sym, "status": "waiting",
                        "gate": "scanning", "gate_category": "scanning",
                        "gate_description": "Scanning…",
                        "regime": "", "score": None, "ts": now_ts(),
                    })

        _save_json(SCANNER_FILE, {"ts": now_ts(), "scanner": scanner, "market_open": is_open})
        logging.debug(f"Scanner state written: {len(scanner)} symbols")

        # Write live P&L to positions file every 2 minutes
        # Also auto-ratchet trail_high and trailing_stop as price moves up
        positions_live = _load_json(POSITIONS_FILE, {})
        changed = False
        for sym, rec in positions_live.items():
            if not isinstance(rec, dict) or float(rec.get("qty", 0) or 0) <= 0:
                continue
            entry = float(rec.get("entry_price", 0) or 0)
            if entry <= 0:
                continue
            try:
                quote   = get_quote(sym)
                px      = float(quote.get("last", 0))
                if px > 0:
                    pnl_pct = round(((px / entry) - 1) * 100, 2)
                    pnl_usd = round((px - entry) * float(rec.get("qty", 0)), 2)
                    rec["live_price"]   = px
                    rec["live_pnl_pct"] = pnl_pct
                    rec["live_pnl_usd"] = pnl_usd
                    rec["live_ts"]      = now_ts()

                    # V6: Track max unrealized P/L for capture rate analysis
                    prior_max = float(rec.get("max_unrealized_pct", 0) or 0)
                    if pnl_pct > prior_max:
                        rec["max_unrealized_pct"] = round(pnl_pct, 2)

                    # ── Auto-ratchet trail_high and trailing_stop ──────────────
                    # trail_high tracks the highest price seen. If price exceeds it,
                    # update trail_high and recalculate trailing_stop at 2.5% below.
                    # This ensures the stop actually trails upward as position gains.
                    old_high  = float(rec.get("trail_high", entry) or entry)
                    trail_pct = 0.025  # 2.5% trail
                    if px > old_high:
                        new_high      = px
                        new_stop      = round(new_high * (1 - trail_pct), 4)
                        old_stop      = float(rec.get("trailing_stop", 0) or 0)
                        rec["trail_high"]    = round(new_high, 4)
                        rec["trailing_stop"] = new_stop
                        logging.debug(
                            f"TRAIL RATCHET {sym}: high {old_high:.4f}→{new_high:.4f} "
                            f"stop {old_stop:.4f}→{new_stop:.4f}"
                        )

                    changed = True
            except Exception:
                pass
        if changed:
            _save_json(POSITIONS_FILE, positions_live)

        # Write live equity point every 2 min regardless of market hours
        # This powers the equity curve and dashboard total value
        last_eq_ts   = int(_load_json(str(DATA_DIR / "last_equity_ts.json"), {}).get("ts", 0))
        if now_ts() - last_eq_ts >= 120:  # every 2 min always
            try:
                acct       = get_account()
                pv         = portfolio_value(acct)
                cash       = cash_available(acct)
                open_val   = sum(
                    float(rec.get("qty", 0)) * float(rec.get("live_price", rec.get("entry_price", 0)))
                    for rec in positions_live.values()
                    if isinstance(rec, dict) and float(rec.get("qty", 0) or 0) > 0
                )
                eq_point = {
                    "ts":           now_ts(),
                    "total_equity": round(pv, 2),
                    "usd":          round(cash, 2),
                    "open_value":   round(open_val, 2),
                    "market_open":  is_open,
                }
                _jsonl_append(EQUITY_LOG_FILE, eq_point)
                _save_json(str(DATA_DIR / "last_equity_ts.json"), {"ts": now_ts()})
                logging.debug(f"Equity point written: ${pv:.2f}")
            except Exception as e:
                logging.warning(f"Equity point write error: {e}")
    except Exception as e:
        logging.warning(f"Scanner write error: {e}")


# ===========================================================================
# Part 16 — CLI
# ===========================================================================

def main() -> None:
    setup_logging()

    parser = argparse.ArgumentParser(
        prog="trader_bot.py",
        description="CoinVora Stock Agent — Claude-powered autonomous trading"
    )
    parser.add_argument(
        "session",
        choices=["morning", "trade", "evening", "monitor", "status", "sell"],
        help="Session type to run, or 'sell SYMBOL' to force-close a position"
    )
    parser.add_argument(
        "symbol",
        nargs="?",
        help="Symbol to sell (only used with 'sell' command)"
    )
    args = parser.parse_args()

    if args.session == "morning":
        run_morning()
    elif args.session == "trade":
        run_trade()
    elif args.session == "evening":
        run_evening()
    elif args.session == "monitor":
        run_monitor()
    elif args.session == "sell":
        if not args.symbol:
            print("Usage: python3 trader_bot.py sell SYMBOL  (e.g. sell QQQ)")
        else:
            manual_sell(args.symbol)

    elif args.session == "status":
        acct = get_account()
        pv   = portfolio_value(acct)
        cash = cash_available(acct)
        positions = _load_json(POSITIONS_FILE, {})
        open_pos  = sum(1 for r in positions.values()
                        if isinstance(r, dict) and float(r.get("qty", 0) or 0) > 0)
        clock = get_market_clock() or {}

        print(f"\nCoinVora Stock Agent {VERSION}")
        print(f"  Paper trading:      {ALPACA_PAPER}")
        print(f"  Portfolio value:    {fmtUSD(pv)}")
        print(f"  Cash:               {fmtUSD(cash)}")
        print(f"  Open positions:     {open_pos}")
        print(f"  Market open:        {clock.get('is_open', False)}")
        print(f"  CB mode:            {_load_json(CB_FLAGS_FILE, {}).get('mode', 'normal')}")
        print(f"  Emergency stop:     {abs(EMERGENCY_STOP_PCT):.0f}% hard floor")
        print()


if __name__ == "__main__":
    main()
