"""Totals, stops and stored state of the watchers for the notifications (services/notify.py)."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_ready = False
LRM = "\u200e"


def ltr(s: Any) -> str:
    """Keep 12-Park-high in its own order inside a Persian line."""
    return f"{LRM}{s}{LRM}"


def _x(sql, params=(), fetch=None):
    from services.watcher_metrics import _exec
    return _exec(sql, params, fetch)


def _schema() -> None:
    global _ready
    if not _ready:
        _x("CREATE TABLE IF NOT EXISTS line_report_state (key TEXT PRIMARY KEY, val JSONB NOT NULL);")
        _ready = True


def _get(key: str) -> Optional[dict]:
    r = _x("SELECT val FROM line_report_state WHERE key=%s", (key,), "one")
    return r[0] if r else None


def _set(key: str, val: dict) -> None:
    _x("INSERT INTO line_report_state (key, val) VALUES (%s, %s) ON CONFLICT (key) DO UPDATE SET val=EXCLUDED.val",
       (key, json.dumps(val)))


def totals(reg: str, a: datetime, b: datetime) -> tuple:
    from services.watcher_metrics import _factors
    okf, ngf = _factors(reg)
    r = _x("SELECT COALESCE(SUM(GREATEST(quantity,0)),0), COALESCE(SUM(GREATEST(defect_quantity,0)),0) "
           "FROM watcher_metrics WHERE register_id=%s AND ts >= %s AND ts < %s", (reg, a, b), "one")
    return float(r[0]) * okf, float(r[1]) * ngf


def watchers() -> List[tuple]:
    """Real (not camera) watchers that are set up: (id, name)."""
    return _x("SELECT register_id, COALESCE(name, register_id) FROM watcher_registry "
              "WHERE assigned AND COALESCE(wtype,'') <> 'camera' ORDER BY 2", fetch="all") or []


def waste(ok: float, ng: float) -> str:
    return f"{ng / (ok + ng) * 100:.1f}%" if ok + ng > 0 else "—"


def stop_min() -> int:
    """4.0.501 — the operator's stop length (Advanced tab, report settings)."""
    from services.notify import settings
    return settings()["stop_min"]


def stops(reg: str, a: datetime, b: datetime, minutes: Optional[int] = None) -> List[tuple]:
    """(from, to, True = the watcher kept reporting 0 / False = no data came)."""
    minutes = stop_min() if minutes is None else minutes
    rows = _x("SELECT ts, COALESCE(quantity,0) + COALESCE(defect_quantity,0) FROM watcher_metrics "
              "WHERE register_id=%s AND ts >= %s AND ts < %s ORDER BY ts", (reg, a, b), "all") or []
    out, last, zero = [], None, False
    for ts, n in rows:
        if n > 0:
            if last is not None and (ts - last).total_seconds() >= minutes * 60:
                out.append((last, ts, zero))
            last, zero = ts, False
        else:
            zero = True
    return out


def _loc():
    from services.watcher_metrics import get_shift_config
    off = timedelta(minutes=get_shift_config()["tz_offset_minutes"])
    return lambda t: t.astimezone(timezone.utc) + off, off
