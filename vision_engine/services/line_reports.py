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
    """(from, to, True = stopped: the watcher kept reporting 0 / False = no data came: the
    connection was lost), cut to [a, b).
    4.0.534 — also a stop that began before a or is still on at b.
    4.0.535 — a gap counts as lost connection, not a stop, where no report at all came for
    `silent_min` minutes; a stop is only the time the watcher was heard counting nothing."""
    minutes = stop_min() if minutes is None else minutes
    from services.notify import settings
    silent = settings()["silent_min"] * 60
    rows = _x("SELECT ts, COALESCE(quantity,0) + COALESCE(defect_quantity,0) FROM watcher_metrics "
              "WHERE register_id=%s AND ts >= %s AND ts < %s ORDER BY ts", (reg, a, b), "all") or []
    d2 = a - timedelta(days=2)
    prev = _x("SELECT MAX(ts) FROM watcher_metrics WHERE register_id=%s AND ts >= %s AND ts < %s AND "
              "COALESCE(quantity,0) + COALESCE(defect_quantity,0) > 0", (reg, d2, a), "one")
    prev_any = _x("SELECT MAX(ts) FROM watcher_metrics WHERE register_id=%s AND ts >= %s AND ts < %s",
                  (reg, d2, a), "one")
    # no report for `silent` s = connection lost
    lost, t0 = [], (prev_any[0] if prev_any and prev_any[0] else a)
    for ts in [r[0] for r in rows] + [b]:
        if (ts - t0).total_seconds() >= silent:
            lost.append((t0, ts))
        t0 = ts
    # no count for `minutes` = stop span (lost time is cut out of it below)
    spans, last = [], (prev[0] if prev and prev[0] else a)
    for ts, n in rows:
        if n > 0:
            if (ts - last).total_seconds() >= minutes * 60:
                spans.append((last, ts))
            last = ts
    if (b - last).total_seconds() >= minutes * 60:
        spans.append((last, b))
    out = [(f, t, False) for f, t in lost]
    for f, t in spans:
        pieces = [(f, t)]
        for lf, lt in lost:
            pieces = [q for pf, pt in pieces for q in ((pf, min(pt, lf)), (max(pf, lt), pt)) if q[1] > q[0]]
        out += [(pf, pt, True) for pf, pt in pieces]
    out = [(max(f, a), min(t, b), z) for f, t, z in out]
    return sorted((s for s in out if (s[1] - s[0]).total_seconds() >= 60), key=lambda s: s[0])


def camera_lost(a: datetime, b: datetime) -> List[tuple]:
    """4.0.535 — (cam id, name, minutes) of every camera that stored no picture for `silent_min`
    minutes or more inside [a, b) (connection lost / camera off)."""
    from config import load_service_config
    from services.notify import settings
    silent = settings()["silent_min"] * 60
    cams = {str(k): (c or {}).get("name") or f"Camera {k}" for k, c in
            ((load_service_config() or {}).get("cameras") or {}).items()
            if str(k).isdigit() and (c or {}).get("enabled", True) is not False}
    rows = _x("SELECT substring(image_path from '_([0-9]+)\\.jpg$') AS cam, time FROM inference_results "
              "WHERE time >= %s AND time < %s AND image_path ~ '_[0-9]+\\.jpg$' ORDER BY 1, 2",
              (a - timedelta(minutes=30), b), "all") or []
    seen: Dict[str, List[datetime]] = {}
    for c, t in rows:
        seen.setdefault(c, []).append(t)
    out = []
    for cid, name in cams.items():
        ts = [t for t in seen.get(cid, []) if t >= a]
        before = [t for t in seen.get(cid, []) if t < a]
        t0, gone = (before[-1] if before else a), 0.0
        for t in ts + [b]:
            g = (t - t0).total_seconds()
            if g >= silent:
                gone += (t - max(t0, a)).total_seconds()
            t0 = t
        if gone >= 60:
            out.append((cid, name, gone / 60))
    return sorted(out, key=lambda r: -r[2])


def run_speed(reg: str, a: datetime, b: datetime, stopped_min: float) -> Optional[float]:
    """4.0.534 — units per minute while running: this period's, or the last 24 h's if it hardly ran."""
    ok, ng = totals(reg, a, b)
    run = (b - a).total_seconds() / 60 - stopped_min
    if run >= 10 and ok + ng > 0:
        return (ok + ng) / run
    d0 = b - timedelta(hours=24)
    ok, ng = totals(reg, d0, b)
    run = 1440 - sum((t - f).total_seconds() for f, t, _z in stops(reg, d0, b)) / 60
    return (ok + ng) / run if run >= 10 and ok + ng > 0 else None


def camera_counts(a: datetime, b: datetime) -> List[tuple]:
    """(cam_id_str, display_name, curr_count, prev_count) sorted by curr_count desc.
    curr = detections in [a, b); prev = detections in [a-(b-a), a).
    Only cameras with at least one detection this period are returned."""
    from config import load_service_config
    svc = load_service_config() or {}
    names = {str(k): (c or {}).get("name") or f"دوربین {k}"
             for k, c in (svc.get("cameras") or {}).items() if str(k).isdigit()}
    rows = _x("""
        SELECT cam_id,
               SUM(CASE WHEN in_curr THEN cnt ELSE 0 END),
               SUM(CASE WHEN NOT in_curr THEN cnt ELSE 0 END)
        FROM (
            SELECT substring(image_path from '_p[0-9]+_([0-9]+)\\.jpg$') AS cam_id,
                   jsonb_array_length(
                     CASE WHEN jsonb_typeof(detections) = 'array' THEN detections ELSE '[]'::jsonb END
                   ) AS cnt,
                   time >= %s AS in_curr
            FROM inference_results
            WHERE time >= %s AND time < %s
              AND image_path ~ '_p[0-9]+_[0-9]+\\.jpg$'
        ) sub
        WHERE cam_id IS NOT NULL
        GROUP BY cam_id
        HAVING SUM(CASE WHEN in_curr THEN cnt ELSE 0 END) > 0
        ORDER BY 2 DESC
    """, (a, a - (b - a), b), "all") or []
    return [(r[0], names.get(r[0], f"دوربین {r[0]}"), int(r[1] or 0), int(r[2] or 0)) for r in rows]


def _loc():
    from services.watcher_metrics import get_shift_config
    off = timedelta(minutes=get_shift_config()["tz_offset_minutes"])
    return lambda t: t.astimezone(timezone.utc) + off, off
