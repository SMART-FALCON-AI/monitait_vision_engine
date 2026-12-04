"""External machine metrics ingestion (Watcher Jet & compatible) — 4.0.359.

Many factory machines (Monitait Watcher Jet devices — Raspberry-Pi units that read
OK/NG digital signals + a 4-20mA analog signal) normally POST their production counts
and telemetry to the Monitait cloud. This module lets those SAME devices point at the
LOCAL MVE instead, so their metrics are stored on-prem (TimescaleDB) and charted in the
Charts tab next to the vision data.

Payload (per Watcher Jet firmware, POST JSON):

    { "register_id",              # unique per device — the machine key
      "quantity",                 # OK count SINCE THE PREVIOUS REPORT (not cumulative)
      "defect_quantity",          # NG count since the previous report
      "extra_info": {..},         # arbitrary analog metrics (temp_a/temp_b/C/…)
      "product_id", "lot_info",
      "timestamp": ISO8601,
      "product_info" }

Storage: `watcher_metrics` hypertable + `watcher_registry` (friendly names / last-seen),
both self-bootstrapping. Ingestion is best-effort and must never raise into the request
path in a way that makes a device retry-storm — the router wraps it.
"""
from __future__ import annotations

import json
import logging
import math
import re
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from services.db import get_db_connection, release_db_connection

logger = logging.getLogger(__name__)

_schema_ready = False


# --------------------------------------------------------------------------- #
# tiny DB helper (tuple cursors — MVE's pool hands back raw connections)
# --------------------------------------------------------------------------- #
def _exec(sql: str, params: tuple = (), fetch: Optional[str] = None):
    global _schema_ready, _oee_schema_ready
    conn = get_db_connection()
    if conn is None:
        raise RuntimeError("db unavailable")
    try:
        cur = conn.cursor()
        cur.execute(sql, params)
        out = cur.fetchone() if fetch == "one" else cur.fetchall() if fetch == "all" else None
        conn.commit()
        cur.close()
        return out
    except Exception as e:
        # 4.0.462 — the tables are gone (database volume recreated while MVE runs): create
        # them again on the next call; every watcher endpoint failed until a restart
        if getattr(e, "pgcode", None) == "42P01":
            _schema_ready = False
            _oee_schema_ready = False
        raise
    finally:
        release_db_connection(conn)


def _finite_json(v):
    """4.0.462 — NaN / ±Infinity anywhere in a nested value → None (jsonb can't store them)."""
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {k: _finite_json(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_finite_json(x) for x in v]
    return v


def _ensure_schema() -> None:
    global _schema_ready
    if _schema_ready:
        return
    _exec("""
        CREATE TABLE IF NOT EXISTS watcher_metrics (
            id              BIGSERIAL,
            ts              TIMESTAMPTZ NOT NULL,
            register_id     TEXT NOT NULL,
            quantity        DOUBLE PRECISION,
            defect_quantity DOUBLE PRECISION,
            extra_info      JSONB,
            product_id      TEXT,
            lot_info        TEXT,
            received_at     TIMESTAMPTZ DEFAULT NOW()
        );""")
    # Make it a hypertable if TimescaleDB is present; a plain table works otherwise.
    try:
        _exec("SELECT create_hypertable('watcher_metrics', 'ts', if_not_exists => TRUE);")
    except Exception as e:
        logger.info("watcher_metrics: hypertable not created (%s) — using plain table", e)
    _exec("CREATE INDEX IF NOT EXISTS ix_watcher_metrics_reg_ts "
          "ON watcher_metrics(register_id, ts DESC);")
    _exec("""
        CREATE TABLE IF NOT EXISTS watcher_registry (
            register_id TEXT PRIMARY KEY,
            name        TEXT,
            first_seen  TIMESTAMPTZ DEFAULT NOW(),
            last_seen   TIMESTAMPTZ
        );""")
    # 4.0.361 — registration fields for fleet management + OEE (added idempotently so
    # an already-deployed watcher_registry upgrades in place).
    for col, ddl in (
        ("line",       "ALTER TABLE watcher_registry ADD COLUMN IF NOT EXISTS line TEXT"),
        ("sensor",     "ALTER TABLE watcher_registry ADD COLUMN IF NOT EXISTS sensor TEXT"),
        ("wtype",      "ALTER TABLE watcher_registry ADD COLUMN IF NOT EXISTS wtype TEXT"),
        ("ideal_rate", "ALTER TABLE watcher_registry ADD COLUMN IF NOT EXISTS ideal_rate DOUBLE PRECISION"),
        # 4.0.417 — Hardware-tab station setup: the station this one feeds (line order),
        # separate OK / NG multiplication factors (units per counted pulse), and whether
        # the operator has set the watcher up yet (a new device shows as "NEW").
        ("next_watcher", "ALTER TABLE watcher_registry ADD COLUMN IF NOT EXISTS next_watcher TEXT"),
        ("ok_factor",    "ALTER TABLE watcher_registry ADD COLUMN IF NOT EXISTS ok_factor DOUBLE PRECISION"),
        ("ng_factor",    "ALTER TABLE watcher_registry ADD COLUMN IF NOT EXISTS ng_factor DOUBLE PRECISION"),
        ("assigned",     "ALTER TABLE watcher_registry ADD COLUMN IF NOT EXISTS assigned BOOLEAN DEFAULT FALSE"),
        # 4.0.419 — camera stations: MVE itself reports the station's OK/NG from the
        # detections of chosen classes on chosen cameras (cam_config); cam_last_ts =
        # how far the detections have been counted.
        ("cam_config",   "ALTER TABLE watcher_registry ADD COLUMN IF NOT EXISTS cam_config JSONB"),
        ("cam_last_ts",  "ALTER TABLE watcher_registry ADD COLUMN IF NOT EXISTS cam_last_ts TIMESTAMPTZ"),
    ):
        try:
            _exec(ddl)
        except Exception as e:
            logger.info("watcher_registry: add col %s skipped (%s)", col, e)
    _schema_ready = True


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _parse_ts(ts: Any) -> datetime:
    """Best-effort parse of the device timestamp; default = now (UTC).
    4.0.453 — a device clock that is unset (1970 / 2000) or wildly off is replaced by the
    server time: the row landed in a decades-old chunk (charts, retention) and an
    unauthenticated report could put anything there. Naive times are taken as UTC."""
    now = datetime.now(timezone.utc)
    dt = _parse_ts_raw(ts)
    if dt is None:
        return now
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    if dt < now - timedelta(days=7) or dt > now + timedelta(days=1):
        return now
    return dt


def _parse_ts_raw(ts: Any):
    if ts is None or ts == "":
        return None
    try:
        if isinstance(ts, (int, float)):
            # seconds vs milliseconds
            return datetime.fromtimestamp(ts / 1000.0 if ts > 1e12 else ts, timezone.utc)
    except (OverflowError, OSError, ValueError):
        return None
    s = str(ts).strip().replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(s)
    except Exception:
        pass
    base = s.split("+")[0].split(".")[0]
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(base, fmt).replace(tzinfo=timezone.utc)
        except Exception:
            pass
    return None


def _num(v: Any) -> Optional[float]:
    try:
        if v is None or v == "":
            return None
        f = float(v)
        # 4.0.441 — "nan" / "inf" / 1e309 were stored; Starlette's JSON refuses non-finite
        # numbers, so ONE such device report made /api/watchers, /oee and /lines answer 500
        # for everyone.
        return f if math.isfinite(f) else None
    except Exception:
        return None


def _as_dict(v: Any) -> Dict[str, Any]:
    if isinstance(v, dict):
        return v
    if not v:
        return {}
    try:
        d = json.loads(v)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


# --------------------------------------------------------------------------- #
# ingest
# --------------------------------------------------------------------------- #
def ingest(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Store one device report. Returns {ok, id, register_id}. Raises ValueError
    only for a missing register_id (a 400); everything else is stored leniently."""
    _ensure_schema()
    reg = str(payload.get("register_id") or "").strip()
    if not reg:
        raise ValueError("register_id required")
    if len(reg) > 120:   # 4.0.441 — unauthenticated ingestion: bound the id (one row per id)
        raise ValueError("register_id longer than 120 characters")

    ts = _parse_ts(payload.get("timestamp"))
    extra = _as_dict(payload.get("extra_info"))
    # 4.0.441 — non-finite numbers can't be stored in jsonb / served as JSON
    extra = {k: v for k, v in extra.items()
             if not (isinstance(v, float) and not math.isfinite(v))}
    # 4.0.462 — and NESTED ones: the insert failed (500), and the Jet firmware keeps a failed
    # report at the head of its replay queue — every buffered report behind it was stuck
    extra = _finite_json(extra)
    lot = _finite_json(payload.get("lot_info"))
    lot_txt = (json.dumps(lot) if isinstance(lot, (dict, list))
               else (str(lot) if lot not in (None, "") else None))

    row = _exec(
        "INSERT INTO watcher_metrics "
        "(ts, register_id, quantity, defect_quantity, extra_info, product_id, lot_info) "
        "VALUES (%s,%s,%s,%s,%s,%s,%s) RETURNING id",
        (ts, reg, _num(payload.get("quantity")), _num(payload.get("defect_quantity")),
         json.dumps(extra), (str(payload.get("product_id")) if payload.get("product_id") not in (None, "") else None),
         lot_txt),
        fetch="one")

    # 4.0.441 — last_seen = when MVE RECEIVED it (server clock). It was the device's own
    # timestamp: a replayed offline-buffered report moved it BACKWARDS (station "offline"),
    # a device clock running ahead kept it "online" forever.
    _exec("INSERT INTO watcher_registry (register_id, last_seen) VALUES (%s, NOW()) "
          "ON CONFLICT (register_id) DO UPDATE SET last_seen=NOW()",
          (reg,))

    return {"ok": True, "id": int(row[0]) if row else None, "register_id": reg}


# --------------------------------------------------------------------------- #
# read (for the Charts tab)
# --------------------------------------------------------------------------- #
ONLINE_THRESHOLD_SEC = 600   # a machine is "online" if it reported within 10 min


def _factor(v: Any) -> float:
    """A stored OK/NG multiplication factor; unset (or invalid) means 1."""
    f = _num(v)
    return f if f is not None and f > 0 else 1.0


def _factors(reg: str) -> tuple:
    r = _exec("SELECT ok_factor, ng_factor FROM watcher_registry WHERE register_id=%s",
              (reg,), fetch="one")
    return (_factor(r[0]), _factor(r[1])) if r else (1.0, 1.0)


def list_watchers() -> List[Dict[str, Any]]:
    _ensure_schema()
    rows = _exec("""
        SELECT r.register_id, r.name, r.last_seen, r.line, r.sensor, r.wtype, r.ideal_rate,
               (SELECT quantity        FROM watcher_metrics m WHERE m.register_id=r.register_id ORDER BY ts DESC LIMIT 1),
               (SELECT defect_quantity FROM watcher_metrics m WHERE m.register_id=r.register_id ORDER BY ts DESC LIMIT 1),
               (SELECT COUNT(*)        FROM watcher_metrics m WHERE m.register_id=r.register_id),
               EXTRACT(EPOCH FROM (NOW() - r.last_seen)),
               r.next_watcher, r.ok_factor, r.ng_factor, r.assigned, r.cam_config
        FROM watcher_registry r
        ORDER BY r.line NULLS LAST, r.last_seen DESC NULLS LAST, r.register_id
    """, fetch="all") or []
    # 4.0.465 — this shift's counts (they start from 0 at every shift end), when shifts are set
    cur = (shift_info().get("current") or {})
    shift = (shift_counts(datetime.fromtimestamp(cur["start_ms"] / 1000.0, timezone.utc))
             if cur else None)
    out = []
    for x in rows:
        age = x[10]
        out.append({
            "register_id": x[0], "name": x[1] or x[0],
            "last_seen": str(x[2]) if x[2] else None,
            "line": x[3], "sensor": x[4], "type": x[5], "ideal_rate": x[6],
            "last_quantity": x[7], "last_defect": x[8], "samples": int(x[9] or 0),
            "online": (age is not None and float(age) <= ONLINE_THRESHOLD_SEC),
            "age_sec": (int(float(age)) if age is not None else None),
            # 4.0.417 — station setup (Hardware tab). A watcher named before 4.0.417
            # (Charts-tab registration) counts as already set up.
            "station": x[1], "next_watcher": x[11],
            "ok_factor": _factor(x[12]), "ng_factor": _factor(x[13]),
            "assigned": bool(x[14]) or bool(x[1]),
            # 4.0.419 — "camera" = counted by MVE from detections (see camera_config)
            "kind": "camera" if x[15] is not None else "watcher",
            "camera_config": _as_dict(x[15]) if x[15] is not None else None,
            # units (pulses × factor) since the last shift end; None = no shift times set
            "shift_ok": (round(shift.get(x[0], (0.0, 0.0))[0] * _factor(x[12]), 2) if shift is not None else None),
            "shift_ng": (round(shift.get(x[0], (0.0, 0.0))[1] * _factor(x[13]), 2) if shift is not None else None),
        })
    return out


def _validate_next(reg: str, nxt: str) -> None:
    """The next station must be another known watcher, and following the chain from
    it must never come back to this one (A → B → A would make the line a loop)."""
    if nxt == reg:
        raise ValueError("a station cannot be its own next station")
    links = dict(_exec("SELECT register_id, next_watcher FROM watcher_registry",
                       fetch="all") or [])
    if nxt not in links:
        raise ValueError(f"unknown next station '{nxt}'")
    links[reg] = nxt
    cur, seen = nxt, set()
    while cur and cur not in seen:
        if cur == reg:
            raise ValueError("this next station would make the line a loop")
        seen.add(cur)
        cur = links.get(cur)


def register_watcher(register_id: str, name: Optional[str] = None,
                     line: Optional[str] = None, sensor: Optional[str] = None,
                     wtype: Optional[str] = None,
                     ideal_rate: Optional[float] = None,
                     next_watcher: Optional[str] = None,
                     ok_factor: Optional[Any] = None,
                     ng_factor: Optional[Any] = None,
                     assigned: Optional[bool] = None) -> Dict[str, Any]:
    """Create/update a machine's registration (name, line/group, sensor, type,
    ideal production rate for OEE; 4.0.417: next station + OK/NG multiplication
    factors). Only provided fields are changed; "" clears a text field / resets a
    factor to 1."""
    _ensure_schema()
    reg = str(register_id or "").strip()
    if not reg:
        raise ValueError("register_id required")
    sets, params = [], []
    if next_watcher is not None:
        nxt = str(next_watcher).strip()
        if nxt:
            _validate_next(reg, nxt)
        sets.append("next_watcher=%s")
        params.append(nxt or None)
    for col, val in (("ok_factor", ok_factor), ("ng_factor", ng_factor)):
        if val is not None:
            f = _num(val)
            if val != "" and (f is None or f <= 0):
                raise ValueError(f"{col.replace('_', ' ')} must be a number above 0")
            sets.append(f"{col}=%s")
            params.append(f)
    for col, val in (("name", name), ("line", line)):
        if val is not None and len(str(val).strip()) > 120:
            raise ValueError(f"{'station' if col == 'name' else 'line'} name too long (max 120 characters)")
    _exec("INSERT INTO watcher_registry (register_id) VALUES (%s) ON CONFLICT DO NOTHING", (reg,))
    for col, val in (("name", name), ("line", line), ("sensor", sensor), ("wtype", wtype)):
        if val is not None:
            sets.append(f"{col}=%s")
            params.append(str(val).strip() or None)
    if ideal_rate is not None:
        sets.append("ideal_rate=%s")
        params.append(_num(ideal_rate))
    if assigned is not None:
        sets.append("assigned=%s")
        params.append(bool(assigned))
    if sets:
        _exec(f"UPDATE watcher_registry SET {', '.join(sets)} WHERE register_id=%s", tuple(params) + (reg,))
    return {"ok": True, "register_id": reg}


def delete_watcher(register_id: str) -> Dict[str, Any]:
    """Remove a watcher from the station list (its history rows are kept). If the
    device reports again it shows up as NEW."""
    _ensure_schema()
    reg = str(register_id or "").strip()
    if not reg:
        raise ValueError("register_id required")
    _exec("UPDATE watcher_registry SET next_watcher=NULL WHERE next_watcher=%s", (reg,))
    _exec("DELETE FROM watcher_registry WHERE register_id=%s", (reg,))
    return {"ok": True, "register_id": reg}


def metrics(register_id: str, since_ms: Optional[int] = None,
            until_ms: Optional[int] = None, limit: int = 5000) -> Dict[str, Any]:
    """Time-series for one machine. Also surfaces the numeric keys present in
    extra_info so the chart can offer them as selectable analog series."""
    _ensure_schema()
    conds = ["register_id=%s"]
    params: list = [register_id]
    if since_ms:
        conds.append("ts >= to_timestamp(%s/1000.0)")
        params.append(int(since_ms))
    if until_ms:
        conds.append("ts <= to_timestamp(%s/1000.0)")
        params.append(int(until_ms))
    where = " AND ".join(conds)
    rows = _exec(
        f"SELECT ts, quantity, defect_quantity, extra_info FROM watcher_metrics "
        f"WHERE {where} ORDER BY ts DESC LIMIT %s",
        tuple(params) + (int(limit),), fetch="all") or []
    # 4.0.441 — the NEWEST `limit` points (in time order): ASC + LIMIT returned the OLDEST
    # ones forever once a station had more reports than the limit, and the chart's HH:MM
    # labels made months-old data look current.
    rows = list(reversed(rows))

    okf, ngf = _factors(register_id)
    points: List[Dict[str, Any]] = []
    keys: set = set()
    for ts, q, d, ex in rows:
        exd = _as_dict(ex)
        for k, v in exd.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                keys.add(k)
        points.append({
            "ts": ts.isoformat() if hasattr(ts, "isoformat") else str(ts),
            "quantity": q, "defect_quantity": d, "extra": exd,
            # 4.0.417 — units after the station's OK / NG multiplication factors
            "ok": (q * okf if q is not None else None),
            "ng": (d * ngf if d is not None else None),
        })
    return {"register_id": register_id, "points": points, "ok_factor": okf, "ng_factor": ngf,
            "metric_keys": sorted(keys), "count": len(points)}



def compute_oee(register_id: str, since_ms: Optional[int] = None,
                until_ms: Optional[int] = None) -> Dict[str, Any]:
    """OEE = Availability × Performance × Quality — the same decomposition the
    Monitait console uses (efficiency × quality × (1 − downtime)).

      Quality      = good / (good + defect)        — exact, from the OK/NG counters
      Performance  = actual_rate / ideal_rate      — actual_rate = ALL output (good + NG)
                                                      per hour; needs the machine's ideal_rate
                                                      (units/hr); 1.0 until it's set
      Availability = 1 − downtime_fraction         — from extra_info.downtime_percent
                                                      if the device sends it; else 1.0

    Each report is an INCREMENT (4.0.414): every Watcher Jet firmware zeroes its
    counters after a successful send (main.py minus(), main_v2.py temp_a = 0), and
    offline-buffered reports are replayed one by one — so totals are plain sums.
    Every factor is returned so the UI can show the breakdown and the operator sees
    which inputs are still missing.

    4.0.417 — good/defect are in UNITS: OK pulses × ok_factor, NG pulses × ng_factor
    (e.g. one OK pulse per 12-bottle case, one NG pulse per bottle). The raw pulse
    totals are returned too."""
    _ensure_schema()
    reg = str(register_id or "").strip()
    conds = ["register_id=%s"]
    params: list = [reg]
    if since_ms:
        conds.append("ts >= to_timestamp(%s/1000.0)")
        params.append(int(since_ms))
    if until_ms:
        conds.append("ts <= to_timestamp(%s/1000.0)")
        params.append(int(until_ms))
    where = " AND ".join(conds)
    rows = _exec(
        f"SELECT ts, quantity, defect_quantity, extra_info FROM watcher_metrics "
        f"WHERE {where} ORDER BY ts ASC", tuple(params), fetch="all") or []
    ideal_row = _exec("SELECT ideal_rate FROM watcher_registry WHERE register_id=%s",
                      (reg,), fetch="one")
    ideal_rate = float(ideal_row[0]) if ideal_row and ideal_row[0] else None

    good_total = 0.0
    defect_total = 0.0
    downtime_fracs: List[float] = []
    for ts, q, d, ex in rows:
        if q is not None and q > 0:
            good_total += q
        if d is not None and d > 0:
            defect_total += d
        dp = _as_dict(ex).get("downtime_percent")
        if isinstance(dp, (int, float)) and not isinstance(dp, bool):
            downtime_fracs.append(dp / 100.0 if dp > 1 else float(dp))

    okf, ngf = _factors(reg)
    good_raw, defect_raw = good_total, defect_total
    good_total *= okf
    defect_total *= ngf
    if len(rows) < 2:
        # 4.0.418 — the unit totals are still returned (the line OEE needs them)
        return {"register_id": reg, "samples": len(rows), "oee": None,
                "good": round(good_total, 2), "defect": round(defect_total, 2),
                "good_raw": round(good_raw, 2), "defect_raw": round(defect_raw, 2),
                "ok_factor": okf, "ng_factor": ngf,
                "reason": "need at least 2 samples in the window"}
    total = good_total + defect_total
    quality = (good_total / total) if total > 0 else None
    availability = (1.0 - (sum(downtime_fracs) / len(downtime_fracs))) if downtime_fracs else 1.0
    availability = max(0.0, min(1.0, availability))

    t0 = rows[0][0]
    t1 = rows[-1][0]
    hours = 0.0
    try:
        hours = max(0.0, (t1 - t0).total_seconds() / 3600.0)
    except Exception:
        hours = 0.0
    # 4.0.441 — Performance counts ALL output (good + NG): with good only, quality was in
    # OEE twice (A × good/ideal × good/total read low by a factor Q). And each report is an
    # INCREMENT that also covers the interval BEFORE its own timestamp, so N reports span
    # N intervals, not N-1 (first→last) — the rate was overstated by N/(N-1).
    n_rows = len(rows)
    if n_rows > 1:
        hours = hours * n_rows / (n_rows - 1)
    actual_rate = (total / hours) if hours > 0 else None
    if ideal_rate and actual_rate is not None:
        performance = max(0.0, min(1.0, actual_rate / ideal_rate))
    else:
        performance = 1.0

    oee = (availability * performance * quality) if quality is not None else None
    return {
        "register_id": reg, "samples": len(rows),
        "good": round(good_total, 2), "defect": round(defect_total, 2),
        "good_raw": round(good_raw, 2), "defect_raw": round(defect_raw, 2),
        "ok_factor": okf, "ng_factor": ngf,
        "hours": round(hours, 3),
        "quality": round(quality, 4) if quality is not None else None,
        "availability": round(availability, 4),
        "performance": round(performance, 4),
        "ideal_rate": ideal_rate,
        "actual_rate": round(actual_rate, 3) if actual_rate is not None else None,
        "oee": round(oee, 4) if oee is not None else None,
        "missing": [k for k, v in (("ideal_rate", ideal_rate),
                                   ("downtime_percent", downtime_fracs or None)) if not v],
    }


def _line_graph():
    """The station graph: display names, next-station links, who feeds whom, the
    lines (terminal station → its members) and each station's `line` text."""
    reg_rows = _exec("SELECT register_id, name, next_watcher, line, assigned FROM watcher_registry",
                     fetch="all") or []
    name = {r: (n or r) for r, n, _, _, _ in reg_rows}
    line_txt = {r: (l or "").strip() for r, _, _, l, _ in reg_rows}
    nxt = {r: x for r, _, x, _, _ in reg_rows if x and x in name and x != r}
    # set up in the Hardware tab (same rule as list_watchers: saved, or named before 4.0.417)
    set_up = {r for r, n, _, _, a in reg_rows if a or n}
    feeders: Dict[str, List[str]] = {}
    for a, b in nxt.items():
        feeders.setdefault(b, []).append(a)

    def _terminal(r: str) -> str:
        seen = set()
        while r in nxt and r not in seen:
            seen.add(r)
            r = nxt[r]
        return r

    # 4.0.464 — a set-up station that is not chained to any other is a line of its own
    # (one watcher per line, e.g. two furnaces with one watcher each). Only chains were
    # lines, so such a site had no line at all and nowhere to name one. A NEW watcher
    # (not set up yet) stays out until the operator saves it.
    groups: Dict[str, List[str]] = {}
    for r in name:
        if r in nxt or r in feeders or r in set_up:
            groups.setdefault(_terminal(r), []).append(r)
    return name, nxt, feeders, groups, line_txt


def _line_name_of(term: str, members: List[str], line_txt: Dict[str, str]) -> Optional[str]:
    """The operator's name for a line: the last station's `line` text, else the one
    most of its stations carry (a station may keep an old name after being re-chained)."""
    if line_txt.get(term):
        return line_txt[term]
    seen = [line_txt[r] for r in members if line_txt.get(r)]
    return max(seen, key=seen.count) if seen else None


def set_line_name(station: str, line_name: str) -> Dict[str, Any]:
    """4.0.420 — name the line `station` belongs to (any of its stations will do).
    Free text, any language; "" clears it (the line then shows its station chain).
    Stored in every member's `line` field — the same "Line / group" the Charts tab shows."""
    _ensure_schema()
    reg = str(station or "").strip()
    if not reg:
        raise ValueError("station required")
    text = str(line_name or "").strip()
    if len(text) > 120:
        raise ValueError("line name too long (max 120 characters)")
    _, _, _, groups, _ = _line_graph()
    members = next((m for m in groups.values() if reg in m), None)
    if members is None:
        raise ValueError("this station is not set up yet — save it in the station list first")
    for r in members:
        _exec("UPDATE watcher_registry SET line=%s WHERE register_id=%s", (text or None, r))
    return {"ok": True, "line_name": text or None, "stations": members}


def compute_lines(since_ms: Optional[int] = None,
                  until_ms: Optional[int] = None) -> Dict[str, Any]:
    """4.0.418 — OEE of every LINE: a chain of stations linked by next_watcher (set in
    the Hardware tab), ending at a station with no next station. Several stations may
    feed one (e.g. two IS machines → one Lehr). All counts are units (pulses × the
    station's OK / NG factor). 4.0.464 — a set-up station linked to no other is a
    one-station line.

    Per station:  input = OK + NG;  quality = OK / input;
                  gap   = OK of the station(s) feeding it − its own input
                          (> 0: units that left upstream good but never arrived —
                           broken / removed on the way; < 0: it counted more than it
                           was sent, e.g. stock fed in by hand)
    Per line:     input  = input of the first station(s);  output = OK of the last;
                  Quality      = output / input  (every NG and every gap on the way)
                  Availability = the least available station (a stop anywhere stops
                                 the line; min, not a product, because one stop makes
                                 the stations around it idle too)
                  Performance  = the first station(s) — they set the line's pace
                  OEE          = A × P × Q
    Units still travelling between stations (e.g. inside a Lehr) look like a gap in a
    short window — use a window much longer than the line's transit time.

    4.0.420 — a line's NAME is whatever the operator typed (stored in the stations'
    `line` field, see set_line_name); without one it is the chain of station names."""
    _ensure_schema()
    name, nxt, feeders, groups, line_txt = _line_graph()

    lines = []
    for term, members in groups.items():
        depth: Dict[str, int] = {}

        def _depth(r: str, trail=()) -> int:
            if r not in depth:
                depth[r] = max((_depth(f, trail + (r,)) + 1 for f in feeders.get(r, [])
                                if f not in trail), default=0)
            return depth[r]

        for r in members:
            _depth(r)
        order = sorted(members, key=lambda r: (depth[r], name[r].lower()))
        st = {r: compute_oee(r, since_ms, until_ms) for r in order}
        good = {r: float(st[r].get("good") or 0) for r in order}
        bad = {r: float(st[r].get("defect") or 0) for r in order}

        stations, missing = [], set()
        for r in order:
            o = st[r]
            inp = good[r] + bad[r]
            fed = feeders.get(r, [])
            gap = (sum(good[f] for f in fed) - inp) if fed else None
            if not o.get("samples"):
                missing.add(f"no data from {name[r]} in this window")
            missing.update(o.get("missing") or [])
            stations.append({
                "register_id": r, "name": name[r], "depth": depth[r],
                "next_watcher": nxt.get(r), "feeders": fed,
                "ok": round(good[r], 2), "ng": round(bad[r], 2), "input": round(inp, 2),
                "quality": round(good[r] / inp, 4) if inp > 0 else None,
                "gap": round(gap, 2) if gap is not None else None,
                "availability": o.get("availability"), "performance": o.get("performance"),
                "oee": o.get("oee"), "samples": o.get("samples", 0),
                "ok_factor": o.get("ok_factor"), "ng_factor": o.get("ng_factor"),
            })

        heads = [r for r in order if depth[r] == 0]
        line_in = sum(good[r] + bad[r] for r in heads)
        line_out = good[term]
        gaps = [s["gap"] for s in stations if s["gap"] is not None]
        quality = max(0.0, min(1.0, line_out / line_in)) if line_in > 0 else None
        avs = [s["availability"] for s in stations if s["availability"] is not None]
        availability = min(avs) if avs else 1.0
        pw = [(s["performance"], s["input"]) for s in stations
              if s["depth"] == 0 and s["performance"] is not None]
        wsum = sum(w for _, w in pw)
        performance = (sum(p * w for p, w in pw) / wsum) if wsum > 0 else (pw[0][0] if pw else 1.0)
        oee = availability * performance * quality if quality is not None else None

        levels: Dict[int, List[str]] = {}
        for r in order:
            levels.setdefault(depth[r], []).append(name[r])
        chain = " → ".join(" + ".join(v) for _, v in sorted(levels.items()))
        line_name = _line_name_of(term, order, line_txt)
        lines.append({
            "name": line_name or chain, "line_name": line_name, "chain": chain,
            "terminal": term, "stations": stations,
            "input": round(line_in, 2), "output": round(line_out, 2),
            "ng": round(sum(bad.values()), 2),
            "lost_between": round(sum(g for g in gaps if g > 0), 2),
            "extra_between": round(-sum(g for g in gaps if g < 0), 2),
            "quality": round(quality, 4) if quality is not None else None,
            "availability": round(availability, 4), "performance": round(performance, 4),
            "oee": round(oee, 4) if oee is not None else None,
            "missing": sorted(missing),
        })
    lines.sort(key=lambda x: x["name"].lower())
    return {"since_ms": since_ms, "until_ms": until_ms, "lines": lines}


# --------------------------------------------------------------------------- #
# shift-end times (4.0.465) — a shift's counters start from 0 at every shift end
# --------------------------------------------------------------------------- #
# Ported from the 4.0.408 "counter reset" design (branch wip/406-408-local, never merged,
# lost when 4.0.417 rebuilt the stations): one list of local-clock shift-END times for the
# site, kept in service_config["watcher_reset"] — the same key, so times saved on a 4.0.408
# box come back. The DB and the container clock are UTC; tz_offset_minutes maps the
# operator's clock to UTC; it is a report setting (Advanced tab), default UTC.
# Counts per report are increments (see compute_oee), so "this shift" is a plain sum of the
# reports since the last shift end — nothing on the devices is reset.
_DEFAULT_TZ_OFFSET_MIN = 0              # 4.0.502 — UTC unless the operator chooses a time zone
_OLD_DEFAULT_TZ_MIN = 210               # what a site without a saved time zone used before 4.0.502
_tz_kept = False
MAX_SHIFT_TIMES = 12
_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")   # Persian / Arabic keyboards


def _parse_hhmm(t: Any) -> Optional[str]:
    m = re.fullmatch(r"(\d{1,2})[:.](\d{2})", str(t or "").translate(_DIGITS).strip())
    if not m or int(m.group(1)) > 23 or int(m.group(2)) > 59:
        return None
    return "%02d:%02d" % (int(m.group(1)), int(m.group(2)))


def _split_times(v: Any) -> List[str]:
    if isinstance(v, str):
        return [x for x in re.split(r"[,;،\s]+", v) if x]
    return [str(x) for x in (v or [])]


def _tz_offset(v: Any) -> int:
    try:
        off = int(float(v))
    except Exception:
        return _DEFAULT_TZ_OFFSET_MIN
    return off if -720 <= off <= 840 else _DEFAULT_TZ_OFFSET_MIN


def _keep_old_tz(svc: Dict[str, Any]) -> None:
    """4.0.502 — the default became UTC. A site that was already set up and never saved a
    time zone keeps the one it used, once, so its shift times and reports do not move."""
    global _tz_kept
    if _tz_kept:
        return
    _tz_kept = True
    if (svc.get("watcher_reset") or {}).get("tz_offset_minutes") not in (None, ""):
        return
    if not any(svc.get(k) for k in ("watcher_reset", "notify", "notifications", "cameras", "states")):
        return                                          # a new box: UTC
    try:
        import config as _cfg

        def _fn(c):
            rc = dict(c.get("watcher_reset") or {})
            if rc.get("tz_offset_minutes") in (None, ""):
                rc["tz_offset_minutes"] = _OLD_DEFAULT_TZ_MIN
                c["watcher_reset"] = rc
        _cfg.mutate_service_config(_fn)
        logger.info("time zone: kept the one this site used before 4.0.502")
    except Exception as e:
        logger.warning("time zone keep failed: %s", e)


def get_shift_config() -> Dict[str, Any]:
    try:
        import config as _cfg
        svc = _cfg.load_service_config() or {}
        if not _tz_kept:
            _keep_old_tz(svc)
            svc = _cfg.load_service_config() or {}
        rc = svc.get("watcher_reset") or {}
    except Exception:
        rc = {}
    times = sorted({p for p in (_parse_hhmm(t) for t in _split_times(rc.get("shift_times"))) if p})
    return {"shift_times": times, "tz_offset_minutes": _tz_offset(rc.get("tz_offset_minutes"))}


def set_shift_config(shift_times: Any, tz_offset_minutes: Any = None) -> Dict[str, Any]:
    """Save the site's shift-end times ("06:00, 14:00, 22:00"; empty list = no shifts).
    A bad entry is refused (not silently dropped) so the operator sees what was wrong."""
    items = _split_times(shift_times)
    bad = [t for t in items if not _parse_hhmm(t)]
    if bad:
        raise ValueError("not a time (use HH:MM, e.g. 06:00): " + ", ".join(bad[:3]))
    times = sorted({_parse_hhmm(t) for t in items})
    if len(times) > MAX_SHIFT_TIMES:
        raise ValueError(f"at most {MAX_SHIFT_TIMES} shift-end times")
    off = None
    if tz_offset_minutes not in (None, ""):
        try:
            off = int(float(tz_offset_minutes))
        except Exception:
            off = None
        if off is None or not -720 <= off <= 840:
            raise ValueError("tz_offset_minutes must be between -720 and 840")
    import config as _cfg

    def _fn(svc):
        rc = dict(svc.get("watcher_reset") or {})
        rc["shift_times"] = times
        rc["tz_offset_minutes"] = off if off is not None else _tz_offset(rc.get("tz_offset_minutes"))
        svc["watcher_reset"] = rc
    _cfg.mutate_service_config(_fn)
    return shift_info()


def shift_info(now: Optional[datetime] = None) -> Dict[str, Any]:
    """The configured times + the current and the previous shift as [start, end) windows
    (epoch ms, and a local "HH:MM–HH:MM" label). No times set → current/previous = None."""
    cfg = get_shift_config()
    out = dict(cfg, current=None, previous=None)
    if not cfg["shift_times"]:
        return out
    off = timedelta(minutes=cfg["tz_offset_minutes"])
    now = now or datetime.now(timezone.utc)
    local_today = (now + off).date()
    bounds = []
    for d in (-2, -1, 0, 1):
        day = local_today + timedelta(days=d)
        for t in cfg["shift_times"]:
            hh, mm = map(int, t.split(":"))
            bounds.append(datetime(day.year, day.month, day.day, hh, mm, tzinfo=timezone.utc) - off)
    bounds.sort()
    past = [b for b in bounds if b <= now]
    nxt = next(b for b in bounds if b > now)

    def _w(a: datetime, b: datetime) -> Dict[str, Any]:
        return {"start_ms": int(a.timestamp() * 1000), "end_ms": int(b.timestamp() * 1000),
                "label": (a + off).strftime("%H:%M") + "–" + (b + off).strftime("%H:%M")}
    out["current"] = _w(past[-1], nxt)
    out["previous"] = _w(past[-2], past[-1])
    return out


def minute_totals(register_id: str, since_ms: Optional[int] = None) -> Dict[str, Any]:
    """4.0.489 — OK units per clock minute as [epoch ms, units] (positive reports only, as
    compute_oee). Small enough for a slow link, and a running total from any whole minute
    (a shift start) is exact: the accumulated chart uses it instead of every record."""
    _ensure_schema()
    reg = str(register_id or "").strip()
    okf, _ = _factors(reg)
    rows = _exec("SELECT floor(extract(epoch FROM ts) / 60)::bigint AS m, SUM(quantity) FROM watcher_metrics "
                 "WHERE register_id=%s AND ts >= to_timestamp(%s/1000.0) AND quantity > 0 GROUP BY m ORDER BY m",
                 (reg, int(since_ms or 0)), fetch="all") or []
    return {"register_id": reg, "points": [[int(m) * 60000, round(float(q) * okf, 2)] for m, q in rows]}


def shift_counts(since: datetime) -> Dict[str, tuple]:
    """Raw OK / NG pulses per station since `since` (positive reports only, as compute_oee)."""
    rows = _exec("SELECT register_id, SUM(CASE WHEN quantity > 0 THEN quantity ELSE 0 END), "
                 "SUM(CASE WHEN defect_quantity > 0 THEN defect_quantity ELSE 0 END) "
                 "FROM watcher_metrics WHERE ts >= %s GROUP BY register_id", (since,), fetch="all") or []
    return {r: (float(q or 0), float(d or 0)) for r, q, d in rows}


# --------------------------------------------------------------------------- #
# camera stations (4.0.419)
# --------------------------------------------------------------------------- #
# A camera station is a station whose OK / NG come from MVE's own detections: OK =
# detections of the chosen OK object(s), NG = detections of the chosen NG object(s),
# on the chosen cameras (none chosen = all). Once a minute MVE counts what is new and
# files it as an ordinary watcher report, so OEE, lines, gaps, charts and the online
# dot treat it exactly like a Watcher Jet. Only detections that are stored count
# (class Store ON, at or above its min confidence), and every detection counts — MVE
# does not track objects, so one object seen in two frames counts twice: a true unit
# count only when each object is captured once (triggered capture); with periodic
# capture the counts are a sample (Quality is still right).
CAMERA_COUNT_INTERVAL_SEC = 60
CAMERA_COUNT_LAG_SEC = 60                    # detections reach the DB via a batch writer
CAMERA_COUNT_MAX_CATCHUP = timedelta(hours=1)
_counter_started = False
_count_lock = threading.Lock()               # one counting pass at a time


def _clean_list(v: Any) -> List[str]:
    out: List[str] = []
    for x in (v or []):
        s = str(x).strip()
        if s and s not in out:
            out.append(s)
    return out


def camera_options() -> Dict[str, Any]:
    """Cameras and object classes to build a camera station from. A class is
    `stored` when its Store switch is ON — only stored detections can be counted."""
    _ensure_schema()
    from config import load_service_config
    svc = load_service_config() or {}
    cameras = sorted(({"id": int(k), "name": (c or {}).get("name") or f"Camera {k}"}
                      for k, c in (svc.get("cameras") or {}).items() if str(k).isdigit()),
                     key=lambda c: c["id"])
    store = svc.get("store_objects") or {}
    seen = {r[0] for r in (_exec("""
        SELECT DISTINCT d->>'name' FROM
          (SELECT detections FROM inference_results ORDER BY time DESC LIMIT 2000) r
        CROSS JOIN LATERAL jsonb_array_elements(
          CASE WHEN jsonb_typeof(r.detections) = 'array' THEN r.detections ELSE '[]'::jsonb END) d
    """, fetch="all") or []) if r[0]}
    names = sorted((set(store) | seen) - {"_color"}, key=str.lower)
    return {"cameras": cameras,
            "classes": [{"name": n, "stored": bool(store.get(n, False)), "seen_recently": n in seen}
                        for n in names]}


def save_camera_station(register_id: Optional[str], name: str, cameras: Any,
                        ok_classes: Any, ng_classes: Any) -> Dict[str, Any]:
    """Create (no register_id) or update a camera station."""
    _ensure_schema()
    name = str(name or "").strip()
    if not name:
        raise ValueError("station name required")
    if len(name) > 120:
        raise ValueError("station name too long (max 120 characters)")
    ok, ng = _clean_list(ok_classes), _clean_list(ng_classes)
    if not ok and not ng:
        raise ValueError("choose at least one OK or NG object")
    both = sorted(set(ok) & set(ng))
    if both:
        raise ValueError(f"{', '.join(both)} cannot be both OK and NG")
    try:
        cams = sorted({int(c) for c in (cameras or [])})
    except (TypeError, ValueError):
        raise ValueError("cameras must be camera ids")
    conf = {"cameras": cams, "ok_classes": ok, "ng_classes": ng}
    reg = str(register_id or "").strip()
    if reg:
        row = _exec("SELECT cam_config FROM watcher_registry WHERE register_id=%s", (reg,), fetch="one")
        if not row or row[0] is None:
            raise ValueError(f"'{reg}' is not a camera station")
    else:
        # 4.0.420 — a neutral id (CAM-1, CAM-2, …), NOT derived from the name: the
        # name is free text the operator may change any time, in any language.
        used = {r[0] for r in (_exec("SELECT register_id FROM watcher_registry "
                                     "WHERE register_id LIKE %s", ("CAM-%",), fetch="all") or [])}
        # 4.0.441 — also ids that only remain in the HISTORY (a deleted station keeps its
        # metrics): reusing one made a new station inherit the deleted station's counts
        used |= {r[0] for r in (_exec("SELECT DISTINCT register_id FROM watcher_metrics "
                                      "WHERE register_id LIKE %s", ("CAM-%",), fetch="all") or [])}
        n = 1
        while f"CAM-{n}" in used:
            n += 1
        reg = f"CAM-{n}"
        _exec("INSERT INTO watcher_registry (register_id) VALUES (%s)", (reg,))
    _exec("UPDATE watcher_registry SET name=%s, cam_config=%s, wtype='camera', assigned=TRUE "
          "WHERE register_id=%s", (name, json.dumps(conf), reg))
    return {"ok": True, "register_id": reg, "camera_config": conf}


def _count_detections(conf: Dict[str, Any], t0: datetime, t1: datetime) -> tuple:
    cams = [str(c) for c in (conf.get("cameras") or [])]
    r = _exec("""
        SELECT COALESCE(SUM(CASE WHEN d->>'name' = ANY(%s::text[]) THEN 1 ELSE 0 END), 0),
               COALESCE(SUM(CASE WHEN d->>'name' = ANY(%s::text[]) THEN 1 ELSE 0 END), 0)
        FROM inference_results r
        CROSS JOIN LATERAL jsonb_array_elements(
          CASE WHEN jsonb_typeof(r.detections) = 'array' THEN r.detections ELSE '[]'::jsonb END) d
        WHERE r.time > %s AND r.time <= %s
          AND (%s OR substring(r.image_path from '_p[0-9]+_([0-9]+)\\.jpg$') = ANY(%s::text[]))
    """, (list(conf.get("ok_classes") or []), list(conf.get("ng_classes") or []),
          t0, t1, not cams, cams), fetch="one")
    return (int(r[0]), int(r[1])) if r else (0, 0)


def count_camera_stations() -> List[Dict[str, Any]]:
    """One counting pass: for every camera station, count the detections stored since
    the last pass (up to 1 min ago — the DB writer is asynchronous) and file them as a
    report. A new station starts from now (no back-fill); after a restart it resumes
    where it stopped, at most 1 h back."""
    with _count_lock:
        return _count_camera_stations()


def _count_camera_stations() -> List[Dict[str, Any]]:
    _ensure_schema()
    rows = _exec("SELECT register_id, cam_config, cam_last_ts FROM watcher_registry "
                 "WHERE cam_config IS NOT NULL", fetch="all") or []
    if not rows:
        return []
    t1 = _exec("SELECT NOW() - make_interval(secs => %s)", (CAMERA_COUNT_LAG_SEC,), fetch="one")[0]
    out = []
    for reg, conf, last in rows:
        # 4.0.462 — one station's failure (a statement timeout, a bad config) no longer stops
        # the pass: every station after it went uncounted
        try:
            conf = _as_dict(conf)
            if last is None:
                t0 = t1                                   # baseline: count from now on
            else:
                t0 = max(last, t1 - CAMERA_COUNT_MAX_CATCHUP)
            if t0 > t1:
                continue
            ok, ng = _count_detections(conf, t0, t1) if t0 < t1 else (0, 0)
            # claim the window first; if the station was deleted meanwhile, file nothing
            if not _exec("UPDATE watcher_registry SET cam_last_ts=%s WHERE register_id=%s "
                         "AND cam_config IS NOT NULL RETURNING register_id", (t1, reg), fetch="one"):
                continue
            ingest({"register_id": reg, "quantity": ok, "defect_quantity": ng,
                    "timestamp": t1.isoformat(), "extra_info": {"source": "camera"}})
            out.append({"register_id": reg, "ok": ok, "ng": ng,
                        "from": t0.isoformat(), "to": t1.isoformat()})
        except Exception as e:
            logger.warning("camera station %s: count failed (the others continue): %s", reg, e)
    return out


def start_camera_counter() -> None:
    """Start the once-a-minute camera-station counter (idempotent, daemon thread)."""
    global _counter_started
    if _counter_started:
        return
    _counter_started = True

    def _loop():
        time.sleep(30)
        while True:
            try:
                count_camera_stations()
            except Exception as e:
                logger.warning("camera station count failed: %s", e)
            time.sleep(CAMERA_COUNT_INTERVAL_SEC)

    threading.Thread(target=_loop, name="camera-station-counter", daemon=True).start()
    logger.info("camera-station counter started (every %ss)", CAMERA_COUNT_INTERVAL_SEC)


# --------------------------------------------------------------------------- #
# OEE history per shift (4.0.488)
# --------------------------------------------------------------------------- #
# Every OEE_SAMPLE_S the OEE so far in the running shift (start of shift → now) is stored for
# every line and station; once a shift has ended, its whole-shift value is stored as `final`.
# Nothing is stored while no shift times are set. Old shifts are NOT back-filled: names and
# lines belong to the moment they were recorded (a watcher may have been moved since).
OEE_SAMPLE_S = 300
OEE_FINAL_DELAY_S = 240            # late reports still land in the shift that just ended
OEE_SAMPLE_KEEP_DAYS = 90          # samples only; the final values are kept
_oee_lock = threading.Lock()
_oee_schema_ready = False


def _ensure_oee_schema() -> None:
    global _oee_schema_ready
    if _oee_schema_ready:
        return
    _exec("""
        CREATE TABLE IF NOT EXISTS watcher_oee_history (
            kind         TEXT NOT NULL,
            id           TEXT NOT NULL,
            shift_start  TIMESTAMPTZ NOT NULL,
            shift_end    TIMESTAMPTZ NOT NULL,
            ts           TIMESTAMPTZ NOT NULL,
            final        BOOLEAN NOT NULL DEFAULT FALSE,
            name         TEXT,
            ok           DOUBLE PRECISION,
            ng           DOUBLE PRECISION,
            availability DOUBLE PRECISION,
            performance  DOUBLE PRECISION,
            quality      DOUBLE PRECISION,
            oee          DOUBLE PRECISION,
            missing      JSONB,
            PRIMARY KEY (kind, id, shift_start, ts, final)
        );""")
    _exec("CREATE INDEX IF NOT EXISTS ix_watcher_oee_history_ts ON watcher_oee_history(ts);")
    _oee_schema_ready = True


def _store_oee(start: datetime, end: datetime, ts: datetime, final: bool) -> int:
    """Store the OEE of every line and station from `start` until `end` (final) / `ts`."""
    until = end if final else ts
    # the window is [start, until): compute_oee's upper bound is inclusive
    d = compute_lines(int(start.timestamp() * 1000), int(until.timestamp() * 1000) - 1)
    rows = []
    for ln in d["lines"]:
        sts = [s for s in ln["stations"] if s.get("samples")]
        if not sts:
            continue                                   # no report in this shift
        rows.append(("line", ln["terminal"], ln["name"], ln["output"], ln["ng"],
                     ln["availability"], ln["performance"], ln["quality"], ln["oee"], ln["missing"]))
        for s in sts:
            rows.append(("station", s["register_id"], s["name"], s["ok"], s["ng"],
                         s["availability"], s["performance"], s["quality"], s["oee"], None))
    for kind, rid, nm, ok, ng, a, p, q, o, miss in rows:
        _exec("INSERT INTO watcher_oee_history (kind, id, shift_start, shift_end, ts, final, name, ok, ng, "
              "availability, performance, quality, oee, missing) "
              "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) "
              "ON CONFLICT (kind, id, shift_start, ts, final) DO UPDATE SET shift_end=EXCLUDED.shift_end, "
              "name=EXCLUDED.name, ok=EXCLUDED.ok, ng=EXCLUDED.ng, availability=EXCLUDED.availability, "
              "performance=EXCLUDED.performance, quality=EXCLUDED.quality, oee=EXCLUDED.oee, missing=EXCLUDED.missing",
              (kind, rid, start, end, ts, final, nm, ok, ng, a, p, q, o,
               json.dumps(miss) if miss is not None else None))
    return len(rows)


def record_oee(now: Optional[datetime] = None) -> Dict[str, int]:
    """One pass: close every recorded shift that has ended, then sample the running one."""
    with _oee_lock:
        _ensure_schema()
        _ensure_oee_schema()
        now = now or datetime.now(timezone.utc)
        out = {"final": 0, "sample": 0}
        ended = _exec("SELECT DISTINCT shift_start, shift_end FROM watcher_oee_history h WHERE NOT final "
                      "AND shift_end <= %s AND NOT EXISTS (SELECT 1 FROM watcher_oee_history f WHERE f.final "
                      "AND f.shift_start = h.shift_start AND f.shift_end = h.shift_end) ORDER BY 1 LIMIT 10",
                      (now - timedelta(seconds=OEE_FINAL_DELAY_S),), fetch="all") or []
        for st, en in ended:
            out["final"] += _store_oee(st, en, en, True)
        cur = shift_info(now).get("current")
        if cur:
            ts = datetime.fromtimestamp(int(now.timestamp()) // OEE_SAMPLE_S * OEE_SAMPLE_S, timezone.utc)
            st = datetime.fromtimestamp(cur["start_ms"] / 1000.0, timezone.utc)
            if ts > st:
                out["sample"] = _store_oee(st, datetime.fromtimestamp(cur["end_ms"] / 1000.0, timezone.utc), ts, False)
        _exec("DELETE FROM watcher_oee_history WHERE NOT final AND ts < %s",
              (now - timedelta(days=OEE_SAMPLE_KEEP_DAYS),))
        return out


def oee_history(since_ms: Optional[int] = None, until_ms: Optional[int] = None,
                kind: Optional[str] = None, final: Optional[bool] = None) -> Dict[str, Any]:
    """Stored OEE: samples through each shift (final=False) and whole-shift values (final=True)."""
    _ensure_oee_schema()
    conds, params = ["TRUE"], []
    if since_ms:
        conds.append("ts >= to_timestamp(%s/1000.0)"); params.append(int(since_ms))
    if until_ms:
        conds.append("ts <= to_timestamp(%s/1000.0)"); params.append(int(until_ms))
    if kind:
        conds.append("kind=%s"); params.append(kind)
    if final is not None:
        conds.append("final=%s"); params.append(bool(final))
    rows = _exec("SELECT kind, id, name, shift_start, shift_end, ts, final, ok, ng, availability, performance, "
                 f"quality, oee, missing FROM watcher_oee_history WHERE {' AND '.join(conds)} "
                 "ORDER BY ts DESC, kind, id LIMIT 50000", tuple(params), fetch="all") or []
    ms = lambda t: int(t.timestamp() * 1000)
    return {"rows": [{"kind": r[0], "id": r[1], "name": r[2], "shift_start_ms": ms(r[3]), "shift_end_ms": ms(r[4]),
                      "ts_ms": ms(r[5]), "final": r[6], "ok": r[7], "ng": r[8], "availability": r[9],
                      "performance": r[10], "quality": r[11], "oee": r[12],
                      "missing": r[13] if isinstance(r[13], list) else []} for r in reversed(rows)]}


def start_oee_history(app=None) -> None:
    """Background thread: one record_oee() pass every OEE_SAMPLE_S."""
    def _loop():
        time.sleep(60)
        warned = 0.0
        while True:
            try:
                record_oee()
            except Exception as e:
                if time.time() - warned > 3600:
                    warned = time.time()
                    logger.warning("OEE history pass failed: %s", e)
            time.sleep(OEE_SAMPLE_S)
    threading.Thread(target=_loop, name="watcher-oee-history", daemon=True).start()
    if app is not None:                                # 4.0.492
        from services import line_metrics, notify
        line_metrics.start(app)
        notify.start(app)


# --------------------------------------------------------------------------- #
# shift-end report to Telegram / Bale (4.0.490)
# --------------------------------------------------------------------------- #


def _jalali(y: int, m: int, d: int) -> str:
    g = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]
    y2 = y + 1 if m > 2 else y
    days = 355666 + 365 * y + (y2 + 3) // 4 - (y2 + 99) // 100 + (y2 + 399) // 400 + d + g[m - 1]
    jy = -1595 + 33 * (days // 12053)
    days %= 12053
    jy += 4 * (days // 1461)
    days %= 1461
    if days > 365:
        jy += (days - 1) // 365
        days = (days - 1) % 365
    jm, jd = (1 + days // 31, 1 + days % 31) if days < 186 else (7 + (days - 186) // 30, 1 + (days - 186) % 30)
    return f"{jy:04d}/{jm:02d}/{jd:02d}"


def build_shift_report(start: datetime, end: datetime, lang: str = "fa") -> str:
    """The text of one finished shift, from its stored whole-shift values."""
    _ensure_oee_schema()
    from services.report_text import tx
    fa = lang != "en"
    T = lambda a, b: a if fa else b
    off = timedelta(minutes=get_shift_config()["tz_offset_minutes"])
    a, b = start.astimezone(timezone.utc) + off, end.astimezone(timezone.utc) + off
    q = ("SELECT id, name, ok, ng, availability, performance, quality, oee, missing FROM watcher_oee_history "
         "WHERE final AND kind='line' AND shift_start=%s AND shift_end=%s ORDER BY name")
    rows = _exec(q, (start, end), fetch="all") or []
    before = {r[0]: float(r[2] or 0) for r in (_exec(q, (start - (end - start), start), fetch="all") or [])}
    pct = lambda v: "—" if v is None else f"{v * 100:.1f}%"
    day = _jalali(a.year, a.month, a.day) if fa else f"{a:%Y-%m-%d}"
    out = [tx("title_shift", fa), tx("date_line", fa, day=day, **{"from": f"{a:%H:%M}", "to": f"{b:%H:%M}"}), ""]
    for rid, nm, ok, ng, av, pf, ql, oee, miss in rows:
        ok, ng = float(ok or 0), float(ng or 0)
        out.append(tx("watcher", fa, name=f"\u200e{nm}\u200e"))
        out.append(tx("sh_good", fa, good=f"{ok:,.0f}"))
        out.append(tx("sh_bad", fa, bad=f"{ng:,.0f}", percent=f"{ng / (ok + ng) * 100:.1f}%" if ok + ng > 0 else "—"))
        out.append(tx("sh_quality", fa, quality=pct(ql)))
        if before.get(rid):
            ch = (ok - before[rid]) / before[rid] * 100
            out.append(tx("against_shift", fa, change=f"{'▲' if ch >= 0 else '▼'} {abs(ch):.0f}%"))
        # an OEE with no target speed or stop time is only the quality: say so instead
        m = miss if isinstance(miss, list) else []
        lack = [tx(t, fa) for k, t in (("ideal_rate", "sh_target_speed"), ("downtime_percent", "sh_stop_time")) if k in m]
        out.append(tx("sh_oee", fa, oee=pct(oee)) if not lack else
                   tx("sh_oee_missing", fa, missing=T(" و ", " and ").join(lack)))
        out.append("")
    if not rows:
        out += [tx("sh_empty", fa), ""]
    try:
        from services import shift_report as sr
        cams = sr.camera_averages(start, end)
        if cams:
            tf = sum(c["frames"] for c in cams)
            out.append(tx("sh_cam_avg", fa, avg=f"{sum(c['avg'] * c['frames'] for c in cams) / max(1, tf):.1f}"))
        out.append("")
    except Exception as e:
        logger.warning("shift report: camera part skipped: %s", e)
    try:
        from services import notify as nt
        rc = nt.rule_counts(start, end)
        if rc:
            out.append(tx("events", fa))
            out += nt.rule_lines(rc, fa) + [""]
    except Exception as e:
        logger.warning("shift report: rules skipped: %s", e)
    try:
        from services import line_reports as lr
        sl = [(x[0], nm, x) for reg, nm in lr.watchers() for x in lr.stops(reg, start, end)]
        if sl:
            from services.notify import settings
            sm, top = lr.stop_min(), settings()["max_list"]
            out.append(tx("stops_head", fa, stop_min=sm))
            for _t, nm, (f, t, zero) in sorted(sl, key=lambda q: q[0])[:top]:
                out.append(tx("stop_line", fa, name=lr.ltr(nm), minutes=f"{(t - f).total_seconds() / 60:.0f}",
                              **{"from": f"{f.astimezone(timezone.utc) + off:%H:%M}", "to": f"{t.astimezone(timezone.utc) + off:%H:%M}"})
                           + ("" if zero else tx("stop_no_data", fa)))
            out.append("")
    except Exception as e:
        logger.warning("shift report: stops skipped: %s", e)
    seen = {r[0] for r in (_exec("SELECT DISTINCT id FROM watcher_oee_history WHERE final AND kind='station' "
                                 "AND shift_start=%s AND shift_end=%s", (start, end), fetch="all") or [])}
    silent = [r[1] or r[0] for r in (_exec("SELECT register_id, name FROM watcher_registry WHERE assigned "
                                           "ORDER BY name", fetch="all") or []) if r[0] not in seen]
    if silent:
        out.append(tx("sh_silent", fa, names=T("، ", ", ").join(silent)))
    return "\n".join(out).strip()


def shift_table(start: datetime, end: datetime) -> Optional[bytes]:
    """OEE per line and the average detections per camera, as one picture."""
    from services import shift_report as sr
    off = timedelta(minutes=get_shift_config()["tz_offset_minutes"])
    pct = lambda v: "-" if v is None else f"{v * 100:.1f}%"
    rows = _exec("SELECT name, ok, ng, availability, performance, quality, oee, missing FROM watcher_oee_history "
                 "WHERE final AND kind='line' AND shift_start=%s AND shift_end=%s ORDER BY name", (start, end), fetch="all") or []
    lines = []
    for nm, ok, ng, a, p, q, o, miss in rows:
        m = miss if isinstance(miss, list) else []
        lines.append({"name": nm, "ok": float(ok or 0), "ng": float(ng or 0),
                      "a": "-" if "downtime_percent" in m else pct(a), "p": "-" if "ideal_rate" in m else pct(p),
                      "q": pct(q), "oee": "-" if ("downtime_percent" in m or "ideal_rate" in m) else pct(o)})
    a, b = start.astimezone(timezone.utc) + off, end.astimezone(timezone.utc) + off
    return sr.table_png(f"OEE  {a:%Y-%m-%d}  {a:%H:%M} - {b:%H:%M}", lines, sr.camera_averages(start, end)) or None
