"""4.0.492 — line / watcher values for the rule editor.

A rule may test a LINE or a WATCHER instead of an object in the picture:
    {"object": "@watcher:<register_id>" | "@line:<terminal register_id>",
     "condition": "line_metric", "metric": <METRICS>, "op": "greater|less|equal",
     "value": <number>, "window": <minutes> | "shift"}
The evaluator runs on every frame, so it must never touch the database: refresh() computes
the values the enabled rules need about every 20 s in the background and check() only reads
them. No value, or one older than STALE_S = the rule does not match (never "0").
"""
from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

METRICS = {"good": "", "bad": "", "total": "", "waste_pct": "%", "quality_pct": "%", "oee_pct": "%",
           "speed": "/min", "stop_min": "min", "silent_min": "min", "off_min": "min"}
LABELS = {"good": "Good count", "bad": "Bad count", "total": "Total count", "waste_pct": "Waste", "quality_pct": "Quality",
          "oee_pct": "OEE", "speed": "Speed", "stop_min": "Idle time", "silent_min": "No data", "off_min": "Off"}
OPS = {"greater": ">", "less": "<", "equal": "="}
WINDOWED = {"good", "bad", "total", "waste_pct", "quality_pct", "oee_pct", "speed"}
STALE_S = 120
MAX_WINDOW = 1440

_vals: Dict[tuple, Tuple[Optional[float], float]] = {}
_lock = threading.Lock()


def stable_id(p: Dict[str, Any]) -> str:
    """4.0.494 — a procedure made through the API has no id: derive one from its name, the same
    everywhere (editor, notifications, rule events), so saving it later does not change it."""
    if p.get("id"):
        return str(p["id"])
    import hashlib
    return "proc_n" + hashlib.sha1(str(p.get("name") or "").encode("utf-8")).hexdigest()[:11]


def with_ids(procs) -> List[Dict[str, Any]]:
    """Copies with an id each; two nameless twins get different ones."""
    out, seen = [], set()
    for p in procs or []:
        if not isinstance(p, dict):
            continue
        i = base = stable_id(p)
        n = 2
        while i in seen:
            i, n = f"{base}_{n}", n + 1
        seen.add(i)
        out.append(dict(p, id=i))
    return out


def is_metric(rule: Any) -> bool:
    return isinstance(rule, dict) and rule.get("condition") == "line_metric"


def target_of(rule: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    o = str(rule.get("object") or "")
    for k in ("watcher", "line", "camera"):
        if o.startswith(f"@{k}:") and o[len(k) + 2:]:
            return k, o[len(k) + 2:]
    return None


def _key(rule: Dict[str, Any]) -> Optional[tuple]:
    t = target_of(rule)
    m = rule.get("metric")
    if not t or m not in METRICS or (t[0] == "camera") != (m == "off_min"):
        return None
    w = rule.get("window", 60)
    if m not in WINDOWED:
        w = 0
    elif w != "shift":
        try:
            w = max(1, min(MAX_WINDOW, int(float(w))))
        except (TypeError, ValueError):
            w = 60
    return t[0], t[1], m, w


def clean_rule(r: Dict[str, Any], where: str) -> None:
    """Validate + normalise one line / watcher rule in place (ValueError = refuse the save)."""
    if target_of(r) is None:
        raise ValueError(f"{where}: choose a line, a watcher or a camera")
    if r.get("metric") not in METRICS or (target_of(r)[0] == "camera") != (r["metric"] == "off_min"):
        raise ValueError(f"{where}: unknown value '{r.get('metric')}'")
    if r.get("op") not in OPS:
        raise ValueError(f"{where}: comparison must be above, below or equal")
    try:
        v = float(r.get("value"))
    except (TypeError, ValueError):
        raise ValueError(f"{where}: the limit must be a number")
    if v != v or v in (float("inf"), float("-inf")):
        raise ValueError(f"{where}: the limit must be a number")
    # "stopped / silent for more than 0" is true on every pass
    if r["metric"] in ("stop_min", "silent_min", "off_min") and r["op"] != "less" and v < 1:
        raise ValueError(f"{where}: the time must be at least 1 minute")
    r["value"] = v
    w = r.get("window", 60)
    if w != "shift":
        try:
            w = int(float(w))
        except (TypeError, ValueError):
            raise ValueError(f"{where}: the period must be minutes or 'shift'")
        if not 1 <= w <= MAX_WINDOW:
            raise ValueError(f"{where}: the period must be 1 to {MAX_WINDOW} minutes")
    r["window"] = w


def check(rule: Dict[str, Any]) -> bool:
    v = current(rule)
    if v is None:
        return False
    lim, op = float(rule.get("value") or 0), rule.get("op")
    return v > lim if op == "greater" else v < lim if op == "less" else v == lim if op == "equal" else False


def current(rule: Dict[str, Any]) -> Optional[float]:
    k = _key(rule)
    x = _vals.get(k) if k else None
    return x[0] if x and time.time() - x[1] <= STALE_S else None


def detail(rule: Dict[str, Any]) -> str:
    v, t = current(rule), target_of(rule)
    u = METRICS.get(rule.get("metric"), "")
    f = lambda n: "?" if n is None else f"{n:,.1f}".rstrip("0").rstrip(".")
    u = u if u in ("%", "/min") else (" " + u if u else "")
    return f"{name_of(*t) if t else '?'}: {LABELS.get(rule.get('metric'), '?')} {f(v)}{u} {OPS.get(rule.get('op'), '?')} {f(rule.get('value'))}{u}"


def targets() -> Dict[str, List[Dict[str, str]]]:
    """Watchers and lines to choose from."""
    from services import watcher_metrics as wm
    wm._ensure_schema()
    ws = wm._exec("SELECT register_id, COALESCE(name, register_id) FROM watcher_registry ORDER BY 2", fetch="all") or []
    name, _n, _f, groups, txt = wm._line_graph()
    lines = [{"id": t, "name": wm._line_name_of(t, m, txt) or " → ".join(name.get(r, r) for r in m)} for t, m in groups.items()]
    cams = []
    try:
        import config as _cfg
        cams = sorted(({"id": str(int(k)), "name": (c or {}).get("name") or f"Camera {k}"}
                       for k, c in ((_cfg.load_service_config() or {}).get("cameras") or {}).items() if str(k).isdigit()), key=lambda c: int(c["id"]))
    except Exception as e:
        logger.info("camera names: %s", e)
    return {"watchers": [{"id": r[0], "name": r[1]} for r in ws], "lines": sorted(lines, key=lambda x: x["name"].lower()), "cameras": cams}


_cam_seen: Dict[str, float] = {}


def cameras_off() -> Dict[str, float]:
    """Minutes every camera has been without a new picture (0 = fine)."""
    import json
    import urllib.request
    with urllib.request.urlopen("http://127.0.0.1:5050/api/cameras", timeout=15) as r:
        cams = json.load(r)
    out, t = {}, time.time()
    for c in cams if isinstance(cams, list) else []:
        k, age = str(c.get("id")), c.get("last_frame_age_s")
        if c.get("connected") and (age is None or age < 60):
            _cam_seen.pop(k, None)
            out[k] = 0.0
            continue
        first = _cam_seen.setdefault(k, t)                # no picture since MVE started: count from the first look
        out[k] = max((age or 0) / 60.0, (t - first) / 60.0)
    return out


_names: Dict[str, str] = {}


def name_of(kind: str, ident: str) -> str:
    return _names.get(f"{kind}:{ident}", ident)


def _members(kind: str, ident: str) -> Tuple[List[str], str]:
    """(all stations, last station) of the target."""
    if kind == "watcher":
        return [ident], ident
    from services import watcher_metrics as wm
    groups = wm._line_graph()[3]
    return list(groups.get(ident) or []), ident


def compute(kind: str, ident: str, metric: str, window, now: Optional[datetime] = None) -> Optional[float]:
    from services import watcher_metrics as wm
    now = now or datetime.now(timezone.utc)
    mem, last = _members(kind, ident)
    if not mem:
        return None                                     # the line / watcher is gone
    if metric in ("stop_min", "silent_min"):
        a = now - timedelta(days=2)
        heard = wm._exec("SELECT MAX(ts) FROM watcher_metrics WHERE register_id=%s AND ts > %s", (last, a), "one")[0]
        if heard is None:
            # silent for 2 days or more; "stopped" is unknown
            ever = wm._exec("SELECT MAX(ts) FROM watcher_metrics WHERE register_id=%s", (last,), "one")[0]
            return (now - ever).total_seconds() / 60 if metric == "silent_min" and ever else None
        sil = max(0.0, (now - heard).total_seconds() / 60)
        if metric == "silent_min":
            return sil
        from services.notify import settings
        if sil >= settings()["silent_min"]:
            return None                                 # not heard: cannot say that it stopped
        pos = wm._exec("SELECT MAX(ts) FROM watcher_metrics WHERE register_id=%s AND ts > %s AND "
                       "COALESCE(quantity,0) + COALESCE(defect_quantity,0) > 0", (last, a), "one")[0]
        return max(0.0, (now - pos).total_seconds() / 60) if pos else 2880.0
    if window == "shift":
        cur = wm.shift_info(now).get("current")
        if not cur:
            return None
        a = datetime.fromtimestamp(cur["start_ms"] / 1000.0, timezone.utc)
    else:
        a = now - timedelta(minutes=window)
    if metric == "oee_pct":
        ms0, ms1 = int(a.timestamp() * 1000), int(now.timestamp() * 1000)
        if kind == "watcher":
            o = wm.compute_oee(ident, ms0, ms1).get("oee")
        else:
            o = next((l["oee"] for l in wm.compute_lines(ms0, ms1)["lines"] if l["terminal"] == ident), None)
        return o * 100 if o is not None else None
    good = bad = 0.0
    n = 0
    for r in mem:
        okf, ngf = wm._factors(r)
        q, d, c = wm._exec("SELECT COALESCE(SUM(GREATEST(quantity,0)),0), COALESCE(SUM(GREATEST(defect_quantity,0)),0), COUNT(*) "
                           "FROM watcher_metrics WHERE register_id=%s AND ts >= %s AND ts <= %s", (r, a, now), "one")
        n += int(c)
        bad += float(d) * ngf
        if r == last:
            good = float(q) * okf
    if n == 0:
        return None                                     # nothing received: unknown, not zero
    tot = good + bad
    if metric == "good":
        return good
    if metric == "bad":
        return bad
    if metric == "total":
        return tot
    if metric == "speed":
        return tot / max(1 / 60, (now - a).total_seconds() / 60)
    if tot <= 0:
        return None
    return (bad if metric == "waste_pct" else good) / tot * 100


def refresh(procedures) -> int:
    """Compute every value the enabled rules need."""
    keys = {k for p in procedures or [] if isinstance(p, dict) and p.get("enabled")
            for r in (p.get("rules") or []) if is_metric(r) for k in [_key(r)] if k}
    if not keys:
        _vals.clear()
        return 0
    with _lock:
        try:
            t = targets()
            _names.update({f"watcher:{x['id']}": x["name"] for x in t["watchers"]})
            _names.update({f"line:{x['id']}": x["name"] for x in t["lines"]})
            _names.update({f"camera:{x['id']}": x["name"] for x in t["cameras"]})
        except Exception as e:
            logger.info("line names: %s", e)
        off = None
        if any(k[0] == "camera" for k in keys):
            try:
                off = cameras_off()
            except Exception as e:
                logger.warning("camera state failed: %s", e)
        for k in keys:
            if k[0] == "camera":
                if off is not None:
                    _vals[k] = (off.get(k[1]), time.time())
                continue
            try:
                _vals[k] = (compute(*k), time.time())
            except Exception as e:
                logger.warning("line value %s failed: %s", k, e)     # the old value goes stale by itself
        for k in [k for k in _vals if k not in keys]:
            _vals.pop(k, None)
    return len(keys)


_procs = None
_started = False


def start(app) -> None:
    global _started
    if _started:
        return
    _started = True

    def _loop():
        time.sleep(20)
        while True:
            try:
                refresh((getattr(app.state, "timeline_config", None) or {}).get("procedures") or [])
            except Exception as e:
                logger.warning("line values pass failed: %s", e)
            time.sleep(20)
    threading.Thread(target=_loop, name="line-values", daemon=True).start()
