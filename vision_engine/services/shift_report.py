"""Reading the stored frames for the rules, and the pictures of the reports.

New frames are checked against the procedures with the SAME function the live path uses (no
side effects), one capture (all cameras of one moment) at a time; runs of matches become rule
events (services/notify.py). A procedure none of whose cameras delivered a frame in that
capture is skipped: a camera that is off is not "0 objects on the line"."""
from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

LAG_S = 150                 # rows are written a little after the capture
MAX_SPAN_S = 900            # one pass looks at most this far (a backlog is caught up over several)
MAX_PHOTOS = 4

_FN = re.compile(r"(\d{4})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{1,6})[^/]*_(\d+)\.jpg$")
_ready = False


def _x(sql, params=(), fetch=None):
    from services.watcher_metrics import _exec
    return _exec(sql, params, fetch)


def ensure_schema() -> None:
    global _ready
    if _ready:
        return
    _x("CREATE TABLE IF NOT EXISTS shift_alert_cursor (id INTEGER PRIMARY KEY, ts TIMESTAMPTZ NOT NULL);")
    _ready = True


def parse_path(path: str) -> Optional[Tuple[str, datetime, int]]:
    """(capture key, capture time UTC, camera id) from a stored frame path."""
    m = _FN.search(path or "")
    if not m:
        return None
    y, mo, d, h, mi, s, us = (int(m.group(i)) for i in range(1, 8))
    try:
        t = datetime(y, mo, d, h, mi, s, int(str(m.group(7)).ljust(6, "0")[:6]), tzinfo=timezone.utc)
    except ValueError:
        return None
    return path.rsplit("_", 1)[0], t, int(m.group(8))


def _score(proc: Dict[str, Any], dets: List[dict]) -> float:
    """How far beyond its limit a count rule is (1 = at the limit)."""
    best = 1.0
    for r in proc.get("rules") or []:
        c = r.get("condition")
        if c not in ("count_greater", "count_less"):
            continue
        mc = float(r.get("min_confidence") or 0) / 100.0
        n = sum(1 for d in dets if d.get("name") == r.get("object") and d.get("confidence", 0) >= mc)
        lim = float(r.get("count") or 0)
        if n > lim if c == "count_greater" else n < lim:
            best = max(best, (n + 1.0) / (lim + 1.0) if c == "count_greater" else (lim + 1.0) / (n + 1.0))
    return best


def matches_of(frames: Dict[int, Tuple[str, List[dict]]], procedures) -> List[tuple]:
    """Every rule one capture {camera: (image path, detections)} matches:
    (procedure, reason, score, [image paths, the telling one first])."""
    from services.detection import evaluate_eject_from_detections
    out = []
    for p in procedures or []:
        if not p.get("enabled") or not p.get("rules"):
            continue
        cams = [c for c in (p.get("cameras") or list(frames)) if c in frames]
        if not cams or all(r.get("condition") == "line_metric" for r in p["rules"]):
            continue                                    # no frame needed: notify.metric_pass
        dets = [d for c in cams for d in frames[c][1]]
        # the live function answers "no" to an empty list; a placeholder lets "fewer than N" see 0
        # asked as "notify": only the question whether it matches, whatever its action is
        hit, why = evaluate_eject_from_detections(dets or [{"name": "", "confidence": 0, "_cam": cams[0]}],
                                                  [dict(p, action="notify")], side_effects=False, include_notify=True)
        if not hit:
            continue
        few = any(r.get("condition") == "count_less" for r in p["rules"])
        # 4.0.522 — the picture of the camera that saw it: a camera that matches the rule on its own
        # first, then the one with most of the rule's objects. Counting every detection put the
        # camera with most film edges and dye lines first (razin: "Stain" sent a picture of no stain).
        objs = {str(r.get("object") or "").upper() for r in p["rules"]}

        def _telling(c):
            own = frames[c][1]
            alone = evaluate_eject_from_detections(own or [{"name": "", "confidence": 0, "_cam": c}],
                                                   [dict(p, action="notify")], side_effects=False, include_notify=True)[0]
            n = sum(1 for d in own if str(d.get("name") or "").upper() in objs)
            return (0 if alone else 1, n if few else -n)
        order = sorted(cams, key=_telling)
        out.append((p, why[0].split(": ", 1)[-1] if why else "", _score(p, dets), [frames[c][0] for c in order[:6]]))
    return out


def collect(procedures, start: datetime, now: Optional[datetime] = None) -> int:
    """Rule events of the frames captured since the last pass (from `start` on); returns the captures read."""
    ensure_schema()
    now = now or datetime.now(timezone.utc)
    cur = _x("SELECT ts FROM shift_alert_cursor WHERE id=1", fetch="one")
    t0 = max(start, cur[0].astimezone(timezone.utc)) if cur else start
    t1 = min(now - timedelta(seconds=LAG_S), t0 + timedelta(seconds=MAX_SPAN_S))
    if t1 <= t0:
        return 0
    rows = _x("SELECT image_path, detections FROM inference_results WHERE time >= %s AND time <= %s",
              (t0 - timedelta(seconds=10), t1 + timedelta(seconds=LAG_S)), "all") or []
    caps: Dict[str, Tuple[datetime, Dict[int, Tuple[str, List[dict]]]]] = {}
    for path, dets in rows:
        p = parse_path(path)
        if not p or not (t0 <= p[1] < t1):
            continue
        ds = [d for d in dets if isinstance(d, dict)] if isinstance(dets, list) else []
        for d in ds:
            d.setdefault("_cam", p[2])
        caps.setdefault(p[0], (p[1], {}))[1][p[2]] = (path, ds)
    from services import line_metrics
    from services.notify import record_match, settings
    EVENT_GAP_S = settings()["event_end_min"] * 60      # 4.0.501 — the operator's "rule ended after"
    fresh = (now - t1).total_seconds() <= 600          # line / watcher values are "now": no use on old frames
    procs = procedures if fresh else [q for q in procedures or [] if not any(line_metrics.is_metric(r) for r in q.get("rules") or [])]
    runs: Dict[str, list] = {}                          # one DB write per run of matches, not per frame

    def flush(r):
        record_match(r[0], r[1], r[4], r[5], r[6], EVENT_GAP_S, last=r[2], n=r[3])
    for t, frames in sorted(caps.values(), key=lambda v: v[0]):
        for q, why, sc, imgs in matches_of(frames, procs):
            k = line_metrics.stable_id(q)
            r = runs.get(k)
            if r and (t - r[2]).total_seconds() <= EVENT_GAP_S:
                r[2], r[3] = t, r[3] + 1
                if sc > r[5]:
                    r[4], r[5], r[6] = why, sc, imgs
                continue
            if r:
                flush(r)
            runs[k] = [q, t, t, 1, why, sc, imgs]
    for r in runs.values():
        flush(r)
    _x("INSERT INTO shift_alert_cursor (id, ts) VALUES (1, %s) ON CONFLICT (id) DO UPDATE SET ts=EXCLUDED.ts", (t1,))
    return len(caps)


def collected_until() -> Optional[datetime]:
    ensure_schema()
    r = _x("SELECT ts FROM shift_alert_cursor WHERE id=1", fetch="one")
    return r[0] if r else None


def top_images(start: datetime, end: datetime, n: Optional[int] = None, skip_live: bool = True) -> List[dict]:
    """The worst picture of each of the rules that went furthest beyond their limit.
    4.0.522 — not of a rule whose own alert already sent its picture when it happened."""
    from services.notify import _schema, settings, live_picture_rules
    _schema()
    n = min(settings()["max_pictures"], MAX_PHOTOS if n is None else n)
    rows = _x("SELECT DISTINCT ON (pid) name, reason, score, started, last, images, pid FROM rule_events "
              "WHERE started >= %s AND started < %s AND jsonb_array_length(COALESCE(images, '[]'::jsonb)) > 0 "
              "ORDER BY pid, score DESC NULLS LAST", (start, end), "all") or []
    sent = live_picture_rules() if skip_live else set()
    rows = [r for r in rows if r[6] not in sent]
    rows.sort(key=lambda r: -(r[2] or 0))
    return [{"name": r[0], "reason": r[1], "started": r[3], "ts": r[4], "path": r[5][0]} for r in rows[:n]]


def camera_averages(start: datetime, end: datetime) -> List[dict]:
    """Average detections per frame of every camera in the shift."""
    import config as _cfg
    names = {int(k): (c or {}).get("name") for k, c in ((_cfg.load_service_config() or {}).get("cameras") or {}).items()
             if str(k).isdigit()}
    rows = _x("SELECT substring(image_path from '_([0-9]+)\\.jpg$')::int AS cam, AVG(detection_count), MAX(detection_count), COUNT(*) "
              "FROM inference_results WHERE time >= %s AND time < %s AND image_path ~ '_[0-9]+\\.jpg$' GROUP BY cam",
              (start, end), "all") or []
    return sorted(({"name": names.get(c) or f"Camera {c}", "avg": float(a or 0), "max": int(m or 0), "frames": int(k)}
                   for c, a, m, k in rows), key=lambda r: r["name"])


def _asc(s: Any) -> str:
    return re.sub(r"[^\x20-\x7e]", "?", str(s))


def table_png(title: str, lines: List[dict], cams: List[dict]) -> bytes:
    """The OEE table and the camera averages as one picture."""
    import cv2
    import numpy as np
    W, rh = 1000, 40
    per = (len(cams) + 1) // 2
    H = 150 + rh * (len(lines) + 1) + (110 + rh * (per + 1) if cams else 0)
    im = np.full((H, W, 3), 255, np.uint8)
    F = cv2.FONT_HERSHEY_SIMPLEX
    put = lambda t, x, y, s=0.62, c=(40, 40, 40), w=1: cv2.putText(im, _asc(t), (x, y), F, s, c, w, cv2.LINE_AA)
    put(title, 24, 44, 0.85, (20, 20, 20), 2)
    y = 100
    X = [24, 300, 440, 560, 660, 760, 870]
    cv2.rectangle(im, (12, y - 28), (W - 12, y + 10), (235, 228, 220), -1)
    for t, x in zip(("Line", "OK", "NG", "A", "P", "Q", "OEE"), X):
        put(t, x, y, 0.62, (20, 20, 20), 2)
    for r in lines:
        y += rh
        for t, x in zip((r["name"], f"{r['ok']:,.0f}", f"{r['ng']:,.0f}", r["a"], r["p"], r["q"], r["oee"]), X):
            put(t, x, y)
        cv2.line(im, (12, y + 12), (W - 12, y + 12), (225, 225, 225), 1)
    if cams:
        y += 70
        put("Average detections per picture", 24, y, 0.7, (20, 20, 20), 2)
        y0 = y + 14
        for i, c in enumerate(cams):
            x = 24 if i < per else 520
            yy = y0 + rh * (i % per + 1)
            put(c["name"], x, yy)
            put(f"{c['avg']:.1f}", x + 250, yy, 0.62, (150, 70, 0), 2)
            put(f"max {c['max']}", x + 340, yy, 0.55, (110, 110, 110))
    ok, buf = cv2.imencode(".png", im)
    return buf.tobytes() if ok else b""


def photo_bytes(path: str) -> Optional[bytes]:
    """The stored frame with thin boxes (4.0.491: the dashboard's thick, named boxes hid a
    crowded picture completely)."""
    try:
        import os
        import cv2
        root = os.path.realpath("raw_images")
        full = os.path.realpath(path if path.startswith("raw_images/") else os.path.join("raw_images", path))
        if not full.startswith(root + os.sep) or not os.path.exists(full):
            return None
        im = cv2.imread(full)
        if im is None:
            return None
        p = parse_path(path)
        row = _x("SELECT detections FROM inference_results WHERE image_path=%s AND time BETWEEN %s AND %s LIMIT 1",
                 (path, p[1] - timedelta(seconds=10), p[1] + timedelta(seconds=300)), "one") if p else None
        for d in (row[0] if row and isinstance(row[0], list) else []):
            if isinstance(d, dict) and "xmin" in d and float(d.get("confidence") or 0) >= 0.5:
                cv2.rectangle(im, (int(d["xmin"]), int(d["ymin"])), (int(d["xmax"]), int(d["ymax"])), (0, 0, 255), 1)
        ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])
        return buf.tobytes() if ok else None
    except Exception as e:
        logger.info("shift report: picture skipped (%s): %s", path, e)
        return None
