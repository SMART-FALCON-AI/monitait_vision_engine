"""4.0.517 — the shipment report.

When a rule that closes the shipment (Process tab, action "Close shipment") has its 🔔 Notify
on, the result of the shipment it just closed goes to the rule's channels: times, length,
quality score and status, detections and the classes found most. It replaces the plain
"🔔 rule name" message for that rule. Its words are in report_text (group "shipment"), editable
in Advanced -> Reports and channels -> Report text. Sent once per shipment (notify_sent)."""
from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

from services import line_reports as lr
from services.report_text import tx, trend

logger = logging.getLogger(__name__)

WAIT_S = 20          # the last frames of the closed shipment are still being stored and scored
TOP = 8              # the most objects listed under "Found most"
STATUS = {"RELEASE": "shp_release", "RE-INSPECT": "shp_reinspect", "HOLD": "shp_hold"}


def is_close_rule(p: Dict[str, Any]) -> bool:
    return str(p.get("action") or "").strip().lower() == "shipment_close"


def _n(x: Any, nd: int = 0) -> str:
    try:
        return f"{float(x):,.{nd}f}"
    except (TypeError, ValueError):
        return "—"


def _ts(v: Any) -> Optional[datetime]:
    if not v:
        return None
    try:
        t = v if isinstance(v, datetime) else datetime.fromisoformat(str(v))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def shown(proc: Optional[Dict[str, Any]] = None):
    """4.0.519 — which objects the report and its chart show: the rule's own choice
    (notify.report_classes), else every object except the Parent ones (e.g. the fabric itself,
    found in every picture, which says nothing)."""
    pick = {str(c) for c in ((proc or {}).get("notify") or {}).get("report_classes") or []}
    if pick:
        return lambda c: c in pick
    try:
        from config import load_service_config
        parents = set(((load_service_config() or {}).get("image_processing") or {}).get("parent_object_list") or [])
    except Exception:
        parents = set()
    return lambda c: bool(c) and not c.startswith("_") and c not in parents


def previous_score(shipment: str, start: Optional[datetime]) -> Optional[float]:
    """4.0.520 — the score of the shipment that finished just before this one started."""
    from services import notify
    if start is None:
        return None
    try:
        r = notify._x("""SELECT score FROM shipment_summary WHERE shipment <> %s AND score IS NOT NULL AND score > 0
                         AND t_stop <= %s ORDER BY t_stop DESC LIMIT 1""", (shipment, start + timedelta(minutes=2)), "one")
    except Exception:
        return None
    return float(r[0]) if r and r[0] is not None else None


def class_counts(shipment: str) -> Dict[str, int]:
    """How many times each object was found in the whole shipment."""
    from services import notify
    rows = notify._x("""SELECT d->>'name', COUNT(*) FROM inference_results r, LATERAL jsonb_array_elements(r.detections) d
                        WHERE r.shipment = %s GROUP BY 1""", (shipment,), "all") or []
    return {str(k): int(n) for k, n in rows if k}


def text(shipment: str, rule: str, fa: bool, keep=None) -> str:
    """The report of one shipment, from its stored summary (reset-safe length) and its score."""
    from routers.timeline import _compute_quality_payload
    from services import notify
    from services import shipment_stats as ss
    keep = keep or shown()
    q = _compute_quality_payload(shipment, "90d") or {}
    s = ss.get_shipment_span(shipment) or {}
    raw = (ss.get_length_raw_map([shipment]) or {}).get(shipment)
    if raw is None:
        raw = s.get("enc_span") if s.get("enc_span") is not None else q.get("encoder_span")
    upu, unit = ss._units_per_unit()

    out = [tx("shp_title", fa, shipment=lr.ltr(shipment))]
    a, b = _ts(q.get("first_ts")), _ts(q.get("last_ts"))
    if a and b:
        out.append(tx("shp_time", fa, **{"from": f"{notify._local(a):%H:%M}", "to": f"{notify._local(b):%H:%M}",
                                          "minutes": _n((b - a).total_seconds() / 60)}))
    if raw:
        if upu > 0:
            out.append(tx("shp_length", fa, length=_n(float(raw) / upu, 1), unit=lr.ltr(unit)))
        else:
            out.append(tx("shp_length", fa, length=_n(raw), unit=tx("shp_pulses", fa)))
        mins = (b - a).total_seconds() / 60 if a and b else 0
        if mins >= 1:                                       # 4.0.536 — average speed = length / time
            ln = float(raw) / upu if upu > 0 else float(raw)
            out.append(tx("shp_speed", fa, speed=_n(ln / mins, 1),
                          unit=lr.ltr(unit) if upu > 0 else tx("shp_pulses", fa)))
    score = s.get("score") if s.get("score") is not None else q.get("score")
    if score is not None:
        out.append(tx("shp_score", fa, score=_n(score, 1)))
        prev = previous_score(shipment, a)
        if prev:                                            # 4.0.520 — against the shipment before
            ch = (float(score) - prev) / prev * 100
            out.append(tx("shp_against", fa, change="=" if abs(ch) < 0.05 else f"{trend(ch > 0)} {abs(ch):.1f}%"))
    verdict = s.get("verdict") or q.get("verdict") or ""
    out.append(tx("shp_status", fa, status=tx(STATUS.get(verdict, "shp_pending"), fa)))
    try:
        cnt = {k: v for k, v in class_counts(shipment).items() if keep(k) and v}
    except Exception as e:
        logger.warning("shipment report counts for %s failed: %s", shipment, e)
        cnt = {}
    out.append(tx("shp_detections", fa, count=_n(sum(cnt.values()))))
    top = sorted(cnt.items(), key=lambda kv: -kv[1])[:TOP]
    if top:
        out.append(tx("shp_defects_head", fa))
        out += [tx("shp_defect_line", fa, name=lr.ltr(k), count=_n(v)) for k, v in top]
    if rule:
        out.append(tx("shp_rule", fa, rule=lr.ltr(rule)))
    return "\n".join(out)


# 4.0.518 — the chart of the shipment, like "Camera × encoder" in the Charts tab: one row per
# camera, the length along the roll across, a dot per detection coloured by class.
PER_CLASS, MAX_DOTS, MAX_FRAMES = 1500, 8000, 60000
COLORS = [(255, 160, 80), (99, 99, 255), (86, 205, 255), (192, 192, 75), (255, 102, 153), (64, 159, 255),
          (207, 207, 207), (150, 230, 120), (180, 120, 230), (90, 90, 200)]          # BGR


def chart_png(shipment: str, keep=None) -> Optional[bytes]:
    """PNG of the shipment's detections by camera and position, None when there is nothing."""
    import cv2
    import numpy as np
    from services import notify
    from services import shipment_stats as ss
    rows = notify._x(
        """WITH f AS (SELECT time, encoder_value, detections, image_path FROM inference_results
                      WHERE shipment = %s AND encoder_value IS NOT NULL ORDER BY time DESC LIMIT %s),
                e AS (SELECT f.encoder_value AS enc,
                             COALESCE((d->>'_cam')::int, substring(f.image_path from '_([0-9]+)\\.jpg$')::int, 0) AS cam,
                             d->>'name' AS cls,
                             ROW_NUMBER() OVER (PARTITION BY d->>'name' ORDER BY f.time DESC) AS rn
                      FROM f, LATERAL jsonb_array_elements(f.detections) d
                      WHERE COALESCE(d->>'name', '') !~ '^_')
           SELECT enc, cam, cls FROM e WHERE rn <= %s LIMIT %s""",
        (shipment, MAX_FRAMES, PER_CLASS, MAX_DOTS), "all") or []
    keep = keep or shown()
    rows = [(float(e), int(c), str(k)) for e, c, k in rows if e is not None and k and keep(str(k))]
    if not rows:
        return None
    enc = np.array([r[0] for r in rows])
    lo, hi = float(np.percentile(enc, 1)), float(np.percentile(enc, 99))   # a stray jump must not squash the chart
    if hi <= lo:
        lo, hi = float(enc.min()), float(enc.max()) + 1.0
    upu, unit = ss._units_per_unit()
    scale = upu if upu > 0 else 1.0
    unit = (unit if unit.isascii() else "units") if upu > 0 else "pulses"
    cams = sorted({r[1] for r in rows})
    count: Dict[str, int] = {}
    for r in rows:
        count[r[2]] = count.get(r[2], 0) + 1
    order = sorted(count, key=lambda k: -count[k])
    color = {k: COLORS[i % len(COLORS)] for i, k in enumerate(order)}

    W, lane, L, R, T = 1200, 56, 90, 24, 56
    leg_rows = (len(order) + 3) // 4
    H = T + lane * len(cams) + 56 + 26 * leg_rows + 10
    img = np.full((H, W, 3), (42, 30, 26), np.uint8)
    font, white, grey = cv2.FONT_HERSHEY_SIMPLEX, (235, 235, 235), (150, 150, 150)
    x0, x1, y0, y1 = L, W - R, T, T + lane * len(cams)
    cv2.putText(img, f"{shipment}  -  detections along the roll"[:80], (L, 34), font, 0.7, white, 2, cv2.LINE_AA)
    for i, c in enumerate(cams):
        y = y0 + lane * i
        if i % 2:
            cv2.rectangle(img, (x0, y), (x1, y + lane), (50, 38, 33), -1)
        cv2.putText(img, f"cam {c}", (10, y + lane // 2 + 5), font, 0.5, white, 1, cv2.LINE_AA)
    for i in range(6):
        x = int(x0 + (x1 - x0) * i / 5)
        cv2.line(img, (x, y0), (x, y1), (70, 60, 55), 1)
        cv2.putText(img, f"{(hi - lo) * i / 5 / scale:,.0f}", (x - 20, y1 + 20), font, 0.45, grey, 1, cv2.LINE_AA)
    cv2.rectangle(img, (x0, y0), (x1, y1), (90, 80, 75), 1)
    cv2.putText(img, f"length ({unit}) from the start of the shipment", (x0, y1 + 44), font, 0.5, grey, 1, cv2.LINE_AA)
    rng = np.random.default_rng(0)
    idx = {c: i for i, c in enumerate(cams)}
    for k in order:                                            # the most found first: the rare ones stay on top
        for e, c, kk in rows:
            if kk != k or e < lo or e > hi:
                continue
            x = int(x0 + (e - lo) / (hi - lo) * (x1 - x0))
            y = int(y0 + lane * idx[c] + lane / 2 + rng.uniform(-0.38, 0.38) * lane)
            cv2.circle(img, (x, y), 3, color[k], -1, cv2.LINE_AA)
    for i, k in enumerate(order):
        x, y = L + (i % 4) * 270, y1 + 70 + 26 * (i // 4)
        cv2.circle(img, (x, y - 5), 6, color[k], -1, cv2.LINE_AA)
        name = k if k.isascii() else "class"
        cv2.putText(img, f"{name[:22]}  {count[k]:,}", (x + 14, y), font, 0.5, white, 1, cv2.LINE_AA)
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes() if ok else None


def _pics(shipment: str, keep=None):
    try:
        png = chart_png(shipment, keep)
    except Exception as e:
        logger.warning("shipment chart for %s failed: %s", shipment, e)
        png = None
    return [(png, "shipment.png", "")] if png else []


def _item(proc: Dict[str, Any]) -> Dict[str, Any]:
    from services import notify
    n = proc.get("notify") if isinstance(proc.get("notify"), dict) else {}
    return dict(n, id="ship:" + notify.pid_of(proc), name=str(proc.get("name") or ""), lang=notify.site_lang())


def _send(proc: Dict[str, Any], shipment: str) -> None:
    from services import notify
    from services import shipment_stats as ss
    try:
        time.sleep(WAIT_S)
        ss.compute_and_store_shipment_stats(shipment)      # a rule close does not write the summary itself
        notify._schema()
        item, now = _item(proc), datetime.now(timezone.utc)
        key = "shipment:" + shipment
        if notify.is_quiet(item, now) or notify._once(item["id"], key):
            return
        keep = shown(proc)
        ok, err = notify.deliver(item, text(shipment, item["name"], item.get("lang") != "en", keep), _pics(shipment, keep), now)
        if ok:
            notify._mark(item["id"], key, now)
        else:
            logger.warning("shipment report for %s not sent: %s", shipment, err)
    except Exception as e:
        logger.warning("shipment report for %s failed: %s", shipment, e)


def on_closed(proc: Dict[str, Any], shipment: str) -> None:
    """Called right after a close-shipment rule closed `shipment` (never blocks the caller)."""
    n = proc.get("notify") if isinstance(proc.get("notify"), dict) else {}
    if not n.get("on") or not n.get("channels") or not shipment or shipment == "no_shipment":
        return
    try:
        threading.Thread(target=_send, args=(dict(proc), str(shipment)), daemon=True, name="ship-report").start()
    except Exception as e:
        logger.warning("shipment report thread failed: %s", e)


def preview(proc: Dict[str, Any], fa: bool):
    """(text, pictures) of the last finished shipment (the current one when none has finished yet)."""
    from services import notify
    try:
        r = notify._x("SELECT shipment FROM shipment_summary ORDER BY t_stop DESC NULLS LAST LIMIT 1", fetch="one")
    except Exception:                                  # no summary table yet (a fresh install)
        r = None
    ship = r[0] if r and r[0] else ""
    if not ship:
        try:
            from config import load_service_config
            ship = str((load_service_config() or {}).get("current_shipment") or "")
        except Exception:
            ship = ""
    if not ship:
        return ("هنوز محموله‌ای بسته نشده است" if fa else "No shipment closed yet"), []
    keep = shown(proc)
    return text(ship, str(proc.get("name") or ""), fa, keep), _pics(ship, keep)
