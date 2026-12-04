"""4.0.477 — AI Watch: the dashboard notification feed that learns from the operator.

A background loop looks at what the line is doing (detections, defect classes, low-
confidence frames, saved images, disk/RAM, the ejection rules) every few minutes and
writes short notifications into the `ai_notifications` table. The operator rates each
one 👍 / 👎 (optionally with a one-line "why"). Those ratings are the learning signal:

  * Rule checks (cheap, no LLM, always on): each kind has a sensitivity that follows the
    votes. 👎 on a kind raises its threshold and lengthens its cooldown; a kind the
    operator keeps rejecting is muted. 👍 lowers the threshold back towards default.
  * "Is this detection right?" cards show the least-confident detection of the last
    window with its image. ✓ / ✗ from the operator is stored; ✗ frames are the ones to
    send to the AI Trainer for relabelling (the card offers the button).
  * AI review (optional, uses the active model from AI Configuration): every few hours
    the model gets the line statistics, the ejection rules and the operator's past
    ratings + notes (the "memory"), and writes up to 3 insights. Rated insights go back
    into the next prompt, so the reviews drift towards what this factory finds useful.

Everything lives in the factory's own TimescaleDB; nothing leaves the box except the
optional AI-review call to the operator's configured model.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

DEFAULTS: Dict[str, Any] = {
    "enabled": True,
    "interval_min": 10,       # rule checks
    "use_llm": True,          # AI review with the active model (if one is configured)
    "llm_every_h": 6,         # AI review cadence
    "llm_max_per_day": 4,
}

# Kinds the rule engine can emit, with their default threshold.
KINDS = {
    "defect_rate_jump": {"label": "Defect rate jump", "base": 2.0},    # x baseline
    "class_spike":      {"label": "Defect class spike", "base": 3.0},  # x baseline
    "new_class":        {"label": "New defect class", "base": 1.0},
    "review_detection": {"label": "Is this detection right?", "base": 0.5},  # conf below
    "camera_silent":    {"label": "Camera without frames", "base": 1.0},
    "disk_full":        {"label": "Disk almost full", "base": 90.0},   # percent
    "ram_high":         {"label": "RAM high", "base": 92.0},           # percent
    "ai_insight":       {"label": "AI insight", "base": 1.0},
}

_table_ready = False
_run_lock = threading.Lock()
_task = None
_last_run: Dict[str, Any] = {"time": None, "created": 0, "error": None}


# ----------------------------------------------------------------------------- config
def get_config() -> Dict[str, Any]:
    try:
        from config import load_service_config
        cfg = dict((load_service_config() or {}).get("ai_watch") or {})
    except Exception:
        cfg = {}
    out = dict(DEFAULTS)
    out.update({k: v for k, v in cfg.items() if k in DEFAULTS})
    return out


def save_config(patch: Dict[str, Any]) -> Dict[str, Any]:
    from config import mutate_service_config

    clean = {}
    for k, v in (patch or {}).items():
        if k not in DEFAULTS:
            continue
        if isinstance(DEFAULTS[k], bool):
            clean[k] = bool(v)
        else:
            try:
                clean[k] = max(1, int(float(v)))
            except Exception:
                continue

    def _fn(svc):
        cur = dict(svc.get("ai_watch") or {})
        cur.update(clean)
        svc["ai_watch"] = cur

    mutate_service_config(_fn)
    return get_config()


# ----------------------------------------------------------------------------- db
def _conn():
    from services.db import get_db_connection
    return get_db_connection()


def _release(c):
    from services.db import release_db_connection
    release_db_connection(c)


def ensure_table() -> bool:
    global _table_ready
    if _table_ready:
        return True
    c = _conn()
    if not c:
        return False
    try:
        cur = c.cursor()
        cur.execute("BEGIN")
        cur.execute("SET LOCAL statement_timeout = 0")
        cur.execute(
            """CREATE TABLE IF NOT EXISTS ai_notifications (
                   id BIGSERIAL PRIMARY KEY,
                   time TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                   kind TEXT NOT NULL,
                   severity TEXT NOT NULL DEFAULT 'info',
                   source TEXT NOT NULL DEFAULT 'rule',
                   title TEXT NOT NULL,
                   body TEXT,
                   image_path TEXT,
                   fingerprint TEXT,
                   meta JSONB,
                   read BOOLEAN NOT NULL DEFAULT FALSE,
                   vote SMALLINT NOT NULL DEFAULT 0,
                   note TEXT,
                   voted_at TIMESTAMPTZ
               )""")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_ai_notif_time ON ai_notifications (time DESC)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_ai_notif_fp ON ai_notifications (fingerprint, time DESC)")
        # 4.0.478 — review queue: the operator's decision on a reviewed frame
        # (ok / grade_b / reject) and the one-tap reasons behind it.
        cur.execute("ALTER TABLE ai_notifications ADD COLUMN IF NOT EXISTS verdict TEXT")
        cur.execute("ALTER TABLE ai_notifications ADD COLUMN IF NOT EXISTS reasons JSONB")
        # 4.0.482 — when the operator says the model got the frame wrong, they fix the boxes
        # in the annotation editor; this is when that fix was sent to the AI Trainer.
        cur.execute("ALTER TABLE ai_notifications ADD COLUMN IF NOT EXISTS boxes_fixed_at TIMESTAMPTZ")
        c.commit()
        cur.close()
        _table_ready = True
        return True
    except Exception as e:
        logger.warning(f"[AI-WATCH] table create failed (will retry): {e}")
        try:
            c.rollback()
        except Exception:
            pass
        return False
    finally:
        _release(c)


def _q(sql: str, args=(), timeout_ms: int = 15000, fetch=True):
    """One read/write in its own transaction with a longer statement timeout than the
    pool default (the analytics below scan an hour or a day of inference_results)."""
    c = _conn()
    if not c:
        return None
    try:
        cur = c.cursor()
        cur.execute("BEGIN")
        cur.execute(f"SET LOCAL statement_timeout = {int(timeout_ms)}")
        cur.execute(sql, args)
        rows = cur.fetchall() if fetch and cur.description else None
        c.commit()
        cur.close()
        return rows
    except Exception as e:
        logger.debug(f"[AI-WATCH] query failed: {e}")
        try:
            c.rollback()
        except Exception:
            pass
        return None
    finally:
        _release(c)


# ----------------------------------------------------------------------------- learning
def learning_stats() -> Dict[str, Dict[str, Any]]:
    """Per-kind votes over the last 60 days → threshold multiplier, cooldown, muted."""
    rows = _q("""SELECT kind,
                        COUNT(*) FILTER (WHERE vote > 0),
                        COUNT(*) FILTER (WHERE vote < 0),
                        COUNT(*)
                   FROM ai_notifications
                  WHERE time > NOW() - INTERVAL '60 days'
                  GROUP BY kind""") or []
    out = {}
    for kind, meta in KINDS.items():
        out[kind] = {"label": meta["label"], "up": 0, "down": 0, "total": 0}
    for kind, up, down, total in rows:
        out.setdefault(kind, {"label": kind, "up": 0, "down": 0, "total": 0})
        out[kind].update(up=int(up or 0), down=int(down or 0), total=int(total or 0))
    for kind, s in out.items():
        net_down = max(0, s["down"] - s["up"])
        s["multiplier"] = round(min(3.0, 1.0 + 0.25 * net_down), 2)      # threshold ×
        s["cooldown_h"] = min(48, 6 * (2 ** min(3, net_down)))            # 6, 12, 24, 48 h
        s["muted"] = s["down"] >= 4 and s["down"] >= 3 * max(1, s["up"])
    return out


def _recent_fingerprint(fp: str, hours: float) -> bool:
    rows = _q("SELECT 1 FROM ai_notifications WHERE fingerprint = %s AND time > NOW() - make_interval(secs => %s) LIMIT 1",
              (fp, float(hours) * 3600))
    return bool(rows)


def _insert(kind, severity, title, body, *, source="rule", image_path=None, fingerprint=None, meta=None) -> bool:
    rows = _q("""INSERT INTO ai_notifications (kind, severity, source, title, body, image_path, fingerprint, meta)
                 VALUES (%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id""",
              (kind, severity, source, title[:200], (body or "")[:2000], image_path,
               fingerprint, json.dumps(meta or {})))
    return bool(rows)


# ----------------------------------------------------------------------------- checks
def _emit(stats, created: List[str], kind, severity, title, body, fp, **kw):
    s = stats.get(kind) or {}
    if s.get("muted"):
        return
    if fp and _recent_fingerprint(fp, s.get("cooldown_h", 6)):
        return
    if _insert(kind, severity, title, body, fingerprint=fp, **kw):
        created.append(kind)


def _check_defect_rate(stats, created):
    rows = _q("""SELECT COUNT(*) FILTER (WHERE time > NOW() - INTERVAL '1 hour'),
                        COUNT(*) FILTER (WHERE time > NOW() - INTERVAL '1 hour' AND detection_count > 0),
                        COUNT(*) FILTER (WHERE time <= NOW() - INTERVAL '1 hour'),
                        COUNT(*) FILTER (WHERE time <= NOW() - INTERVAL '1 hour' AND detection_count > 0)
                   FROM inference_results WHERE time > NOW() - INTERVAL '25 hours'""")
    if not rows:
        return
    n1, d1, n0, d0 = [int(x or 0) for x in rows[0]]
    if n1 < 50 or n0 < 200:
        return
    r1, r0 = d1 / n1, d0 / n0
    mult = KINDS["defect_rate_jump"]["base"] * stats["defect_rate_jump"]["multiplier"]
    if r1 > max(r0 * mult, r0 + 0.05):
        _emit(stats, created, "defect_rate_jump", "warning",
              f"Defect rate {r1*100:.1f}% in the last hour (usual {r0*100:.1f}%)",
              f"{d1} of {n1} frames had a detection in the last hour, against {r0*100:.1f}% over the day before. "
              f"Check the product, the light and the camera lens.",
              fp=f"rate:{datetime.now():%Y%m%d%H}", meta={"r1": r1, "r0": r0, "n1": n1})


def _check_classes(stats, created):
    rows = _q("""SELECT d->>'name' AS cls,
                        COUNT(*) FILTER (WHERE r.time > NOW() - INTERVAL '1 hour'),
                        COUNT(*) FILTER (WHERE r.time <= NOW() - INTERVAL '1 hour')
                   FROM inference_results r, jsonb_array_elements(r.detections) d
                  WHERE r.time > NOW() - INTERVAL '7 hours' AND r.detection_count > 0
                  GROUP BY 1""", timeout_ms=20000)
    if not rows:
        return
    total_prev = sum(int(r[2] or 0) for r in rows)
    mult = KINDS["class_spike"]["base"] * stats["class_spike"]["multiplier"]
    for cls, n1, n0 in rows:
        if not cls:
            continue
        n1, n0 = int(n1 or 0), int(n0 or 0)
        per_h = n0 / 6.0
        if n0 == 0 and n1 >= 5 and total_prev >= 50:
            _emit(stats, created, "new_class", "info",
                  f"New defect class on the line: {cls}",
                  f"“{cls}” was detected {n1} times in the last hour and not once in the 6 hours before. "
                  f"Is it a real new defect, or a wrong detection?",
                  fp=f"new:{cls}:{datetime.now():%Y%m%d}", meta={"class": cls, "n1": n1})
        elif n1 >= 10 and per_h > 0 and n1 > per_h * mult:
            _emit(stats, created, "class_spike", "warning",
                  f"{cls}: {n1} in the last hour (usual about {per_h:.0f}/h)",
                  f"“{cls}” is {n1/per_h:.1f}x its usual rate. Look at the last images of this class in the Charts tab.",
                  fp=f"spike:{cls}:{datetime.now():%Y%m%d%H}", meta={"class": cls, "n1": n1, "per_h": per_h})


def _check_low_confidence(stats, created):
    thr = min(0.9, KINDS["review_detection"]["base"] / max(1.0, stats["review_detection"]["multiplier"]))
    rows = _q("""SELECT r.image_path, r.shipment, d->>'name', (d->>'confidence')::float, d->>'_cam', r.time,
                        d, r.detections, r.encoder_value
                   FROM inference_results r, jsonb_array_elements(r.detections) d
                  WHERE r.time > NOW() - INTERVAL '1 hour' AND r.detection_count > 0
                    AND r.image_path IS NOT NULL
                    AND (d->>'confidence') ~ '^[0-9.]+$' AND (d->>'confidence')::float < %s
                  ORDER BY (d->>'confidence')::float ASC LIMIT 1""", (thr,), timeout_ms=20000)
    if not rows:
        return
    img, ship, cls, conf, cam, t, det, frame_dets, enc = rows[0]
    rel = img[len("raw_images/"):] if img.startswith("raw_images/") else img
    # 4.0.478 — what the review window shows: the box of the unsure detection and
    # everything else the model saw in the same frame.
    box = None
    try:
        if isinstance(det, dict) and all(k in det for k in ("xmin", "ymin", "xmax", "ymax")):
            box = {k: round(float(det[k]), 1) for k in ("xmin", "ymin", "xmax", "ymax")}
    except Exception:
        box = None
    others = []
    try:
        for x in (frame_dets or [])[:40]:
            # internal pseudo-detections (e.g. "_color") are not shown to the operator
            if isinstance(x, dict) and x.get("name") is not None and not str(x.get("name")).startswith("_"):
                c = x.get("confidence")
                others.append({"name": str(x.get("name")),
                               "confidence": round(float(c), 3) if isinstance(c, (int, float)) else None})
    except Exception:
        others = []
    _emit(stats, created, "review_detection", "learn",
          f"Is this {cls} right? (model {conf*100:.0f}% sure)",
          f"Camera {cam or '?'} · {t:%H:%M} · {ship or ''}. The model was unsure. "
          f"Open it and decide OK / Grade B / Reject: your decision teaches MVE.",
          fp=f"review:{datetime.now():%Y%m%d%H}", image_path=rel,
          meta={"class": cls, "confidence": conf, "camera": cam, "shipment": ship, "image_path": img,
                "box": box, "frame_detections": others, "frame_time": t.isoformat() if t else None,
                "encoder": int(enc) if enc is not None else None})


def _check_cameras(app, stats, created):
    watcher = getattr(getattr(app, "state", None), "watcher_instance", None)
    cams = getattr(watcher, "cameras", None) or {}
    for cid, cam in list(cams.items()):
        if getattr(cam, "frame", None) is None:
            _emit(stats, created, "camera_silent", "critical",
                  f"Camera {cid} has no picture",
                  f"Camera {cid} is configured but is not delivering frames. Check its cable and power, "
                  f"then use Restart on its card in the Cameras tab.",
                  fp=f"cam:{cid}", meta={"camera": cid})


def _check_resources(stats, created):
    try:
        import psutil
        p = "/code/raw_images" if os.path.exists("/code/raw_images") else "/"
        disk = psutil.disk_usage(p).percent
        ram = psutil.virtual_memory().percent
    except Exception:
        return
    if disk >= KINDS["disk_full"]["base"]:
        _emit(stats, created, "disk_full", "critical", f"Disk {disk:.0f}% full",
              "Image storage is nearly full. Old images are pruned automatically; if this stays, add disk or lower the retention.",
              fp=f"disk:{datetime.now():%Y%m%d}", meta={"disk": disk})
    if ram >= KINDS["ram_high"]["base"]:
        _emit(stats, created, "ram_high", "warning", f"RAM {ram:.0f}% used",
              "Memory is almost full. Close extra dashboard tabs; if it stays high, restart the vision engine at a stop.",
              fp=f"ram:{datetime.now():%Y%m%d%H}", meta={"ram": ram})


# ----------------------------------------------------------------------------- AI review
def _llm_due(cfg) -> bool:
    if not cfg.get("use_llm"):
        return False
    rows = _q("""SELECT COUNT(*) FILTER (WHERE time > NOW() - INTERVAL '1 day'),
                        EXTRACT(EPOCH FROM NOW() - MAX(time))
                   FROM ai_notifications WHERE source = 'ai'""")
    if rows is None:
        return False
    n_day, age = rows[0]
    if int(n_day or 0) >= int(cfg.get("llm_max_per_day", 4)):
        return False
    return age is None or float(age) >= float(cfg.get("llm_every_h", 6)) * 3600


def _ai_review(app, stats, created):
    try:
        from routers.ai import _get_ai_models_from_redis, call_ai_model, _ai_call_failed
    except Exception:
        return
    ai = _get_ai_models_from_redis() or {}
    name = ai.get("active")
    model = (ai.get("models") or {}).get(name) if name else None
    if not model:
        return
    if stats.get("ai_insight", {}).get("muted"):
        return

    cls_rows = _q("""SELECT d->>'name',
                            COUNT(*) FILTER (WHERE r.time > NOW() - INTERVAL '1 day'),
                            COUNT(*) FILTER (WHERE r.time <= NOW() - INTERVAL '1 day')
                       FROM inference_results r, jsonb_array_elements(r.detections) d
                      WHERE r.time > NOW() - INTERVAL '7 days' AND r.detection_count > 0
                      GROUP BY 1 ORDER BY 2 DESC LIMIT 25""", timeout_ms=30000) or []
    tot = _q("""SELECT COUNT(*), COUNT(*) FILTER (WHERE detection_count > 0)
                  FROM inference_results WHERE time > NOW() - INTERVAL '1 day'""") or [(0, 0)]
    ej = _q("""SELECT procedure_name, COUNT(*) FROM ejection_events
                WHERE time > NOW() - INTERVAL '1 day' GROUP BY 1 ORDER BY 2 DESC LIMIT 10""") or []
    memory = _q("""SELECT kind, title, vote, COALESCE(note,'') FROM ai_notifications
                    WHERE vote <> 0 ORDER BY voted_at DESC NULLS LAST LIMIT 30""") or []
    tc = getattr(getattr(app, "state", None), "timeline_config", {}) or {}
    rules = []
    for p in (tc.get("procedures") or [])[:15]:
        try:
            rules.append({k: p.get(k) for k in ("name", "enabled", "rules", "logic", "severity") if k in p})
        except Exception:
            pass

    facts = {
        "frames_24h": int(tot[0][0] or 0), "frames_with_detection_24h": int(tot[0][1] or 0),
        "classes": [{"class": c, "last_24h": int(a or 0), "previous_6_days": int(b or 0)} for c, a, b in cls_rows],
        "ejections_24h": [{"rule": n, "count": int(k)} for n, k in ej],
        "ejection_rules": rules,
        "kind_feedback": {k: {"up": v["up"], "down": v["down"]} for k, v in stats.items() if v["total"]},
    }
    mem_lines = [f"- [{'👍' if v > 0 else '👎'}] ({k}) {t}" + (f" | operator note: {n}" if n else "")
                 for k, t, v, n in memory]
    system = (
        "You watch a factory visual-inspection line (MVE) and write short notifications for the "
        "operator on the dashboard. You learn from the operator's ratings below: write MORE of what "
        "they rated 👍 and avoid what they rated 👎 (respect their notes). Only state what the data "
        "supports. Reply with JSON only: {\"items\":[{\"title\":\"...\",\"body\":\"...\",\"severity\":"
        "\"info|warning|critical\"}]} with 0 to 3 items; titles under 80 characters, bodies under 300. "
        "Return an empty list if nothing is worth telling.\n\n"
        "Operator ratings so far (the memory):\n" + ("\n".join(mem_lines) or "(none yet)"))
    query = "Line facts (JSON):\n" + json.dumps(facts, ensure_ascii=False, default=str)

    t0 = time.time()
    try:
        text = asyncio.run(call_ai_model(model.get("provider"), model.get("api_key"), system, query,
                                         base_url=(model.get("base_url") or "").strip(),
                                         model_id=(model.get("model_id") or "").strip(),
                                         tools_enabled=False, max_tokens=900))
    except Exception as e:
        logger.info(f"[AI-WATCH] AI review failed: {e}")
        return
    failed = _ai_call_failed(text)
    try:
        from services.ai_usage import log_usage
        log_usage(endpoint="ai_watch", mode="review", model_name=name, provider=model.get("provider"),
                  prompt_text=system + "\n" + query, answer_text=str(text or ""),
                  latency_ms=int((time.time() - t0) * 1000), status="error" if failed else "ok")
    except Exception:
        pass
    if failed or not text:
        return
    s = str(text)
    a, b = s.find("{"), s.rfind("}")
    try:
        items = (json.loads(s[a:b + 1]) if a >= 0 and b > a else {}).get("items") or []
    except Exception:
        items = []
    for it in items[:3]:
        if not isinstance(it, dict) or not it.get("title"):
            continue
        sev = it.get("severity") if it.get("severity") in ("info", "warning", "critical") else "info"
        if _insert("ai_insight", sev, str(it["title"]), str(it.get("body") or ""), source="ai",
                   fingerprint=f"ai:{datetime.now():%Y%m%d%H%M}", meta={"model": name}):
            created.append("ai_insight")


# ----------------------------------------------------------------------------- runner
def run_once(app, force_llm: bool = False) -> Dict[str, Any]:
    if not _run_lock.acquire(blocking=False):
        return {"busy": True}
    created: List[str] = []
    err = None
    try:
        if not ensure_table():
            raise RuntimeError("database not ready")
        cfg = get_config()
        stats = learning_stats()
        for fn in (lambda: _check_defect_rate(stats, created),
                   lambda: _check_classes(stats, created),
                   lambda: _check_low_confidence(stats, created),
                   lambda: _check_cameras(app, stats, created),
                   lambda: _check_resources(stats, created)):
            try:
                fn()
            except Exception as e:
                logger.debug(f"[AI-WATCH] check failed: {e}")
        if force_llm or _llm_due(cfg):
            try:
                _ai_review(app, stats, created)
            except Exception as e:
                logger.info(f"[AI-WATCH] AI review error: {e}")
        # keep the table small: 90 days
        _q("DELETE FROM ai_notifications WHERE time < NOW() - INTERVAL '90 days'", fetch=False)
    except Exception as e:
        err = str(e)
    finally:
        _run_lock.release()
    _last_run.update(time=datetime.now().isoformat(timespec="seconds"), created=len(created), error=err)
    if created:
        logger.info(f"[AI-WATCH] {len(created)} notification(s): {', '.join(created)}")
    return {"created": created, "error": err}


def last_run() -> Dict[str, Any]:
    return dict(_last_run)


async def _loop(app):
    await asyncio.sleep(90)  # let the DB and cameras come up
    while True:
        cfg = get_config()
        if cfg.get("enabled"):
            try:
                await asyncio.to_thread(run_once, app)
            except Exception as e:
                logger.warning(f"[AI-WATCH] run failed: {e}")
        await asyncio.sleep(max(1, int(cfg.get("interval_min", 10))) * 60)


def start(app):
    global _task
    if _task is None:
        _task = asyncio.get_event_loop().create_task(_loop(app))
        logger.info("[AI-WATCH] started")
