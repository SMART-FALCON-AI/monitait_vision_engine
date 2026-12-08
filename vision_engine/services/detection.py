"""Detection, inference, and frame processing for MVE (Monitait Vision Engine).

Contains all detection functions extracted from main.py:
- decode_dm: DataMatrix decoding with multiple preprocessing stages
- nest_objects: Object nesting based on spatial hierarchy
- decode_objects: Full object decoding pipeline
- process_frame: Complete frame processing pipeline
- add_detection_event: Audio notification events via Redis
- add_frame_to_timeline: Timeline frame storage via Redis
"""

import cv2
import time
import json
import os
import numpy as np
import math
import logging
import pickle
import threading
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import TimeoutError as _FutTimeout
from concurrent.futures.process import BrokenProcessPool
from pylibdmtx import pylibdmtx
from redis import Redis

import config as cfg
from services.db import write_inference_to_db

logger = logging.getLogger(__name__)

# Module-level runtime references (set by init() from main.py at startup)
_watcher = None           # ArduinoSocket instance
_pipeline_manager = None  # PipelineManager instance
_app = None               # FastAPI app instance (for app.state access)

# Per-class DB-persistence opt-in (`Store` checkbox in Process tab UI).
# Cached briefly to avoid hitting disk on every detection. Default empty dict
# means nothing is stored (explicit opt-in). Refreshed every _STORE_TTL secs.
_store_objects_cache = {}
_store_objects_loaded_at = 0.0
_STORE_TTL = 5.0  # seconds

def _get_store_objects_map():
    """Return current per-class store map from service_config; cached for _STORE_TTL."""
    global _store_objects_cache, _store_objects_loaded_at
    now = time.time()
    if now - _store_objects_loaded_at < _STORE_TTL:
        return _store_objects_cache
    try:
        svc = cfg.load_service_config() or {}
        _store_objects_cache = svc.get("store_objects", {}) or {}
    except Exception as e:
        logger.warning(f"Failed to load store_objects from service_config: {e}")
    _store_objects_loaded_at = now
    return _store_objects_cache


# Per-class audio/display settings cache. Same TTL pattern as store_objects.
# Shape: { className: { show, narrate, beep, min_confidence } }.
# min_confidence is the floor below which a detection is suppressed from the
# DB write, the audio narrate/beep, and (via the browser fetch) the rendered
# bounding-box. Set per-class via `POST /api/audio_settings` or the UI's
# Process tab Min-conf input.
_audio_settings_cache = {}
_audio_settings_loaded_at = 0.0

def _get_audio_settings_map():
    """Return current per-class audio settings map; cached for _STORE_TTL."""
    global _audio_settings_cache, _audio_settings_loaded_at
    now = time.time()
    if now - _audio_settings_loaded_at < _STORE_TTL:
        return _audio_settings_cache
    try:
        svc = cfg.load_service_config() or {}
        _audio_settings_cache = svc.get("audio_settings", {}) or {}
    except Exception as e:
        logger.warning(f"Failed to load audio_settings from service_config: {e}")
    _audio_settings_loaded_at = now
    return _audio_settings_cache


# 4.0.159 — global "Parent Object Color Check" feature flag.
# When False: the per-frame `_color` synthetic detection is not emitted at all,
# the chart-tab heatmap and baseline/phase pickers are hidden. Default False so
# operators explicitly opt in (color drift is only meaningful on sites where a
# parent-role class has been designated and lighting is stable enough for E to
# be a useful signal).
_color_feature_cache = {"enabled": False, "loaded_at": 0.0}

def _get_color_feature_enabled() -> bool:
    """Return the current 'Parent Object Color Check' flag; cached for _STORE_TTL."""
    now = time.time()
    if now - _color_feature_cache["loaded_at"] < _STORE_TTL:
        return _color_feature_cache["enabled"]
    try:
        svc = cfg.load_service_config() or {}
        _color_feature_cache["enabled"] = bool(svc.get("parent_color_check_enabled", False))
    except Exception as e:
        logger.warning(f"Failed to load parent_color_check_enabled: {e}")
    _color_feature_cache["loaded_at"] = now
    return _color_feature_cache["enabled"]


def invalidate_color_feature_cache() -> None:
    """Drop the cached parent_color_check_enabled flag so the next read
    hits disk. Called by the /api/color_config POST handler so Save takes
    effect immediately instead of after _STORE_TTL seconds.

    Symptom this fixes: user ticks Enable Parent Object Color Check + clicks
    Save, refreshes Charts within 5s, sees no color strip. Cache still held
    False. Also removes the inconsistency where /api/color_config GET (which
    goes through load_service_config → invalidated by config.save_data_file)
    reported True while detection.py's stale cache reported False to the
    same request cycle."""
    _color_feature_cache["loaded_at"] = 0.0


def _auto_register_classes(yolo_res):
    """3.21.25 — first time a class is detected, give it a stub entry in
    audio_settings with show=False so it shows up as an unticked card in
    the Process tab. The operator opts in explicitly by ticking Show.

    This is what lets us use a strict "show=True only" draw rule
    (services/draw_filters.py) without classes silently disappearing —
    every detected class becomes visible IN THE UI (just unticked), so
    the operator can find and enable it.

    4.0.67 — FAST PATH: check the CACHED audio_settings map (5s TTL) first.
    If every class in yolo_res is already known, we return without touching
    the disk at all. Prior code called cfg.load_service_config() on EVERY
    frame batch — a full JSON parse of .env.prepared_query_data per frame.
    Under math_inference's 200+ features/frame, that was hundreds of file
    reads/sec on vteam12, saturating the fs cache and starving uvicorn.
    We only pay the load_service_config cost when we detect a truly new
    class (rare after the first minute of a shipment).
    """
    if not yolo_res:
        return
    try:
        cached_aud = _get_audio_settings_map() or {}
        # Fast path: nothing new → skip all disk I/O.
        needs_write = False
        for det in yolo_res:
            if not isinstance(det, dict):
                continue
            nm = det.get("name")
            if nm and nm not in cached_aud:
                needs_write = True
                break
        if not needs_write:
            return
        svc = cfg.load_service_config() or {}
        aud = svc.get("audio_settings", {}) or {}
        new_names = set()
        for det in yolo_res:
            if not isinstance(det, dict):
                continue
            nm = det.get("name")
            if not nm or nm in aud:
                continue
            new_names.add(nm)
        if not new_names:
            return
        for nm in new_names:
            aud[str(nm)] = {
                "show": False,            # off by default — operator opts in
                "narrate": False,
                "beep": False,
                "min_confidence": 0.01,
                "severity": 0,
            }
        svc["audio_settings"] = aud
        cfg.save_service_config(svc)
        # Bust both caches: the local one in detection.py and draw_filters'
        global _audio_settings_loaded_at
        _audio_settings_loaded_at = 0.0
        try:
            from services.draw_filters import invalidate_cache as _df_inv
            _df_inv()
        except Exception:
            pass
        logger.info(f"auto-registered {len(new_names)} new class(es) in audio_settings: {sorted(new_names)[:8]}")
    except Exception as e:
        logger.warning(f"auto-register classes failed: {e}")


def _min_conf_for(class_name: str, audio_map: dict) -> float:
    """Lookup the configured min_confidence (0–1) for a class. Returns 0 if unset.

    Stored values are already 0–1 (POST /api/audio_settings normalises to float).
    Detections with confidence below this floor are filtered out of every
    downstream consumer (DB store, audio narrate/beep, UI render gate).
    """
    cfg_row = audio_map.get(class_name) if class_name else None
    if not isinstance(cfg_row, dict):
        return 0.0
    try:
        return float(cfg_row.get("min_confidence") or 0.0)
    except (TypeError, ValueError):
        return 0.0

# Prepared query data for DataMatrix validation
prepared_query_data = []

# Reusable process pool for DataMatrix decoding (avoids fork overhead per call)
_dm_process_pool = None
_dm_pool_lock = threading.Lock()   # 4.0.450 — N inference threads: one pool, one rebuild

def _get_dm_pool():
    """Lazy-init a reusable ProcessPoolExecutor for DataMatrix decoding."""
    global _dm_process_pool
    with _dm_pool_lock:
        if _dm_process_pool is None:
            _dm_process_pool = ProcessPoolExecutor(max_workers=4)
        return _dm_process_pool

# Reusable Redis connection for timeline + timing (avoids new connection per call)
_timeline_redis = None

def _get_timeline_redis():
    """Lazy-init a reusable Redis connection for timeline and timing writes."""
    global _timeline_redis
    if _timeline_redis is None:
        _timeline_redis = Redis("redis", 6379, db=cfg.REDIS_DB)
    return _timeline_redis


def init(watcher, pipeline_manager, app, query_data):
    """Initialize detection module with runtime dependencies.

    Must be called from main.py after watcher/pipeline_manager/app are created.
    Sets module-level references that detection functions need at runtime.
    ProcessPoolExecutor forks after this, so child processes get snapshots of these values.
    """
    global _watcher, _pipeline_manager, _app, prepared_query_data
    _watcher = watcher
    _pipeline_manager = pipeline_manager
    _app = app
    prepared_query_data = query_data


def add_detection_event(event_type: str, details: dict = None):
    """Add a detection event for audio notification (cross-process via Redis)."""
    try:
        # Use global _watcher's redis connection
        if _watcher and _watcher.redis_connection and _watcher.redis_connection.redis_connection:
            event = {
                "type": event_type,  # "ok", "ng", "datamatrix", "object"
                "details": details or {},
                "timestamp": time.time()
            }
            # Add to Redis list (LPUSH adds to front)
            _watcher.redis_connection.redis_connection.lpush(cfg.DETECTION_EVENTS_REDIS_KEY, json.dumps(event))
            # Trim to max size
            _watcher.redis_connection.redis_connection.ltrim(cfg.DETECTION_EVENTS_REDIS_KEY, 0, cfg.DETECTION_EVENTS_MAX_SIZE - 1)
    except Exception as e:
        logger.error(f"Error adding detection event to Redis: {e}")


# ---------------------------------------------------------------------------
# Color Delta E helpers
# ---------------------------------------------------------------------------
_COLOR_REF_PREFIX = "color_ref:"
_COLOR_RUNNING_AVG_SIZE = 20  # Window size for running average


def extract_lab_color(image, detection):
    """Extract mean CIE L*a*b* color from a detection's bounding box.

    Uses center 50% of the crop to avoid edge artifacts.
    Normalizes OpenCV LAB (L 0-255, a/b 0-255) to standard CIE scale
    (L* 0-100, a*/b* centered at 0).

    Returns [L*, a*, b*] or None on failure.
    """
    try:
        h, w = image.shape[:2]
        x1 = max(0, int(detection.get('xmin', 0)))
        y1 = max(0, int(detection.get('ymin', 0)))
        x2 = min(w, int(detection.get('xmax', 0)))
        y2 = min(h, int(detection.get('ymax', 0)))

        if (x2 - x1) < 4 or (y2 - y1) < 4:
            return None

        crop = image[y1:y2, x1:x2]

        # Use center 50% to avoid edge artifacts
        ch, cw = crop.shape[:2]
        my, mx = ch // 4, cw // 4
        if my > 0 and mx > 0:
            crop = crop[my:ch - my, mx:cw - mx]

        lab_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        mean_lab = lab_crop.mean(axis=(0, 1))

        L_star = round(float(mean_lab[0]) * 100.0 / 255.0, 2)
        a_star = round(float(mean_lab[1]) - 128.0, 2)
        b_star = round(float(mean_lab[2]) - 128.0, 2)
        return [L_star, a_star, b_star]
    except Exception as e:
        logger.debug(f"LAB extraction failed: {e}")
        return None


# 4.0.449 — the reference is kept PER PRODUCT. It was overwritten with THIS frame's colour
# before the rules ran, so "vs Previous" (the UI default) compared a product with itself
# (ΔE 0, never fired) and "vs Average" included the current sample. Now `:current` holds
# {pid, lab, conf} of the product being inspected (best-confidence sample across its
# cameras / phases); only when a DIFFERENT product arrives does the finished one become
# `:previous` and enter the running-average list. Atomic (several inference workers).
_COLOR_REF_LUA = """
local cur = redis.call('GET', KEYS[1])
if cur then
  local ok, c = pcall(cjson.decode, cur)
  if ok and type(c) == 'table' and c.pid ~= nil then
    if tostring(c.pid) ~= ARGV[1] then
      local lab = cjson.encode(c.lab)
      redis.call('SET', KEYS[2], lab)
      redis.call('LPUSH', KEYS[3], lab)
      redis.call('LTRIM', KEYS[3], 0, tonumber(ARGV[4]) - 1)
      redis.call('SET', KEYS[1], ARGV[2])
    elseif tonumber(ARGV[3]) > tonumber(c.conf or 0) then
      redis.call('SET', KEYS[1], ARGV[2])
    end
    return 1
  end
end
redis.call('SET', KEYS[1], ARGV[2])
return 1
"""
_color_ref_script = None


def _product_id(frame_id):
    """Frames of one trigger share the capture stamp: '<…>/<stamp>_p<ph>_<cam>' → '<stamp>'."""
    stem = str(frame_id or "").rsplit("/", 1)[-1]
    if "_p" in stem:
        return stem.rsplit("_p", 1)[0]
    return stem.rsplit("_", 1)[0]


def update_color_references(detections, product_id=None):
    """Record this product's colour per class (see _COLOR_REF_LUA). Called after LAB
    extraction; the previous product's colour is what `previous` / `running_avg` return."""
    global _color_ref_script
    try:
        redis_client = _get_timeline_redis()
        best_per_class = {}
        for det in detections:
            if not isinstance(det, dict) or 'lab_color' not in det:
                continue
            name = det.get('name', '')
            if not name:
                continue
            conf = det.get('confidence', 0)
            if name not in best_per_class or conf > best_per_class[name]['confidence']:
                best_per_class[name] = det

        if not best_per_class:
            return
        if _color_ref_script is None:
            _color_ref_script = redis_client.register_script(_COLOR_REF_LUA)
        pid = str(product_id if product_id is not None else time.time())
        for class_name, det in best_per_class.items():
            conf = float(det.get('confidence', 0) or 0)
            _color_ref_script(
                keys=[f"{_COLOR_REF_PREFIX}{class_name}:current", f"{_COLOR_REF_PREFIX}{class_name}:previous",
                      f"{_COLOR_REF_PREFIX}{class_name}:running_avg_list"],
                args=[pid, json.dumps({"pid": pid, "lab": det['lab_color'], "conf": conf}), conf,
                      _COLOR_RUNNING_AVG_SIZE],
                client=redis_client)
    except Exception as e:
        logger.debug(f"Color reference update failed: {e}")


def get_color_reference(class_name, mode):
    """Retrieve a color reference [L*, a*, b*] from Redis, or None."""
    try:
        redis_client = _get_timeline_redis()
        if mode in ("fixed", "previous"):
            raw = redis_client.get(f"{_COLOR_REF_PREFIX}{class_name}:{mode}")
            return json.loads(raw) if raw else None
        elif mode == "running_avg":
            raw_list = redis_client.lrange(
                f"{_COLOR_REF_PREFIX}{class_name}:running_avg_list", 0, -1
            )
            if not raw_list:
                return None
            total = [0.0, 0.0, 0.0]
            count = 0
            for raw in raw_list:
                try:
                    lab = json.loads(raw)
                    total[0] += lab[0]; total[1] += lab[1]; total[2] += lab[2]
                    count += 1
                except (json.JSONDecodeError, IndexError, TypeError):
                    continue
            if count == 0:
                return None
            return [round(total[i] / count, 2) for i in range(3)]
        return None
    except Exception as e:
        logger.debug(f"Color reference read failed: {e}")
        return None


def set_fixed_color_reference(class_name, lab_color):
    """Set a fixed color reference (called from API)."""
    try:
        redis_client = _get_timeline_redis()
        redis_client.set(f"{_COLOR_REF_PREFIX}{class_name}:fixed", json.dumps(lab_color))
        return True
    except Exception as e:
        logger.error(f"Failed to set fixed color reference: {e}")
        return False


def _has_color_delta_procedure():
    """Check if any enabled procedure has a color_delta condition."""
    try:
        if _app is None:
            return False
        tl_cfg = getattr(_app.state, 'timeline_config', {})
        for proc in tl_cfg.get('procedures', []):
            if not proc.get('enabled', False):
                continue
            for rule in proc.get('rules', []):
                if rule.get('condition') == 'color_delta':
                    return True
        return False
    except Exception:
        return False


def _area_in_unit(det, area_px, unit):
    """4.0.486 — a bbox area (pixels²) in the unit an area rule asks for.
    'px'  → pixels² (unchanged, the default for every existing rule)
    'mm2' → mm², using the camera's px_per_mm; an uncalibrated camera counts 1 mm = 1 px
    'pct' → % of the frame; frame size from the detection (_fw/_fh, stamped since
            4.0.486), else the camera's latest frame. None when it cannot be worked out."""
    if unit not in ('mm2', 'pct'):
        return area_px
    cam = None
    try:
        if _watcher is not None:
            cam = getattr(_watcher, 'cameras', {}).get(int(det.get('_cam')))
    except Exception:
        cam = None
    if unit == 'mm2':
        ppm = None
        try:
            v = getattr(cam, 'px_per_mm', None)
            ppm = float(v) if v not in (None, '') and float(v) > 0 else None
        except (TypeError, ValueError):
            ppm = None
        return round(area_px / (ppm * ppm), 2) if ppm else float(area_px)
    fw, fh = det.get('_fw'), det.get('_fh')
    if not (fw and fh):
        try:
            fh, fw = cam.frame.shape[:2]
        except Exception:
            return None
    try:
        return round(100.0 * area_px / (float(fw) * float(fh)), 3)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def evaluate_eject_from_detections(detections_list, procedures, matched_cams_out=None,
                                   conf_mode='critical', side_effects=False, shipment=None,
                                   include_notify=False):
    """Evaluate eject rules from stored detections and procedures config.

    4.0.423 SIDE-EFFECTS — only the live inference path passes side_effects=True. The
    dashboard renderers (timeline image / meta / WebSocket composite) evaluate the same
    columns again and again just to colour them; they used to run the side effects too:
    a `shipment_close` rule matching a frame still on screen closed the shipment again
    on every render once the cooldown passed (a stopped line kept rotating shipments),
    and an `ejection_events` row was re-written for an old column after the 60 s dedupe
    — stamped with the CURRENT shipment. The decision returned is unchanged.

    4.0.395 MARGINAL/CRITICAL — `conf_mode` selects which per-rule confidence
    threshold gates the detections:
        'critical' (default): uses rule['min_confidence'] — the eject threshold.
            Behaviour is IDENTICAL to before; this is the only pass that ejects,
            closes shipments, or writes ejection_events. main.py calls only this.
        'marginal': uses rule['marginal_confidence'] (a LOWER, optional band),
            falling back to min_confidence when unset. Pure WARNING pass — it never
            ejects, never closes a shipment, never writes the DB. The dashboard
            renderer calls it to paint YELLOW (marginal) boxes/strip separately from
            the RED (critical) ones. When marginal_confidence is unset it equals the
            critical result, so no yellow appears (backward-compatible).

    Supports 9 condition types:
        count_equals  — exactly N instances detected
        count_greater — more than N instances detected
        count_less    — fewer than N instances detected
        area_greater  — object bbox area > N (rule['area_unit']: px² default, mm², % of frame)
        area_less     — object bbox area < N pixels
        area_equals   — object bbox area = N pixels
        color_delta   — color ΔE exceeds threshold vs reference
        present       — (legacy) count > 0
        not_present   — (legacy) count = 0

    Each procedure can optionally specify ``cameras`` (list of int camera IDs).
    When set, only detections from those cameras are evaluated.

    Args:
        detections_list: list of detection dicts (from one or more cameras)
        procedures: list of procedure configs from timeline_config

    4.0.386 ONE-DECISION — `matched_cams_out`, when a set is passed, receives the
    `_cam` of every detection that actually satisfied a procedure which set
    should_eject. That makes the eject decision and its per-camera attribution ONE
    evaluation instead of two: the timeline used to re-run this whole function once
    per camera just to decide where to draw the red box, which is a SECOND decision
    that can disagree with the strip (and cost ~200 extra evaluations per rendered
    frame). A rule with no camera-attributable detections — a shipment_* condition —
    simply contributes no cameras, and the caller draws a full-column box.

    Returns:
        (should_eject: bool, reasons: list[str])  — reasons are human-readable
    """
    should_eject = False
    eject_reasons = []
    # 4.0.450 — per-call scratch for rule details. It was written INTO the rule dicts
    # (rule['_actual']), i.e. the live app.state.timeline_config shared by every inference
    # thread: reasons raced between threads and the key could be saved back into config.
    _actuals = {}

    if not detections_list:
        return False, []

    def _conf_for(rule):
        """Per-rule confidence gate (0..1) for the active conf_mode. 'marginal'
        uses the lower marginal_confidence band, falling back to the critical
        min_confidence when it is not set."""
        if conf_mode == 'marginal':
            v = rule.get('marginal_confidence', None)
            if v is None:
                v = rule.get('min_confidence', 0)
        else:
            v = rule.get('min_confidence', 0)
        try:
            return (float(v) or 0) / 100.0
        except (TypeError, ValueError):
            return 0.0

    # --- Procedure rules ---
    for proc in (procedures or []):
        if not proc.get('enabled', False):
            continue
        # 4.0.492 — "notify only": never ejects, never colours the timeline, writes nothing.
        # Only the notification engine asks for it (include_notify).
        if not include_notify and str(proc.get('action') or '').strip().lower() == 'notify':
            continue
        rules = proc.get('rules', [])
        if not rules:
            continue
        logic = proc.get('logic', 'any')

        # Per-procedure camera filter
        proc_cameras = proc.get('cameras', [])
        if proc_cameras:
            proc_dets = [d for d in detections_list
                         if isinstance(d, dict) and d.get('_cam') in proc_cameras]
        else:
            proc_dets = detections_list  # all cameras

        proc_matched = []   # 4.0.386 — detections that satisfied a rule of THIS procedure

        def _eval_rule(rule, dets=proc_dets):
            """Evaluate one rule and, when it passes, remember which detections
            satisfied it so the caller can attribute the eject to real cameras."""
            res = _eval_rule_inner(rule, dets)
            if res:
                try:
                    _obj = rule.get('object', '')
                    _mc = _conf_for(rule)
                    for _d in dets:
                        if (isinstance(_d, dict) and _d.get('name') == _obj
                                and _d.get('confidence', 0) >= _mc):
                            proc_matched.append(_d)
                except Exception:
                    pass   # attribution is best-effort; never break the decision
            return res

        def _eval_rule_inner(rule, dets=proc_dets):
            obj = rule.get('object', '')
            cond = rule.get('condition', 'count_equals')
            # 4.0.492 — line / watcher value (cached by a background pass; no DB here)
            if cond == 'line_metric':
                from services import line_metrics
                return line_metrics.check(rule)
            min_conf = _conf_for(rule)
            expected_count = rule.get('count', 1)

            # Filtered detections for this object above confidence
            obj_dets = [d for d in dets
                        if isinstance(d, dict) and d.get('name') == obj
                        and d.get('confidence', 0) >= min_conf]
            actual = len(obj_dets)

            # 4.0.178 — shipment-life conditions. These evaluate against the
            # WATCHER STATE (shipment_start_ts, shipment_start_encoder,
            # encoder_value), not against the current frame's detections. Let
            # operators compose rules like "close shipment only if it has been
            # alive > 200 s AND encoder has advanced > 1000 pulses AND
            # DYE_LINE count > 3" — prevents the chatter case where a per-
            # frame detection would infinitely re-trigger.
            if cond in ('shipment_time_greater', 'shipment_time_less',
                        'shipment_encoder_greater', 'shipment_encoder_less'):
                try:
                    thr = float(rule.get('threshold'))
                except (TypeError, ValueError):
                    thr = 0.0
                # 4.0.453 — no usable threshold (missing / null / 0 — the editor saved new
                # shipment rules without one) = "> 0": true on EVERY frame — the shipment was
                # closed every cooldown or every product ejected. Such a rule never fires.
                if not (thr > 0) or thr != thr:
                    return False
                if _watcher is None:
                    return False
                if cond in ('shipment_time_greater', 'shipment_time_less'):
                    start_ts = float(getattr(_watcher, 'shipment_start_ts', 0) or 0)
                    if start_ts <= 0:
                        return False   # no active shipment
                    elapsed = time.time() - start_ts
                    _actuals[id(rule)] = round(elapsed, 1)
                    return elapsed > thr if cond == 'shipment_time_greater' else elapsed < thr
                # shipment_encoder_*
                start_enc = int(getattr(_watcher, 'shipment_start_encoder', 0) or 0)
                cur_enc = int(getattr(_watcher, 'encoder_value', 0) or 0)
                delta = cur_enc - start_enc
                _actuals[id(rule)] = delta
                return delta > thr if cond == 'shipment_encoder_greater' else delta < thr

            # Legacy conditions
            if cond == 'present':
                return actual > 0
            elif cond == 'not_present':
                return actual == 0
            # Count conditions
            elif cond == 'count_equals':
                return actual == expected_count
            elif cond == 'count_greater':
                return actual > expected_count
            elif cond == 'count_less':
                return actual < expected_count
            # Area conditions (bbox area). 4.0.486 — rule['area_unit']: 'px' (pixels², the
            # default, as before), 'mm2' (real size via the camera's unit-to-pixel ratio;
            # an uncalibrated camera counts 1 mm = 1 px) or 'pct' (% of the whole frame).
            elif cond in ('area_greater', 'area_less', 'area_equals'):
                try:
                    threshold = float(rule.get('area', 10000))
                except (TypeError, ValueError):
                    return False
                if not obj_dets:
                    return False
                # Use highest-confidence detection's area
                best = max(obj_dets, key=lambda d: d.get('confidence', 0))
                w = int(best.get('xmax', 0)) - int(best.get('xmin', 0))
                h = int(best.get('ymax', 0)) - int(best.get('ymin', 0))
                if w <= 0 or h <= 0:
                    return False
                area = _area_in_unit(best, w * h, rule.get('area_unit', 'px'))
                if area is None:
                    return False
                best['_area'] = area
                if cond == 'area_greater':
                    return area > threshold
                elif cond == 'area_less':
                    return area < threshold
                elif cond == 'area_equals':
                    return area == threshold
            # Color Delta E (relative to a reference)
            elif cond == 'color_delta':
                max_de = rule.get('max_delta_e', 5.0)
                ref_mode = rule.get('reference_mode', 'previous')
                best_det = None
                best_conf = -1
                for det in obj_dets:
                    if 'lab_color' in det and det['confidence'] > best_conf:
                        best_det = det
                        best_conf = det['confidence']
                if best_det is None:
                    return False
                cur = best_det.get('lab_color')
                ref = get_color_reference(obj, ref_mode)
                if not cur or not ref or len(cur) != 3 or len(ref) != 3:
                    return False
                de = math.sqrt((cur[0]-ref[0])**2 + (cur[1]-ref[1])**2 + (cur[2]-ref[2])**2)
                best_det['_delta_e'] = round(de, 2)
                return de > max_de
            # 3.22.5 — Absolute E (|LAB| magnitude, no baseline)
            # E = sqrt(L² + a² + b²). A single scalar per detection, baseline-free.
            # Lets operators set a hard threshold: "eject when E > 100 or E < 30".
            elif cond in ('E_greater', 'E_less', 'E_between'):
                # Find the highest-confidence detection that has E stored
                best_det = None
                best_conf = -1
                for det in obj_dets:
                    if 'E' in det and det.get('confidence', 0) > best_conf:
                        best_det = det
                        best_conf = det.get('confidence', 0)
                if best_det is None:
                    return False
                try:
                    e_val = float(best_det['E'])
                except (TypeError, ValueError):
                    return False
                best_det['_E'] = round(e_val, 2)
                if cond == 'E_greater':
                    return e_val > float(rule.get('E', 100.0))
                if cond == 'E_less':
                    return e_val < float(rule.get('E', 30.0))
                if cond == 'E_between':
                    # 4.0.449 — documented (3.22.5, UI tooltip) as "keep inside the band, eject
                    # outside"; the code ejected the products INSIDE the band
                    return not (float(rule.get('E_min', 30.0)) <= e_val <= float(rule.get('E_max', 100.0)))
            return False

        def _rule_detail(rule, triggered):
            """Build human-readable detail string for a triggered rule."""
            if not triggered:
                return None
            obj = rule.get('object', '?')
            cond = rule.get('condition', 'count_equals')
            if cond == 'line_metric':
                from services import line_metrics
                return line_metrics.detail(rule)

            # 4.0.178 — shipment-life conditions
            if cond in ('shipment_time_greater', 'shipment_time_less'):
                thr = rule.get('threshold', 0)
                actual = _actuals.get(id(rule), '?')
                op = '>' if cond == 'shipment_time_greater' else '<'
                return f"shipment time {actual}s {op} {thr}s"
            if cond in ('shipment_encoder_greater', 'shipment_encoder_less'):
                thr = rule.get('threshold', 0)
                actual = _actuals.get(id(rule), '?')
                op = '>' if cond == 'shipment_encoder_greater' else '<'
                return f"shipment encoder Δ {actual} {op} {thr}"

            if cond == 'color_delta':
                for det in proc_dets:
                    if isinstance(det, dict) and det.get('name') == obj and '_delta_e' in det:
                        return f"'{obj}' ΔE {det['_delta_e']} > {rule.get('max_delta_e', 5.0)}"
                return f"'{obj}' color ΔE exceeded"

            if cond in ('area_greater', 'area_less', 'area_equals'):
                for det in proc_dets:
                    if isinstance(det, dict) and det.get('name') == obj and '_area' in det:
                        op = {'area_greater': '>', 'area_less': '<', 'area_equals': '='}[cond]
                        u = {'mm2': 'mm²', 'pct': '%'}.get(rule.get('area_unit'), 'px²')
                        return f"'{obj}' area {det['_area']}{u} {op} {rule.get('area', 10000)}{u}"
                return f"'{obj}' area out of range"

            # 3.22.5 — E (absolute color magnitude) rule detail
            if cond in ('E_greater', 'E_less', 'E_between'):
                for det in proc_dets:
                    if isinstance(det, dict) and det.get('name') == obj and '_E' in det:
                        if cond == 'E_greater':
                            return f"'{obj}' E {det['_E']} > {rule.get('E', 100.0)}"
                        if cond == 'E_less':
                            return f"'{obj}' E {det['_E']} < {rule.get('E', 30.0)}"
                        if cond == 'E_between':
                            return f"'{obj}' E {det['_E']} outside [{rule.get('E_min', 30.0)}, {rule.get('E_max', 100.0)}]"
                return f"'{obj}' E out of range"

            expected = rule.get('count', 1)
            min_conf = _conf_for(rule)
            actual = len([d for d in proc_dets
                         if isinstance(d, dict) and d.get('name') == obj
                         and d.get('confidence', 0) >= min_conf])
            op = {'count_equals': '=', 'count_greater': '>', 'count_less': '<',
                  'present': '>', 'not_present': '='}
            return f"'{obj}' count {actual} {op.get(cond, '?')} {expected}"

        results = [_eval_rule(r) for r in rules]
        triggered = all(results) if logic == 'all' else any(results)
        if triggered:
            proc_name = proc.get('name', 'Unnamed')
            details = [_rule_detail(r, res) for r, res in zip(rules, results) if res]
            details = [d for d in details if d]
            reason = f"{proc_name}: {', '.join(details)}" if details else proc_name

            # 4.0.175 — rule-based cutoff. When the procedure carries
            # `action: "shipment_close"`, treat a rule match as a
            # signal to close the current shipment + open a new one
            # (same atomic rebase the time/encoder auto-cutoff uses,
            # via _watcher.close_and_open_new_shipment). Default
            # action is "eject" (existing behavior).
            action = str(proc.get('action', 'eject') or 'eject').strip().lower()
            if action == 'shipment_close':
                # shipment_close is a CRITICAL-only shipment operation, not an
                # eject-severity warning — the marginal (yellow) pass ignores it.
                if conf_mode != 'critical' or not side_effects:
                    continue
                # 4.0.449 — only a frame of the LIVE shipment may close it: a replayed (cold)
                # or backlogged frame of shipment A closed shipment B, just scanned
                if shipment is not None and _watcher is not None and str(shipment) != str(getattr(_watcher, "shipment", "")):
                    continue
                try:
                    if _watcher is not None:
                        _closing = str(getattr(_watcher, "shipment", "") or "")   # 4.0.517
                        # 4.0.189 — pass procedure name as prefix override so
                        # the new shipment id carries the rule's label instead
                        # of the global "MR". Operator no longer maintains a
                        # per-procedure Prefix field — dropped from the UI too.
                        new_id = _watcher.close_and_open_new_shipment(
                            reason=f"rule: {reason}",
                            prefix_override=proc_name,
                        )
                        if new_id:
                            logger.info(
                                f"rule-based cutoff fired ({proc_name}): "
                                f"new shipment {new_id}"
                            )
                            # 4.0.517 — the closed shipment's report, when the rule notifies
                            from services import shipment_report as _shr
                            _shr.on_closed(proc, _closing)
                except Exception as _sce:
                    logger.warning(f"rule-based cutoff dispatch failed: {_sce}")
                # rule-based cutoff procedures don't add to eject_reasons
                # (they're a separate action type) and don't run the
                # ejection-events DB writer below.
                continue

            should_eject = True
            eject_reasons.append(reason)

            # 4.0.386 ONE-DECISION — hand the caller the cameras this procedure
            # actually fired on, from THIS evaluation. Empty means the trigger was
            # not camera-attributable (e.g. a shipment_* condition) and the caller
            # should mark the whole column.
            if matched_cams_out is not None:
                try:
                    for _d in proc_matched:
                        _c = _d.get('_cam') if isinstance(_d, dict) else None
                        if _c is not None:
                            matched_cams_out.add(_c)
                except Exception:
                    pass

            # 3.21.10 — persist ejection event right here, at the eval point.
            # This runs on EVERY caller of evaluate_eject_from_detections
            # (worker thread, websocket push, timeline endpoint, etc.) so
            # the DB stays in sync with what the dashboard shows as "EJECT".
            # Dedupe per (encoder, procedure_name, shipment) using a Redis
            # set with a short TTL — avoids inserting the same eject twice
            # when the dashboard re-evaluates the same column on refresh.
            if conf_mode == 'critical' and side_effects and proc.get('store'):
                try:
                    from services.db import write_ejection_event_to_db
                    rc = _get_timeline_redis()
                    # Encoder is the most stable per-frame identifier. Fall
                    # back to a timestamp-bucket if encoder is missing.
                    _enc = None
                    for d in proc_dets:
                        if isinstance(d, dict) and '_encoder' in d:
                            _enc = d['_encoder']
                            break
                    if _enc is None:
                        _enc = int(time.time())
                    _shipment = str(shipment) if shipment else "no_shipment"   # 4.0.449 — capture-time
                    if not shipment:
                        try:
                            sv = rc.get("shipment")
                            if sv: _shipment = sv.decode("utf-8") if isinstance(sv, bytes) else str(sv)
                        except Exception:
                            pass
                    dedupe_key = f"ejdedupe:{_shipment}:{proc_name}:{_enc}"
                    if rc.set(dedupe_key, "1", ex=60, nx=True):  # write once per 60s window
                        write_ejection_event_to_db(proc_name, reason, _shipment, _enc)
                except Exception as _e:
                    logger.warning(f"ejection_events write skipped: {_e}")

    return should_eject, eject_reasons


def add_frame_to_timeline(camera_id, frame, capture_t=None, detections=None, d_path=None, encoder=None):
    """Add a frame thumbnail to the timeline buffer (stored in Redis for cross-process access).

    Args:
        capture_t: Capture timestamp. If provided, used for timeline ordering instead of current time.
        detections: List of detection dicts (optional). Stored alongside frame for bbox rendering.
        d_path: Relative path to raw image (e.g. 'shipment/hour/timestamp_camid').
        encoder: Encoder position at time of capture.
    """
    if frame is None:
        logger.warning("add_frame_to_timeline: frame is None")
        return
    try:
        # Get configuration (with defaults)
        # 3.21.2: dashboard stores ONLY the current page (= num_rows per camera).
        # The legacy 'buffer_size' field is ignored so the /status page stays
        # light — no off-page frames in Redis, no pagination history.
        try:
            config = _app.state.timeline_config
            rows_per_page = int(config.get('num_rows', 10) or 10)
            quality = config.get('image_quality', 85)
        except Exception as e:
            logger.debug(f"Could not load timeline config, using defaults: {e}")
            rows_per_page = 10
            quality = 85

        buffer_size = max(5, rows_per_page)

        # Resize to fixed thumbnail height (preserving aspect ratio)
        # Height is chosen to be readable on a QC monitor: 240px
        h, w = frame.shape[:2]
        thumb_h = 240
        if h > thumb_h:
            scale = thumb_h / h
            image_to_encode = cv2.resize(frame, (int(w * scale), thumb_h))
        else:
            image_to_encode = frame

        # Quality slider controls JPEG compression only (lower = smaller/faster)
        jpeg_q = max(30, min(95, quality))
        # 4.0.52 — libjpeg-turbo when available. Timeline thumbnails are the
        # second-hottest encode path (fires once per Store-enabled defect
        # frame). Same JPEG bytes downstream.
        from services.jpeg_codec import encode_jpeg as _enc_jpeg
        _jpeg_bytes = _enc_jpeg(image_to_encode, quality=jpeg_q)
        # Preserve the existing (ndarray-like) `jpeg` variable used
        # downstream by wrapping the bytes with numpy.frombuffer so any
        # code that already calls .tobytes() or slices still works.
        import numpy as _np
        jpeg = _np.frombuffer(_jpeg_bytes, dtype=_np.uint8) if _jpeg_bytes else _np.zeros(0, dtype=_np.uint8)

        redis_client = _get_timeline_redis()

        # Store in Redis list (FIFO with max length)
        redis_key = f"{cfg.TIMELINE_REDIS_PREFIX}{camera_id}"
        ts = capture_t if capture_t else time.time()
        meta = {"d_path": d_path, "encoder": encoder, "orig_h": h, "orig_w": w}
        frame_data = pickle.dumps((ts, jpeg.tobytes(), detections, meta))

        # Use Redis pipeline for atomic operations
        pipe = redis_client.pipeline()
        pipe.rpush(redis_key, frame_data)  # Add to right (newest)
        pipe.ltrim(redis_key, -buffer_size, -1)  # Keep only last N frames (from config)
        pipe.execute()

        cfg.timeline_frame_counter += 1
        try:
            redis_client.publish("ws:timeline_update", str(camera_id))
        except Exception:
            pass
    except Exception as e:
        logger.error(f"Timeline add frame error: {e}", exc_info=True)

def calculate_distance(box, obj):
    box_center_x = (box['xmin'] + box['xmax']) / 2
    box_center_y = (box['ymin'] + box['ymax']) / 2
    obj_center_x = (obj['xmin'] + obj['xmax']) / 2
    obj_center_y = (obj['ymin'] + obj['ymax']) / 2
    return math.sqrt((box_center_x - obj_center_x) ** 2 + (box_center_y - obj_center_y) ** 2)

def calculate_iou_child(parent, child):
    """
    Calculate Intersection over Union (IoU) between two bounding boxes.
    Parameters:
        parent (dict): Bounding box 1 with keys 'xmin', 'ymin', 'xmax', 'ymax'.
        child (dict): Bounding box 2 with keys 'xmin', 'ymin', 'xmax', 'ymax'.

    Returns:
        float: IoU value (0 to 1), or 0 if no collision.
    """
    # Find the coordinates of the intersection rectangle
    inter_x_min = max(parent['xmin'], child['xmin'])
    inter_y_min = max(parent['ymin'], child['ymin'])
    inter_x_max = min(parent['xmax'], child['xmax'])
    inter_y_max = min(parent['ymax'], child['ymax'])

    # Check if there is an intersection
    if inter_x_min < inter_x_max and inter_y_min < inter_y_max:
        inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
        # parent_area = (parent['xmax'] - parent['xmin']) * (parent['ymax'] - parent['ymin'])
        child_area = (child['xmax'] - child['xmin']) * (child['ymax'] - child['ymin'])

        # IoU = Intersection Area / Union Area
        # union_area = parent_area + child_area - inter_area
        return inter_area / child_area
    else:
        return 0.0

def otsu_threshold(img):
    return cv2.threshold(img, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]

def adaptive_gaussian(img):
    return cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)

def adaptive_mean(img):
    return cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 2)

def clahe_threshold(img):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return cv2.threshold(clahe.apply(img), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]

def preprocess_and_decode(stage_name, preprocess_func, cropped_dm_gray, dm_chars_sizes):
    """Helper function to apply preprocessing and decode the image."""
    try:
        processed_image = preprocess_func(cropped_dm_gray)
        # 4.0.431 — bounded: without a timeout libdmtx can grind on a noisy crop for a long
        # time, holding one of the 4 pool workers (and the caller waiting on it).
        decoded_dm_raw = pylibdmtx.decode(processed_image, timeout=1500, max_count=1)
        if decoded_dm_raw:
            decoded_dm = decoded_dm_raw[0][0].decode('utf-8')
            if len(decoded_dm) in dm_chars_sizes:
                return decoded_dm, processed_image, stage_name
    except Exception as e:
        return None, None, stage_name
    return None, None, stage_name

stages = [
    ("otsu", otsu_threshold),
    ("adaptive_gaussian", adaptive_gaussian),
    ("adaptive_mean", adaptive_mean),
    ("clahe", clahe_threshold),
]


def decode_dm(frame_name, frame, yolo_object, iterator, dm_chars_sizes=[13,19,26]):
    try:
        # Pre-calculate bounding box coordinates
        ymin = max(0, int(yolo_object['ymin']) - 10)
        ymax = min(frame.shape[0], int(yolo_object['ymax']) + 10)
        xmin = max(0, int(yolo_object['xmin']) - 10)
        xmax = min(frame.shape[1], int(yolo_object['xmax']) + 10)
        cropped_dm = frame[ymin:ymax, xmin:xmax]

        # Convert to grayscale
        cropped_dm_gray = cv2.cvtColor(cropped_dm, cv2.COLOR_BGR2GRAY)

        # Start decoding (uses shared process pool — no fork overhead per call)
        pool = _get_dm_pool()
        futures = [
            pool.submit(preprocess_and_decode, stage_name, preprocess, cropped_dm_gray, dm_chars_sizes)
            for stage_name, preprocess in stages
        ]
        for future in futures:
            # 4.0.431 — bounded wait (was unbounded: one stuck decode blocked this caller)
            try:
                decoded_dm, processed_image, stage_name = future.result(timeout=10)
            except _FutTimeout:
                continue
            if decoded_dm:
                # Optionally save the image for debugging
                name_dm = os.path.join("raw_images", f"{frame_name}_{decoded_dm}_{iterator}_{stage_name}_dm.jpg")
                cv2.imwrite(name_dm, processed_image)
                return decoded_dm

        return None

    except BrokenProcessPool as e:
        # 4.0.431 — a pool child died (e.g. OOM-killed): the pool is unusable for good and
        # DM decoding silently stayed off until MVE restarted. Drop it; the next call
        # builds a fresh one.
        global _dm_process_pool
        logger.error(f"DataMatrix decode pool broke ({e}) — rebuilding it on the next decode")
        # 4.0.450 — drop only the pool THIS call used: another thread may already have
        # replaced it with a fresh one, which this used to shut down again
        _used = locals().get("pool")
        with _dm_pool_lock:
            if _used is not None and _dm_process_pool is _used:
                try:
                    _used.shutdown(wait=False)
                except Exception:
                    pass
                _dm_process_pool = None
        return None
    except Exception as e:
        logger.error(f"Decoding failed: {frame_name} - {e}")
        return None

def nest_objects(yolo_results, custom_parent_list=None, overlap_threshold=0.6):
    """
    Nest objects detected by YOLO based on spatial hierarchy.

    Parameters:
        yolo_results (list): List of YOLO detection results, each containing:
            - 'name': The detected object's class name
            - 'xmin': The minimum x-coordinate of the bounding box
            - 'ymin': The minimum y-coordinate of the bounding box
            - 'xmax': The maximum x-coordinate of the bounding box
            - 'ymax': The maximum y-coordinate of the bounding box
            - 'confidence': The confidence score of the detection.

        custom_parent_list (list): List of object names considered as parents.
                                   If None, derives from per-class audio_settings
                                   role=parent (4.0.58 unified path). If audio
                                   settings can't be loaded or no class is
                                   flagged parent, falls back to cfg.PARENT_OBJECT_LIST
                                   for backwards compat.

    Returns:
        dict: Nested structure of objects with parents ("box", "pack") and their children.
               If no parents found, all objects are nested under a single virtual "_root" parent.
    """
    try:
        # 4.0.58 — parent list is derived from the per-class ROLE dropdown
        # (role=parent) that lives in the Process tab.
        # 4.0.67 — FIX: use the CACHED audio_settings map instead of
        # cfg.load_service_config() on every frame batch. Prior code did a
        # full JSON file read + parse of `.env.prepared_query_data` per
        # detection frame → under high FPS + math_inference feature spew,
        # that was hundreds of file reads/sec, which starved MVE's uvicorn
        # for CPU + fs cache and made the dashboard unresponsive on vteam12.
        # `_get_audio_settings_map()` refreshes every 5s (see _STORE_TTL),
        # so operator changes still take effect quickly.
        if custom_parent_list is not None:
            parent_list = custom_parent_list
        else:
            parent_list = None
            try:
                audio_map = _get_audio_settings_map() or {}
                role_parents = [
                    cls for cls, cfg_row in audio_map.items()
                    if isinstance(cfg_row, dict) and cfg_row.get("role") == "parent"
                ]
                # Empty list is INTENTIONAL — operator hasn't flagged anything
                # as parent, so nothing should count as a parent → everything
                # nests under synthetic _root (the "no parents" branch below).
                if audio_map:
                    parent_list = role_parents
            except Exception as _pe:
                logger.debug(f"nest_objects: audio_settings load failed, using cfg fallback: {_pe}")
            if parent_list is None:
                parent_list = cfg.PARENT_OBJECT_LIST
        # Filter out empty strings from parent list
        effective_parent_list = [p for p in parent_list if p.strip()]

        parents = [obj for obj in yolo_results if obj['name'] in effective_parent_list]
        children = [obj for obj in yolo_results if obj['name'] not in effective_parent_list]

        # Create a nested dictionary to store results
        nested_results = {'parents': []}

        # If no parents detected, nest all objects under virtual _root parent
        if not parents:
            if yolo_results:
                all_objects = list(yolo_results)
                nested_results['parents'].append({
                    'name': '_root',
                    'xmin': 0,
                    'ymin': 0,
                    'xmax': 0,
                    'ymax': 0,
                    'confidence': 1.0,
                    'children': all_objects
                })
            return nested_results

        # Normal parent-child nesting logic
        for parent in parents:
            parent_children = []

            # Check if children are within the parent bounding box
            for child in children:
                if calculate_iou_child(parent, child) > overlap_threshold:
                    parent_children.append(child)

            # Add parent and its children to the nested structure
            nested_results['parents'].append({
                'name': parent['name'],
                'xmin': parent['xmin'],
                'ymin': parent['ymin'],
                'xmax': parent['xmax'],
                'ymax': parent['ymax'],
                'confidence': parent['confidence'],
                'children': parent_children
            })

        return nested_results

    except Exception as e:
        logger.error(f"Nesting error: {e}")
        return None

def decode_objects(frame_name, frame, nested_object, iterator=0, query_data=None, confidence_threshold=0.8, overlap_threshold=0.2, dm_chars_sizes=[13,19,26]):
    """
    Decode multiple DataMatrix objects inside nested objects and handle fallback logic based on query data.

    Parameters:
        frame_name (str): Name of the current frame.
        frame (object): The current frame or image data.
        nested_object (dict): The nested structure containing parent-child object data.
        iterator (int): Iterator for frame processing.
        query_data (list): List of pre-defined query data for matching (uses global prepared_query_data if None).
        confidence_threshold (float): Minimum confidence required to consider a match.
        overlap_threshold (float): Minimum IOU required to consider overlap.
        dm_chars_sizes (list): Minimum character length required for a valid DataMatrix.

    Returns:
        str: The decoded DataMatrix or fallback value.
    """
    # Use global prepared_query_data if query_data is not provided
    if query_data is None:
        query_data = prepared_query_data

    try:
        # Helper function to decode a DataMatrix within a region of the frame

        # Step 1: Look for a DataMatrix inside the label region
        label_list = []
        datamatrix_list = []
        sticker_list = []

        for child in nested_object['children']:
            if child['name'] == 'label':  # Find label object
                label_list.append(child)
            elif child['name'] == 'datamatrix':  # Find DataMatrix objects
                datamatrix_list.append(child)
            elif child['name'] in ['mix_st', 'nrs_st' , 'sen_st' , 'chml_st' , 'lvn_st' , 'chml_lvn_st']:
                sticker_list.append(child)

        # If both label and datamatrix exist, check if the datamatrix is inside the label
        if label_list and datamatrix_list:
            for label in label_list:
                for datamatrix in datamatrix_list:
                    overlap_iou = calculate_iou_child(label, datamatrix)
                    if overlap_iou >= overlap_threshold:
                        decoded_dm = decode_dm(frame_name, frame, datamatrix, iterator, dm_chars_sizes=dm_chars_sizes)
                        if isinstance(decoded_dm, str) and decoded_dm.isalnum():
                            return 1 , decoded_dm  # Return the first valid DataMatrix inside the label

        # Step 2: If no DataMatrix inside label, check DataMatrix inside the parent (box/pack)
        for child in nested_object['children']:            
            if ( child['name'] == 'datamatrix' and sticker_list == []):
                decoded_dm = decode_dm(frame_name, frame, child, iterator, dm_chars_sizes=dm_chars_sizes)
                if isinstance(decoded_dm, str) and decoded_dm.isalnum():
                    return 2 , decoded_dm  # Return the first valid DataMatrix inside the parent

        # Step 3: Check if there is mark/unmark
        mark_list = [child for child in nested_object['children'] if child['name'] == "mark"]
        unmark_list = [child for child in nested_object['children'] if child['name'] == "unmark"]
        if mark_list and unmark_list:
            checkboxes_distances = [
                (obj, calculate_distance(nested_object, obj), "mark") for obj in mark_list
            ] + [
                (obj, calculate_distance(nested_object, obj), "unmark") for obj in unmark_list
            ]
            checkboxes_distances.sort(key=lambda x: x[1])  # Sort by distance
            mark_index = next((i for i, checkbox in enumerate(checkboxes_distances) if checkbox[2] == "mark"), None)
            nested_object['children'].append({
                'name': str(mark_index),
                'xmin': 0,
                'ymin': 0,
                'xmax': 0,
                'ymax': 0,
                'confidence': 0.9
            })

        # Step 4: Check for fallback
        best_match = None
        highest_avg_confidence = 0

        try:
            for obj in query_data:
                # 3.21.20 — Defensive: skip non-dict / missing-chars entries so we
                # don't blow up the DataMatrix decode path when query_data contains
                # a stray string (seen on PVB after upstream code changes upstream
                # serialization). The error was harmless (logged in a try/except,
                # didn't kill inference) but spammed the log thousands of lines/min.
                if not isinstance(obj, dict) or "chars" not in obj:
                    continue
                # Always include parent name in matching (including _root)
                labels_to_match = [nested_object['name']] + [child['name'] for child in nested_object['children']]
                confidences_to_avg = [nested_object['confidence']] + [child['confidence'] for child in nested_object['children']]

                match = all(
                    any(
                        label in sublist_item for sublist_item in sublist
                        for label in labels_to_match
                    ) for sublist in obj["chars"]
                )

                if match:
                    matched_confidences = confidences_to_avg
                    avg_confidence = sum(matched_confidences) / len(matched_confidences) if matched_confidences else 0

                    if avg_confidence >= confidence_threshold and avg_confidence > highest_avg_confidence:
                        best_match = obj
                        highest_avg_confidence = avg_confidence

            if best_match:
                name_dm = os.path.join("raw_images", f"{frame_name}_{best_match['dm']}_{iterator}_dm.jpg")
                os.makedirs(os.path.dirname(name_dm), exist_ok=True)

                for res in nested_object['children']:
                    cv2.rectangle(frame, (int(res['xmin']), int(res['ymin'])),(int(res['xmax']), int(res['ymax'])), (100, 150, 250), 4)
                    text = f"{res['name']} {res['confidence']:.2f}"
                    font = cv2.FONT_HERSHEY_COMPLEX
                    font_scale = 1
                    font_color = (255, 255, 255)
                    thickness = 1
                    text_size, _ = cv2.getTextSize(text, font, font_scale, thickness)
                    text_w, text_h = text_size
                    x, y = int(res['xmin']), int(res['ymin'])
                    bottom_left = (x, y)
                    cv2.rectangle(frame, bottom_left, (x + text_w, y - text_h), (120, 120, 120), -1)
                    cv2.putText(frame, text, bottom_left, font, font_scale, font_color, thickness)

                # Save the annotated image
                # For _root objects (no bounding box), save the entire frame
                if nested_object['name'] == '_root':
                    cv2.imwrite(name_dm, frame)
                else:
                    cv2.imwrite(name_dm, frame[int(nested_object['ymin']):int(nested_object['ymax']), int(nested_object['xmin']):int(nested_object['xmax'])])

                if len(best_match["dm"]) in dm_chars_sizes:
                    if sticker_list != []:
                        return 0 , best_match["dm"]
                    else:
                        return 4 , best_match["dm"]
                else:
                    return 4 , None

            return 4 , None

        except Exception as e:
            logger.error(f"Error in decode_objects: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return 4 , None

    except Exception as e:
        logger.error(f"Error in decode_objects: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return 4 , None


def process_frame(frame, capture_mode, capture_t=None, encoder=None, precomputed_yolo=None, shipment=None):
    _stored = False     # 4.0.449 — the result row is written (an error after it ≠ inference failure)
    try:

        frame_id, jpeg_bytes = frame
        frame_path = os.path.join("raw_images", f"{frame_id}.jpg")

        # 4.0.60 — Snapshot the shipment ONCE at the top of the frame's processing
        # window. Previously this function read the shipment twice (Redis at
        # ~1361 for the DB row, and _watcher.shipment at ~1571 for the audio
        # queue message), which produced a torn state at every shipment
        # boundary: the CSV row could say NEW while the audio queue said OLD
        # for the same physical frame. Reading once and threading the value
        # through both writes eliminates that window per-frame regardless of
        # how the shipment was set (API vs barcode) and regardless of Redis
        # eviction. Preference is the in-memory `_watcher.shipment` (source
        # of truth for this MVE process) with Redis as fallback only if the
        # watcher is unavailable (e.g. rare boot race).
        capture_shipment = "no_shipment"
        try:
            if shipment:
                # 4.0.449 — the shipment recorded AT CAPTURE (frames_data): a replay (up to
                # 10 min later, common after a YOLO outage) was filed under whatever shipment
                # was live by then, while its image sat in the old shipment's folder
                capture_shipment = str(shipment)
            elif _watcher is not None and getattr(_watcher, "shipment", None):
                capture_shipment = str(_watcher.shipment)
            else:
                _r_val = _get_timeline_redis().get("shipment")
                if isinstance(_r_val, bytes) and _r_val:
                    capture_shipment = _r_val.decode('utf-8')
        except Exception:
            pass

        if jpeg_bytes is not None:
            # In-memory path: decode JPEG bytes directly (no disk I/O)
            img_array = np.frombuffer(jpeg_bytes, dtype=np.uint8)
            image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            img_bytes = jpeg_bytes  # Already encoded — skip cv2.imencode entirely
        else:
            # Fallback: legacy disk path (backward compatibility / retry)
            for _wait in range(100):  # Up to 1 second
                if os.path.exists(frame_path) and os.path.getsize(frame_path) > 0:
                    break
                time.sleep(0.01)
            image = cv2.imread(frame_path)
            img_encoded = cv2.imencode('.jpg', image)[1]
            img_bytes = img_encoded.tobytes()

        if image is None:
            logger.error(f"Failed to decode image for {frame_id}")
            return None

        # Use pipeline manager if available, otherwise fallback to legacy req_predict.
        # v4.0.82 — if precomputed_yolo is supplied (batched dispatch upstream already ran
        # yolo for this image), skip the per-image call and reuse the precomputed result.
        start_time = time.time()
        model_name_used = "unknown"

        if precomputed_yolo is not None:
            yolo_res, model_name_used = precomputed_yolo
        elif _pipeline_manager:
            yolo_res, model_name_used = _pipeline_manager.run_inference(
                img_bytes, _pipeline_manager.stream_key(frame_id))   # 4.0.445 — per-camera stride
        else:
            # 4.0.449 — the legacy req_predict fallback is gone (a PipelineManager is always
            # created at boot; on failure it returned "[]" = a clean product)
            logger.error("No pipeline manager — inference not possible")
            yolo_res = None
        # 4.0.444 — None = inference FAILED for this frame (YOLO down / 500 / timeout).
        # It was stored as a frame with zero detections — a clean product — so a YOLO
        # outage passed every product as good. Return None: the caller retries once, then
        # (hot path) spills the frame to the cold queue for a replay, writing no false row.
        if yolo_res is None:
            logger.warning(f"Inference failed for {frame_id} ({model_name_used}) — frame will be retried / replayed")
            return None

        # 3.21.25 — auto-register newly-seen classes in audio_settings so they
        # appear as unticked cards in the Process tab. Combined with the strict
        # "show=True only" draw rule in services/draw_filters.py, this gives
        # operators a single Show toggle per class with no silent classes and
        # no unwanted defaults.
        _auto_register_classes(yolo_res)

        processing_time = time.time() - start_time
        elapsed_ms = processing_time * 1000

        # Track inference timing in Redis (cross-process safe)
        try:
            redis_client = _get_timeline_redis()
            redis_client.lpush("inference_times", str(elapsed_ms))
            redis_client.ltrim("inference_times", 0, 9)  # Keep last 10

            # Atomic counter: total inference frames processed (all workers)
            now = time.time()
            redis_client.incr("inf_frame_count")
            redis_client.lpush("inf_frame_timestamps", str(now))
            redis_client.ltrim("inf_frame_timestamps", 0, 1999)  # Keep last 2000

            # Legacy: single-worker frame interval (kept for backward compat)
            last_ts_raw = redis_client.get("last_inference_timestamp")
            if last_ts_raw:
                last_ts = float(last_ts_raw.decode('utf-8'))
                interval_ms = (now - last_ts) * 1000
                redis_client.lpush("frame_intervals", str(interval_ms))
                redis_client.ltrim("frame_intervals", 0, 9)
            redis_client.set("last_inference_timestamp", str(now))
        except Exception as e:
            logger.debug(f"Failed to track inference timing in Redis: {e}")

        # Cache frame_id for video feed to display processed image
        if _watcher:
            _watcher.latest_frame_id = frame_id

        # 4.0.0 — no more `_DETECTED.jpg` writes. The detections JSON on the
        # inference_results row is the only source of truth; the viewer renders
        # boxes on demand via GET /api/render_detected/<path>. Saves ~50% disk
        # across the fleet and removes any risk of stale/out-of-sync annotated
        # files. Operators get the same image (rendered <1ms after first cache
        # warm-up) and editing is now the default UX (no separate ✏️ Annotate
        # button needed).
        # 4.0.160 — enter the DB-write path whenever YOLO produced detections OR
        # the global Parent Object Color Check toggle is on. Prior code gated
        # this whole block on `yolo_res` alone, so on idle frames (line stopped
        # / YOLO returns []), no `_color` row was ever emitted even with the
        # feature on. Yolo-specific side effects (logger.info, audio events,
        # per-class lab_color / area extraction) still guard on `yolo_res`
        # separately so they no-op on empty frames.
        _color_feature_on = _get_color_feature_enabled()
        _has_yolo = bool(yolo_res) and len(yolo_res) > 0
        if _has_yolo or _color_feature_on:
            # 4.0.160 — normalise so downstream `for det in yolo_res:` is safe
            # when we entered on the color-feature branch and inference produced
            # None (or the pipeline manager path returned None).
            if yolo_res is None:
                yolo_res = []
            if _has_yolo:
                logger.info(f"Frame {frame_id}: {len(yolo_res)} detections recorded (model: {model_name_used}); annotated image will render on demand")

            # Attach camera ID to each detection for per-camera procedure filtering
            try:
                cam_id = int(frame_id.rsplit('_', 1)[-1])
            except (ValueError, IndexError):
                cam_id = 0
            # 4.0.486 — frame size on each detection so area rules can work in % of the frame
            try:
                _fh, _fw = int(image.shape[0]), int(image.shape[1])
            except Exception:
                _fh = _fw = 0
            for det in yolo_res:
                det['_cam'] = cam_id
                if _fw and _fh:
                    det['_fw'] = _fw
                    det['_fh'] = _fh

            # 3.22.2 — Extract L*a*b* color when EITHER
            #   (a) a color_delta procedure exists (legacy ejection path), OR
            #   (b) the operator opted a class in via audio_settings.<name>.color_e
            # In case (b) we only extract for the marked classes to save CPU.
            _classes_for_color = None  # None = "all" (legacy mode)
            if _has_color_delta_procedure():
                _classes_for_color = None
            else:
                _aud_for_color = _get_audio_settings_map()
                _classes_for_color = {
                    name for name, v in _aud_for_color.items()
                    if isinstance(v, dict) and v.get('color_e') is True
                }
            if _classes_for_color is None or _classes_for_color:
                _any_lab = False
                for det in yolo_res:
                    if _classes_for_color is not None and det.get('name') not in _classes_for_color:
                        continue
                    lab = extract_lab_color(image, det)
                    if lab is not None:
                        det['lab_color'] = lab
                        # 3.22.5 — absolute color magnitude:
                        #   E = √(L² + a² + b²)
                        # A single scalar per detection that doesn't depend on
                        # a moving baseline. Use in ejection procedures as a
                        # hard threshold ("eject when E < 30 or E > 100"), and
                        # show p5/p50/p95 of it on the Process tab card.
                        try:
                            L, a, b = float(lab[0]), float(lab[1]), float(lab[2])
                            det['E'] = round((L*L + a*a + b*b) ** 0.5, 2)
                        except (TypeError, ValueError, IndexError):
                            pass
                        _any_lab = True
                if _any_lab:
                    update_color_references(yolo_res, _product_id(frame_id))

            # 3.22.3 — Bbox area for classes with audio_settings.<name>.area == True.
            # YOLO's inference output doesn't include `area` natively (just xyxy
            # bbox), so without this we'd have problems any time a feature needs
            # area: ejection rules can't fire on it, math channels without bbox
            # have no fallback, the /api/area_stats SQL is verbose. Storing it
            # once at detection time means everything downstream just reads
            # `det.area`. Opt-in per class (same shape as ColorE) so storage
            # doesn't grow on classes nobody's tracking.
            _aud_for_area = _get_audio_settings_map()
            _classes_for_area = {
                name for name, v in _aud_for_area.items()
                if isinstance(v, dict) and v.get('area') is True
            }
            if _classes_for_area:
                for det in yolo_res:
                    if det.get('name') not in _classes_for_area:
                        continue
                    try:
                        w = float(det.get('xmax', 0)) - float(det.get('xmin', 0))
                        h = float(det.get('ymax', 0)) - float(det.get('ymin', 0))
                        if w > 0 and h > 0:
                            det['area'] = int(round(w * h))
                    except (TypeError, ValueError):
                        pass

            # Add audio notification with detected object names.
            # Per-class `min_confidence` from audio_settings gates which detections
            # reach the audio event stream (narrate/beep) — below the floor, the
            # class is silently suppressed even if narrate/beep are ticked. Default
            # min_confidence is 0 (no gate) so unconfigured classes behave as before.
            try:
                if yolo_res:
                    audio_map = _get_audio_settings_map()
                    audible = [
                        det for det in yolo_res
                        if float(det.get('confidence') or 0.0)
                           >= _min_conf_for(det.get('name'), audio_map)
                    ]
                    logger.info(
                        f"Processing {len(audible)}/{len(yolo_res)} detections for audio "
                        f"(others below per-class min_conf)"
                    )
                    if audible:
                        # Extract class names from detections (use 'name' if available, fallback to 'Class X')
                        detected_names = [det.get('name', f"Class {det.get('class', 'Unknown')}") for det in audible]
                        logger.info(f"Detected names: {detected_names}")

                        # Count occurrences of each class name
                        from collections import Counter
                        name_counts = Counter(detected_names)

                        # Create announcement text
                        objects_text = ", ".join([f"{count} {name}" for name, count in name_counts.items()])
                        logger.info(f"Audio notification text: {objects_text}")

                        # Format detections with class_name field for frontend
                        formatted_detections = [
                            {
                                "class_name": det.get('name', f"Class {det.get('class', 'Unknown')}"),
                                "confidence": det.get('confidence', 0),
                                "bbox": det.get('box', [])
                            }
                            for det in audible
                        ]

                        add_detection_event("object", {
                            "objects": objects_text,
                            "count": len(audible),
                            "frame_id": frame_id,
                            "detections": formatted_detections  # Add formatted detections array
                        })
                        logger.info(f"Detection event added successfully with {len(formatted_detections)} detections")
            except Exception as e:
                logger.error(f"Error creating detection event: {e}", exc_info=True)

            # Write inference result to database with model name.
            # Per-class "Store" opt-in (Process tab → Per-Object Configuration):
            # only persist detections whose class has store_objects[class]=True.
            # Default is OFF (no storage) — explicit opt-in. If no detections
            # pass the filter, skip the DB write entirely.
            try:
                inference_time_ms = int(processing_time * 1000)
                # 4.0.60 — use the capture-time shipment snapshot instead of a
                # fresh Redis read, so the DB row and the audio queue for
                # this frame always agree.
                shipment_str = capture_shipment

                store_map = _get_store_objects_map()
                audio_map = _get_audio_settings_map()
                # Two gates: Store=true (per-class DB opt-in) AND confidence >= min_conf
                # (per-class floor from audio_settings). Either gate failing skips the row.
                filtered = []
                for d in (yolo_res or []):
                    if not isinstance(d, dict):
                        continue
                    cls = d.get("name")
                    if not store_map.get(cls, False):
                        continue
                    if float(d.get("confidence") or 0.0) < _min_conf_for(cls, audio_map):
                        continue
                    filtered.append(d)
                # 4.0.159 — `_color` gated by the global "Parent Object Color
                # Check" toggle (Advanced tab). Feature semantics:
                #   • Toggle OFF → never emit `_color`; the chart heatmap +
                #     baseline/phase pickers stay hidden on the frontend.
                #   • Toggle ON and role="parent" designated on some class →
                #     STRICT: emit `_color` only when a parent-role detection
                #     is present in this frame (largest bbox wins). No _root
                #     fallback — a missing parent means "no colour sample for
                #     this frame" rather than "measure whatever's in view".
                #   • Toggle ON but NO role="parent" designated anywhere →
                #     fall back to whole-frame `_root` so the operator still
                #     sees SOMETHING while wiring up their parent class.
                # Parent lookup uses RAW yolo_res (not `filtered`): role is a
                # MEASUREMENT designation, not a storage decision, so Store=
                # False on the parent class no longer suppresses colour.
                # 4.0.161 — multi-parent emission. When multiple classes carry
                # role="parent" (e.g. `box` AND `PVB_FILM`), emit ONE `_color`
                # PER parent class detected in the frame (largest bbox per
                # class). The chart toolbar's "Parent class:" picker then
                # filters which one to display; baseline math groups by
                # (cam, phase, parent_class) so different physical products
                # don't share a median.
                # Prior code (v4.0.159/160) picked the single overall-largest
                # bbox → consecutive frames alternated which parent got measured,
                # breaking the baseline for both.
                # `_root` fallback still applies when NO class has role=parent.
                color_dets = []
                if _get_color_feature_enabled():
                    try:
                        import re as _re_color
                        phase_idx = 0
                        _pm = _re_color.search(r'_p(\d+)_\d+$', frame_id)
                        if _pm:
                            phase_idx = int(_pm.group(1))

                        parent_classes = {
                            cls for cls, cfg in (audio_map or {}).items()
                            if isinstance(cfg, dict) and cfg.get("role") == "parent"
                        }
                        H, W = image.shape[:2]

                        def _bbox_area(d):
                            return max(0.0, (d.get("xmax", 0) - d.get("xmin", 0))) * \
                                   max(0.0, (d.get("ymax", 0) - d.get("ymin", 0)))

                        # regions_to_measure: list of (region_np, source_str, parent_class, bbox_tuple)
                        regions_to_measure = []
                        if parent_classes:
                            # Group candidates by class → largest per class
                            by_class = {}
                            for d in (yolo_res or []):
                                if not isinstance(d, dict):
                                    continue
                                cn = d.get("name")
                                if cn not in parent_classes:
                                    continue
                                if float(d.get("confidence") or 0.0) < _min_conf_for(cn, audio_map):
                                    continue
                                prev = by_class.get(cn)
                                if prev is None or _bbox_area(d) > _bbox_area(prev):
                                    by_class[cn] = d
                            for cn, pd in by_class.items():
                                xmin = int(max(0, min(W, pd.get("xmin", 0))))
                                ymin = int(max(0, min(H, pd.get("ymin", 0))))
                                xmax = int(max(0, min(W, pd.get("xmax", W))))
                                ymax = int(max(0, min(H, pd.get("ymax", H))))
                                if xmax > xmin and ymax > ymin:
                                    regions_to_measure.append(
                                        (image[ymin:ymax, xmin:xmax], "parent", cn, (xmin, ymin, xmax, ymax))
                                    )
                        else:
                            # No parent designated → whole-frame fallback.
                            regions_to_measure.append((image, "_root", "", (0, 0, W, H)))

                        for region, source, parent_name, bbox in regions_to_measure:
                            try:
                                # OpenCV BGR→LAB: L in 0..255 (L*255/100), a/b in
                                # 0..255 (offset by +128). Convert back to CIE scale.
                                lab_img = cv2.cvtColor(region, cv2.COLOR_BGR2LAB)
                                L_mean, a_mean, b_mean, _ = cv2.mean(lab_img)
                                L_cie = float(L_mean) * 100.0 / 255.0
                                a_cie = float(a_mean) - 128.0
                                b_cie = float(b_mean) - 128.0
                                E_cie = (L_cie ** 2 + a_cie ** 2 + b_cie ** 2) ** 0.5
                                color_dets.append({
                                    "name": "_color",
                                    "L": round(L_cie, 2),
                                    "a": round(a_cie, 2),
                                    "b": round(b_cie, 2),
                                    "E": round(E_cie, 2),
                                    "phase": phase_idx,
                                    "source": source,                # "parent" | "_root"
                                    "parent_class": parent_name,     # class name, or "" for _root
                                    "confidence": 1.0,
                                    "xmin": bbox[0], "ymin": bbox[1],
                                    "xmax": bbox[2], "ymax": bbox[3],
                                })
                            except Exception as _pe:
                                logger.debug(f"per-region color compute failed for {frame_id}/{parent_name}: {_pe}")
                    except Exception as _ce:
                        logger.debug(f"color metric compute failed for {frame_id}: {_ce}")

                if color_dets:
                    filtered.extend(color_dets)

                if filtered:
                    # 4.0.0 — `annotated_path` (the on-disk _DETECTED.jpg) no longer
                    # exists because the pipeline doesn't write a separate annotated
                    # file. We persist the RAW path instead; the viewer renders the
                    # boxes on demand from this row's `detections` JSON via
                    # `/api/render_detected/<raw_path>`. Keeping the `_DETECTED.jpg`
                    # suffix in the DB would also work (the render endpoint strips
                    # it), but the raw path is the canonical resource going forward.
                    # 4.0.23 — removed Redis SETNX dedupe added in 4.0.22.
                    # The dedupe was masking the real bug (multi-phase capture
                    # filename collision in watcher.py), and now that paths
                    # carry the phase index there's no path-level collision to
                    # dedupe against. Any further duplicate writes will be
                    # visible in DB so we can diagnose them instead of silently
                    # dropping data.
                    raw_image_path = os.path.join("raw_images", f"{frame_id}.jpg")
                    # 4.0.286 — stamp the COMPACT pipeline + capture ids so charts can
                    # filter/colour detections by pipeline and resolve that pipeline's
                    # classes. Names/classes are foreign-keyed from config, not stored here.
                    _pid = None
                    _cid = None
                    try:
                        _cp = _pipeline_manager.current_pipeline if _pipeline_manager else None
                        _pid = getattr(_cp, "id", None) if _cp else None
                    except Exception:
                        _pid = None
                    try:
                        _sm = getattr(_app.state, "state_manager", None) if (_app is not None and hasattr(_app, "state")) else None
                        _cs = getattr(_sm, "current_state", None) if _sm else None
                        _cid = getattr(_cs, "id", None) if _cs else None
                    except Exception:
                        _cid = None
                    write_inference_to_db(
                        shipment=shipment_str,
                        image_path=raw_image_path,
                        detections=filtered,
                        inference_time_ms=inference_time_ms,
                        model_used=model_name_used,
                        encoder_value=encoder,  # 3.21.0: roll position per detection
                        pipeline_id=_pid,       # 4.0.286: compact inference-pipeline id
                        capture_id=_cid,        # 4.0.286: compact capture-state id
                        capture_t=capture_t,    # 4.0.462: the row's time = capture time
                    )
                    _stored = True

                # 4.0.449 — the per-FRAME eject evaluation that ran here is gone. It saw ONE
                # camera / phase, wrote ejection_events and fired shipment_close on its own
                # (an event row for a product the group evaluation passed), and it ran even
                # with the ejector off. The group evaluation in main._process_frame_batch (all
                # cameras of the product, every path) is the one decision; it now also runs
                # with the ejector off, so these analytics keep working.
                # The encoder stamp stays: it is the stable ejection_events dedupe key.
                if yolo_res:
                    for _d in yolo_res:
                        if isinstance(_d, dict) and "_encoder" not in _d:
                            _d["_encoder"] = encoder if encoder is not None else 0
            except Exception as e:
                logger.error(f"Failed to write inference to DB: {e}")

        # Push inferenced frame to timeline with detection data for bbox overlay
        try:
            cam_id = int(frame_id.rsplit('_', 1)[-1])
            add_frame_to_timeline(cam_id, image, capture_t=capture_t, detections=yolo_res if yolo_res else None, d_path=frame_id, encoder=encoder)
        except Exception as e:
            logger.debug(f"Timeline push after inference failed: {e}")

        frame_data = [frame_id, image, yolo_res, 5]

        if yolo_res:
            nested = nest_objects(yolo_res)
            q = 0

            # 4.0.461 — the Advanced-tab DataMatrix settings (they were saved, then never passed)
            _dm_kw = {"confidence_threshold": cfg.DM_CONFIDENCE_THRESHOLD,
                      "overlap_threshold": cfg.DM_OVERLAP_THRESHOLD,
                      "dm_chars_sizes": cfg.DM_CHARS_SIZES}
            if capture_mode == "multiple":

                for n in nested["parents"]:
                    priority , dm = decode_objects(frame_id, frame_data[1], n, q, **_dm_kw)
                    q += 1
                    frame_data[3] = priority
                    frame_data.append(dm)

            elif capture_mode == "single":

                dm_polling_list = []
                for n in nested["parents"]:
                    priority , dm = decode_objects(frame_id, frame_data[1], n, q, **_dm_kw)
                    q = q + 1
                    dm_polling_list.append({ "dm" : dm, "priority" : priority , "x_center" : (n["xmin"]+n["xmax"])/2, "area" : (n["xmax"] - n["xmin"])*(n["ymax"] - n["ymin"]) } )
                filtered_dm_polling_list = [obj for obj in dm_polling_list if obj["dm"] is not None]

                if filtered_dm_polling_list:
                    overall_center = sum(obj["x_center"] for obj in filtered_dm_polling_list) / len(filtered_dm_polling_list)
                    filtered_dm_polling_list.sort(key=lambda obj: (abs(obj["x_center"] - overall_center), -obj["area"]))
                    largest_area_object = max(filtered_dm_polling_list, key=lambda obj: obj["area"], default=None)
                    # Determine the result
                    if largest_area_object["dm"] is not None:
                        frame_data.append(largest_area_object["dm"])  # Return the largest area object's "dm"
                        frame_data[3] = largest_area_object["priority"]
                    else:
                        # Fallback to the most centered object's "dm"
                        most_centered_object = filtered_dm_polling_list[0]
                        if most_centered_object["dm"] is not None:
                            frame_data.append(most_centered_object["dm"])
                            frame_data[3] = most_centered_object["priority"]
                        else:
                            # Fallback to the first non-None "dm" in the list
                            first_non_none_object = next((obj for obj in filtered_dm_polling_list if obj["dm"] is not None), None)
                            frame_data.append(first_non_none_object["dm"] if first_non_none_object else None)
                            frame_data[3] = first_non_none_object["priority"]
                else:
                    frame_data.append(None)
        frame_data[1] = None # make the frame light by deleteing image part
        queue_message = {
            "ts": frame_data[0],
            "dms": frame_data[4:],
            "priority": frame_data[3],
            "detection" : frame_data[2],
            "shipment": capture_shipment  # 4.0.60 — same snapshot as the DB row above
        }

        return queue_message, frame_data

    except Exception as e:
        logger.error(f"Error processing frame {frame.get('frame_id') if isinstance(frame, dict) else (frame[0] if isinstance(frame, (list, tuple)) and frame else '?')}: {e}")
        if _stored:
            # 4.0.449 — the result row is already in the DB: returning None here made the
            # caller treat it as an inference failure → retry + up to 5 cold replays, each
            # writing ANOTHER row (and timeline / audio entries), and the product was never
            # eject-evaluated. Hand back what we have instead.
            try:
                _fid = frame[0]
                _dets = yolo_res if isinstance(yolo_res, list) else []
                return ({"ts": _fid, "dms": [None], "priority": 5, "detection": _dets,
                         "shipment": capture_shipment}, [_fid, None, _dets, 5, None])
            except Exception:
                pass
        return None

def most_frequent_string(dms_list):
    """Find the most frequent string in the list of 'dms[0]'."""
    counter = Counter(dms_list)
    return counter.most_common(1)[0][0] if counter else None

def process_frame_helper(frame, capture_t=None, encoder=None, precomputed_yolo=None, shipment=None):
    # v4.0.125 — accept and forward `precomputed_yolo` so the v4.0.82
    # batched-YOLO callsite in main.py:886 stops raising TypeError on
    # every frame. Without this, `_process_frame_batch`'s
    # `use_precomputed=True` branch dies immediately, workers crash, hot
    # queue backs up to CRITICAL and Inf FPS reads 0. Bug has been in
    # every build since v4.0.82 (2026-07-11) but only fires when the
    # batched-YOLO path is active (i.e. high capture load).
    # 4.0.461 — the configured capture mode (the Set button changed it; this ignored it)
    capture_mode = cfg.CAPTURE_MODE if cfg.CAPTURE_MODE in ("single", "multiple") else "single"
    return process_frame(frame, capture_mode, capture_t=capture_t, encoder=encoder, precomputed_yolo=precomputed_yolo,
                         shipment=shipment)

