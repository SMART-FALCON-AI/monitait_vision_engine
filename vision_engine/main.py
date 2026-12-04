import time
import json
import threading
import os
import logging
import queue
import psutil
from fastapi import FastAPI
from typing import Optional
import uvicorn

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Import all configuration (temporary bridge for refactoring)
from config import *
import config as cfg_module  # Direct module ref for syncing config changes

# Import extracted services
from services.state_machine import State, StateManager
from services.pipeline import PipelineManager
from services.camera import (
    CameraBuffer, safe_source, apply_camera_config_from_saved, DETECTED_CAMERAS,
)
from services.watcher import ArduinoSocket, set_state_manager, set_app
from services import detection
from services.detection import (
    evaluate_eject_from_detections, process_frame_helper, most_frequent_string,
)

logger.info(f"Auto-detected cameras: {DETECTED_CAMERAS}")

# Global state manager instance (initialized after watcher)
state_manager: Optional[StateManager] = None

# Global pipeline manager instance (initialized at startup)
pipeline_manager: Optional[PipelineManager] = None

# =============================================================================

# Read version from VERSION file (single source of truth)
# Docker: mounted at /code/VERSION; local dev: ../VERSION relative to main.py
_code_dir = os.path.dirname(os.path.abspath(__file__))
for _vpath in [os.path.join(_code_dir, 'VERSION'), os.path.join(_code_dir, '..', 'VERSION')]:
    if os.path.exists(_vpath):
        _version_file = _vpath
        break
else:
    _version_file = None
try:
    with open(_version_file) as _vf:
        APP_VERSION = _vf.read().strip()
except Exception:
    APP_VERSION = "0.0.0"

# Initialize FastAPI app
app = FastAPI(
    title="MonitaQC Vision Engine",
    description="Industrial quality control and object detection platform",
    version=APP_VERSION
)

# Mount static files
from fastapi.staticfiles import StaticFiles


# v4.0.220 — the dashboard HTML (static/status.html) is reachable BOTH via the
# GET /status route (which already sends no-cache) AND directly at
# /static/status.html through this mount, where StaticFiles sends only ETag +
# Last-Modified and NO Cache-Control. RFC 7234 heuristic freshness then lets the
# browser reuse a STALE cached HTML document (the versioned ?v= busters only
# refresh the JS/CSS it pulls in, never the HTML document URL). That is why edits
# kept "not landing" until a hard refresh. Stamp no-cache on *.html only, so the
# HTML always revalidates while the versioned JS/CSS/vendor assets stay cacheable.
class _NoCacheHTMLStaticFiles(StaticFiles):
    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        try:
            if str(path).lower().endswith(".html"):
                response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
                response.headers["Pragma"] = "no-cache"
                response.headers["Expires"] = "0"
        except Exception:
            pass
        return response


try:
    app.mount("/static", _NoCacheHTMLStaticFiles(directory="static"), name="static")
except Exception as e:
    logger.warning(f"Could not mount static directory: {e}")

# Global reference to watcher instance (set after ArduinoSocket initialization)
watcher_instance = None

def apply_config_settings(config, watcher_inst=None, full_data=None, boot=False):
    """Apply configuration settings from a config dict.

    This is a helper function used by startup loading, API endpoints, and config upload.

    Args:
        config: Service configuration dict
        watcher_inst: Watcher instance
        full_data: Full data file (including root-level keys like timeline_config)
    Returns tuple of (settings_applied: dict, cameras_loaded: int).
    """
    global EJECTOR_ENABLED, EJECTOR_OFFSET, EJECTOR_DELAY, EJECTOR_DURATION, EJECTOR_POLL_INTERVAL
    global CAPTURE_MODE, REMOVE_RAW_IMAGE_WHEN_DM_DECODED
    global PARENT_OBJECT_LIST, HISTOGRAM_ENABLED, HISTOGRAM_SAVE_IMAGE
    global CHECK_CLASS_COUNTS_ENABLED, CHECK_CLASS_COUNTS_CLASSES, CHECK_CLASS_COUNTS_CONFIDENCE
    global DM_CHARS_SIZES, DM_CONFIDENCE_THRESHOLD, DM_OVERLAP_THRESHOLD
    global STORE_ANNOTATION_ENABLED, ENFORCE_PARENT_OBJECT
    global YOLO_INFERENCE_URL, GRADIO_MODEL, GRADIO_CONFIDENCE_THRESHOLD
    global capture_mode, remove_raw_image_when_dm_decoded, parent_object_list
    global SERIAL_MODE

    settings_applied = {}

    # 4.0.195 — normalise raw /dev/videoN camera sources to their stable
    # /dev/v4l/by-path/pci-... equivalents BEFORE any camera-open code
    # runs. Per [[feedback_cameras_pci_path_always]], the invariant is
    # that config never stores a raw /dev/videoN — that number is kernel-
    # plug-order and shifts across boots, causing the "same cameras
    # always fail" bug on kiancord. Runs on EVERY boot and every
    # /api/cameras/config/upload since apply_config_settings is on the
    # hot path for both. Idempotent — no-op when nothing to change.
    try:
        from services.camera import normalize_camera_sources_to_by_path
        _cam_changes = normalize_camera_sources_to_by_path(config)
        if _cam_changes:
            logger.info(
                f"[CAM-NORMALIZE] upgraded {len(_cam_changes)} camera source(s) "
                f"from raw /dev/videoN to /dev/v4l/by-path"
            )
            for _cid, (_old, _new) in _cam_changes.items():
                logger.info(f"[CAM-NORMALIZE]   cam {_cid}: {_old}  ->  {_new}")
            # Persist to DB so the next boot reads the by-path form directly.
            try:
                from config import save_data_file, config_db_was_down_at_load
                # 4.0.352 TIMELINE-PERSIST — if we booted on a stale disk fallback
                # because the DB was DOWN, do NOT write back: it would clobber the
                # good DB config (timeline_config/procedures) once the DB recovers.
                if config_db_was_down_at_load():
                    logger.warning("[CAM-NORMALIZE] DB was down at boot — by-path upgrade applied in-memory but persist DEFERRED to avoid clobbering DB config")
                else:
                    _payload = full_data if isinstance(full_data, dict) else {}
                    _payload["service_config"] = config
                    if not save_data_file(_payload):
                        logger.warning("[CAM-NORMALIZE] save_data_file returned False — DB may be unreachable; in-memory config still upgraded")
            except Exception as _pe:
                logger.warning(f"[CAM-NORMALIZE] persist failed: {_pe}")
    except Exception as _ne:
        logger.warning(f"[CAM-NORMALIZE] normalise failed: {_ne}")

    # Apply inference module configuration
    if "inference" in config:
        modules = config["inference"].get("modules", {})
        current_module = config["inference"].get("current_module")

        if current_module and current_module in modules:
            active_module = modules[current_module]
            YOLO_INFERENCE_URL = active_module.get("inference_url", YOLO_INFERENCE_URL)
            GRADIO_MODEL = active_module.get("inference_model", GRADIO_MODEL)
            GRADIO_CONFIDENCE_THRESHOLD = active_module.get("inference_min_confidence", GRADIO_CONFIDENCE_THRESHOLD)
            settings_applied["inference"] = True

            logger.info(f"Inference module loaded: {active_module.get('name', current_module)}")
            logger.info(f"  URL: {YOLO_INFERENCE_URL}")
            logger.info(f"  Model: {GRADIO_MODEL}")
            logger.info(f"  Min Confidence: {GRADIO_CONFIDENCE_THRESHOLD}")
    elif "infrastructure" in config:
        # Legacy support for old config format
        YOLO_INFERENCE_URL = config["infrastructure"].get("yolo_url", YOLO_INFERENCE_URL)
        GRADIO_MODEL = config["infrastructure"].get("gradio_model", GRADIO_MODEL)
        GRADIO_CONFIDENCE_THRESHOLD = config["infrastructure"].get("gradio_confidence", GRADIO_CONFIDENCE_THRESHOLD)
        settings_applied["infrastructure"] = True
        logger.info(f"Infrastructure (legacy): YOLO URL={YOLO_INFERENCE_URL}, Gradio Model={GRADIO_MODEL}, Confidence={GRADIO_CONFIDENCE_THRESHOLD}")

    # Apply serial mode from infrastructure config
    if "infrastructure" in config:
        saved_serial_mode = config["infrastructure"].get("serial_mode")
        if saved_serial_mode:
            SERIAL_MODE = saved_serial_mode
            # Update watcher if it exists
            if watcher_inst:
                watcher_inst.serial_mode = SERIAL_MODE
            settings_applied["serial_mode"] = True
            logger.info(f"Serial mode loaded from config: {SERIAL_MODE}")
        # 4.0.430 — operator's serial port / baud override (Hardware tab Set Port / Set
        # Baud Rate). Only these *_override keys (written by those buttons) — NOT
        # serial_port, which just mirrors .env at the last save.
        _sp = config["infrastructure"].get("serial_port_override")
        _sb = config["infrastructure"].get("serial_baudrate_override")
        if _sp or _sb:
            import config as _cfgmod
            _port = str(_sp or _cfgmod.WATCHER_USB)
            try:
                _baud = int(_sb or _cfgmod.SERIAL_BAUDRATE)
            except (TypeError, ValueError):
                _baud = _cfgmod.SERIAL_BAUDRATE
            _ok = True
            if watcher_inst and (_port != getattr(watcher_inst, "serial_port", None)
                                 or _baud != getattr(watcher_inst, "serial_baudrate", None)
                                 or not getattr(watcher_inst, "serial_available", False)):
                _ok, _err = watcher_inst.switch_serial(_port, _baud)
                if not _ok:
                    logger.warning(f"Serial override {_port} @ {_baud} could not be opened ({_err}) — keeping {watcher_inst.serial_port}")
            if _ok:
                _cfgmod.WATCHER_USB, _cfgmod.SERIAL_BAUDRATE = _port, _baud
                logger.info(f"Serial override loaded from config: {_port} @ {_baud}")

    # Apply AI configuration (load from DATA_FILE to Redis for runtime use)
    if "ai" in config and watcher_inst and watcher_inst.redis_connection:
        ai_model = config["ai"].get("model", "claude")
        ai_api_key = config["ai"].get("api_key", "")
        if ai_api_key:  # Only load if API key exists
            # 4.0.439 — guarded: Redis unreachable / still LOADING here raised out of this
            # whole function, skipping the ejector settings, timeline_config (procedures) and
            # camera configs below — the line then ran with NO ejection rules and the
            # timeline self-heal never started (the default flag was never set).
            try:
                watcher_inst.redis_connection.redis_connection.set("ai_model", ai_model)
                watcher_inst.redis_connection.redis_connection.set("ai_api_key", ai_api_key)
                settings_applied["ai"] = True
                logger.info(f"AI configuration loaded: model={ai_model}")
            except Exception as _aie:
                logger.warning(f"AI configuration not pushed to Redis at boot (non-fatal): {_aie}")

    # Apply ejector settings
    if "ejector" in config:
        EJECTOR_ENABLED = config["ejector"].get("enabled", EJECTOR_ENABLED)
        EJECTOR_OFFSET = config["ejector"].get("offset", EJECTOR_OFFSET)
        EJECTOR_DELAY = config["ejector"].get("delay", EJECTOR_DELAY)
        EJECTOR_DURATION = config["ejector"].get("duration", EJECTOR_DURATION)
        EJECTOR_POLL_INTERVAL = config["ejector"].get("poll_interval", EJECTOR_POLL_INTERVAL)
        settings_applied["ejector"] = True

    # Apply capture settings
    if "capture" in config:
        CAPTURE_MODE = config["capture"].get("mode", CAPTURE_MODE)
        capture_mode = CAPTURE_MODE
        settings_applied["capture"] = True

    # Apply image processing settings
    if "image_processing" in config:
        REMOVE_RAW_IMAGE_WHEN_DM_DECODED = config["image_processing"].get("remove_raw_image_when_dm_decoded", REMOVE_RAW_IMAGE_WHEN_DM_DECODED)
        PARENT_OBJECT_LIST = config["image_processing"].get("parent_object_list", PARENT_OBJECT_LIST)
        ENFORCE_PARENT_OBJECT = config["image_processing"].get("enforce_parent_object", ENFORCE_PARENT_OBJECT)
        remove_raw_image_when_dm_decoded = REMOVE_RAW_IMAGE_WHEN_DM_DECODED
        parent_object_list = PARENT_OBJECT_LIST
        settings_applied["image_processing"] = True

    # Apply histogram settings
    if "histogram" in config:
        HISTOGRAM_ENABLED = config["histogram"].get("enabled", HISTOGRAM_ENABLED)
        HISTOGRAM_SAVE_IMAGE = config["histogram"].get("save_image", HISTOGRAM_SAVE_IMAGE)
        settings_applied["histogram"] = True

    # Apply class count check settings
    if "class_count_check" in config:
        CHECK_CLASS_COUNTS_ENABLED = config["class_count_check"].get("enabled", CHECK_CLASS_COUNTS_ENABLED)
        CHECK_CLASS_COUNTS_CLASSES = config["class_count_check"].get("classes", CHECK_CLASS_COUNTS_CLASSES)
        CHECK_CLASS_COUNTS_CONFIDENCE = config["class_count_check"].get("confidence", CHECK_CLASS_COUNTS_CONFIDENCE)
        settings_applied["class_count_check"] = True

    # Apply datamatrix settings
    if "datamatrix" in config:
        DM_CHARS_SIZES = config["datamatrix"].get("chars_sizes", DM_CHARS_SIZES)
        DM_CONFIDENCE_THRESHOLD = config["datamatrix"].get("confidence_threshold", DM_CONFIDENCE_THRESHOLD)
        DM_OVERLAP_THRESHOLD = config["datamatrix"].get("overlap_threshold", DM_OVERLAP_THRESHOLD)
        settings_applied["datamatrix"] = True

    # Apply store annotation settings
    if "store_annotation" in config:
        STORE_ANNOTATION_ENABLED = config["store_annotation"].get("enabled", STORE_ANNOTATION_ENABLED)
        settings_applied["store_annotation"] = True

    # 3.26.4 — restore the active shipment ID on boot. config_routes.py writes
    # service_config["current_shipment"] every time the operator changes it; here
    # we prime the watcher AND Redis cache so the operator never "loses" the
    # active shipment after `docker compose down` / restart. Only restore real
    # shipments — skip the sentinel "no_shipment" to avoid clobbering a fresh
    # default.
    # 4.0.17 — always emit a diagnostic line so we can tell from the boot log
    # whether the restore ran, what value it saw, and why it was skipped if so.
    # Without this, "no_shipment after restart" investigations have nothing to
    # grep for in the logs.
    cur_ship = str(config.get("current_shipment") or "").strip()
    # 4.0.191 — fall back to the length-state sidecar when the DB singleton
    # has no `current_shipment` OR has the sentinel "no_shipment". The
    # watcher writes `.env.length_state.json` every 5 s AND on every
    # shipment change (persist_length_state), so it's a much fresher record
    # of "what shipment was running when we stopped" than the DB config
    # row (which only updates when the operator explicitly changes the
    # shipment id). Symptom before this fix: `docker restart` on a running
    # line came back with shipment=no_shipment even though length_state.json
    # on disk still held the real id — operator had to POST it back through
    # /api/config manually.
    if boot and (not cur_ship or cur_ship == "no_shipment"):
        try:
            _ls_path = "/code/.env.length_state.json"
            if os.path.exists(_ls_path):
                with open(_ls_path) as _lf:
                    _ls = json.load(_lf)
                _fallback_ship = str(_ls.get("shipment", "") or "").strip()
                _fallback_sse  = _ls.get("shipment_start_encoder")
                if _fallback_ship and _fallback_ship != "no_shipment":
                    logger.info(
                        f"[SHIPMENT-RESTORE] DB current_shipment='{cur_ship}' — "
                        f"falling back to length_state.json: shipment={_fallback_ship}, "
                        f"shipment_start_encoder={_fallback_sse}"
                    )
                    cur_ship = _fallback_ship
                    # Only seed shipment_start_encoder from the sidecar when
                    # the DB config didn't already carry one. Preserves the
                    # existing behaviour when both sources agree.
                    if "shipment_start_encoder" not in config and _fallback_sse is not None:
                        config["shipment_start_encoder"] = int(_fallback_sse)
        except Exception as _lse:
            logger.warning(f"[SHIPMENT-RESTORE] length_state fallback read failed: {_lse}")
    if not boot:
        # 4.0.439 — only at BOOT. This also ran on POST /api/cameras/config/upload (and
        # /load): restoring a days-old backup switched the LIVE line to the backup's
        # shipment and reset its start encoder — live frames went into a stale shipment.
        logger.info("[SHIPMENT-RESTORE] not at boot (config upload/load) — the live shipment is kept")
    elif not cur_ship:
        logger.info("[SHIPMENT-RESTORE] no current_shipment in saved config AND length_state fallback empty — staying at default 'no_shipment'")
    elif cur_ship == "no_shipment":
        logger.info("[SHIPMENT-RESTORE] saved config explicitly says 'no_shipment' — not restoring")
    elif watcher_inst is None:
        logger.warning(f"[SHIPMENT-RESTORE] cannot restore '{cur_ship}' — watcher_instance is None at apply-config time")
    else:
        try:
            watcher_inst.shipment = cur_ship
            from redis import Redis as _R
            # 4.0.460 — its own try: Redis still loading on a cold reboot raised here and skipped
            # the start encoder / start time / length-state restore below (Length = the lifetime
            # encoder count, so a length cutoff could close the shipment at boot)
            try:
                _R("redis", 6379, db=REDIS_DB, socket_timeout=5, socket_connect_timeout=5).set("shipment", cur_ship)
            except Exception as _re:
                logger.warning(f"[SHIPMENT-RESTORE] Redis 'shipment' not set at boot ({_re}); the in-memory value is used")
            # Make sure the directory exists so the very first capture after boot
            # doesn't fail on missing parent path.
            import os as _os
            _os.makedirs(f"raw_images/{cur_ship}", exist_ok=True)
            settings_applied["current_shipment"] = cur_ship
            # 4.0.54 — also restore the Length tile's baseline. Without this,
            # the first render post-boot would show Length = encoder_value
            # (since shipment_start_encoder defaults to 0), which reads as
            # "the belt has moved by the entire lifetime encoder count for
            # this shipment" — meaningless. If the config has no baseline
            # (e.g. shipment predates 4.0.54), snapshot the current encoder
            # value now so Length starts at 0 and counts forward. Persist
            # that seed so we don't re-seed on every restart.
            try:
                if "shipment_start_encoder" in config:
                    sse = int(config.get("shipment_start_encoder") or 0)
                    watcher_inst.shipment_start_encoder = sse
                    logger.info(f"[SHIPMENT-RESTORE] restored shipment_start_encoder: {sse}")
                else:
                    sse = int(getattr(watcher_inst, "encoder_value", 0) or 0)
                    watcher_inst.shipment_start_encoder = sse
                    try:
                        from config import load_service_config, save_service_config
                        _svc = load_service_config() or {}
                        _svc["shipment_start_encoder"] = sse
                        save_service_config(_svc)
                    except Exception as _pe:
                        logger.warning(f"[SHIPMENT-RESTORE] failed to persist seed shipment_start_encoder: {_pe}")
                    logger.info(f"[SHIPMENT-RESTORE] seeded shipment_start_encoder={sse} (no prior value in config)")
            except (TypeError, ValueError) as _e:
                logger.warning(f"[SHIPMENT-RESTORE] shipment_start_encoder in config not an int: {_e}")
            # 4.0.450 — and the start time (time_sec cutoff / shipment_time_* rules counted
            # from the boot); only a sane past value
            try:
                _sts = float(config.get("shipment_start_ts") or 0)
                if 0 < _sts <= time.time():
                    watcher_inst.shipment_start_ts = _sts
                    logger.info(f"[SHIPMENT-RESTORE] restored shipment_start_ts: {_sts:.0f}")
            except (TypeError, ValueError):
                pass
            logger.info(f"[SHIPMENT-RESTORE] restored active shipment from service_config: {cur_ship}")
            # 4.0.98 — After shipment + shipment_start_encoder are restored from config,
            # check the length-state sidecar file. If the current encoder is BELOW the
            # persisted shipment_start_encoder (indicates PLC/encoder was reset while
            # shipment stayed active), rebuild shipment_start_encoder from the
            # last-known length. This prevents the negative-length spike operators
            # were seeing after an encoder reset. Safe no-op if the sidecar is missing
            # or points to a different shipment.
            try:
                if hasattr(watcher_inst, "restore_length_state"):
                    watcher_inst.restore_length_state()
            except Exception as _e:
                logger.warning(f"[SHIPMENT-RESTORE] restore_length_state failed: {_e}")
        except Exception as _e:
            logger.warning(f"[SHIPMENT-RESTORE] failed to restore current_shipment on boot: {_e}")

    # Apply timeline configuration (stored at root level, not in service_config)
    if full_data and "timeline_config" in full_data:
        app.state.timeline_config = full_data["timeline_config"]
        app.state.timeline_config_is_default = False   # 4.0.385 — loaded from persistence
        settings_applied["timeline_config"] = True
        logger.info(f"Timeline config loaded: {full_data['timeline_config']}")

        # Migration: convert legacy per-object eject to procedures
        if 'procedures' not in app.state.timeline_config:
            obj_filters = app.state.timeline_config.get('object_filters', {})
            legacy_rules = []
            for obj_name, obj_cfg in obj_filters.items():
                if obj_cfg.get('eject', False):
                    legacy_rules.append({
                        'object': obj_name,
                        'condition': obj_cfg.get('eject_condition', 'present'),
                        'min_confidence': int(obj_cfg.get('min_confidence', 0.01) * 100)
                    })
                obj_cfg.pop('eject', None)
                obj_cfg.pop('eject_condition', None)
            if legacy_rules:
                app.state.timeline_config['procedures'] = [{
                    'id': 'proc_legacy',
                    'name': 'Migrated Eject Rules',
                    'enabled': True,
                    'logic': 'any',
                    'rules': legacy_rules
                }]
                logger.info(f"Migrated {len(legacy_rules)} legacy eject rules to procedure")
            else:
                app.state.timeline_config['procedures'] = []
            full_data['timeline_config'] = app.state.timeline_config
            # 4.0.352 TIMELINE-PERSIST — never persist this migration when we booted
            # on a stale disk fallback (DB down); it would clobber the good DB
            # timeline_config (procedures / camera-order) the moment the DB recovers.
            from config import config_db_was_down_at_load
            if config_db_was_down_at_load():
                logger.warning("[TIMELINE-MIGRATE] DB was down at boot — legacy→procedures migration applied in-memory but persist DEFERRED to avoid clobbering DB config")
            else:
                save_data_file(full_data)
                logger.info("Legacy eject config migrated to procedures format")
    else:
        # Initialize with defaults if not in config
        app.state.timeline_config = {
            'show_bounding_boxes': True,
            'camera_order': 'normal',
            'image_quality': 85,
            'num_rows': 20,
            'buffer_size': 100,
            'object_filters': {},
            'procedures': []
        }
        # 4.0.385 BOOT-RACE — falling back to defaults is how an operator silently
        # loses every ejection rule, the camera order and num_rows after a MACHINE
        # reboot (docker ignores compose `depends_on` when it restarts containers by
        # restart-policy, so MVE races TimescaleDB's WAL replay and can lose). Mark it
        # LOUDLY and flag the process so _timeline_config_selfheal() re-reads once the
        # DB answers, instead of running on defaults until someone notices days later.
        app.state.timeline_config_is_default = True
        if full_data is None:
            logger.warning("[BOOT-RACE] timeline_config: no config data at all — using DEFAULTS "
                           "(ejection rules / camera order / num_rows are NOT loaded)")
        else:
            logger.warning("[BOOT-RACE] timeline_config MISSING from the loaded config — using "
                           "DEFAULTS (ejection rules / camera order / num_rows are NOT loaded). "
                           "Self-heal will retry against the config DB.")

    # Apply/load cameras from unified cameras structure
    cameras_loaded = 0
    if "cameras" in config and watcher_inst is not None:
        for cam_id_str, cam_config in config["cameras"].items():
            if not cam_config.get("enabled", True):
                logger.info(f"  Skipping disabled camera {cam_id_str}")
                continue

            cam_id = int(cam_id_str)
            cam_type = cam_config.get("type", "usb")

            # Check if camera already exists
            cam = watcher_inst.cameras.get(cam_id) if hasattr(watcher_inst, 'cameras') else None

            if cam is not None:
                # 4.0.466 — the saved USB port is the camera's identity: if this config puts
                # the camera on another port (config upload, or the DB copy differs from what
                # boot opened), the running camera follows it NOW. Left on the old port, the
                # next save wrote the old port back, or filed its names/settings under the
                # camera that owns that port.
                _src = str(cam_config.get("source") or "")
                from services.camera import same_usb_port as _same_port
                _moving = (cam_type == "usb" and _src.startswith("/dev/v4l/by-path/") and hasattr(cam, "set_port")
                           and not _same_port(_src, getattr(cam, "_config_bypath", None)))
                # Camera exists - apply config to existing camera. A camera about to move only
                # RECORDS its settings first: its current device may be the other camera's
                # sensor (a swap); the re-open on its new port applies them.
                apply_camera_config_from_saved(cam, cam_config, hardware=not _moving)
                if _moving:
                    cam.set_port(_src)
                # 4.0.50 — refresh camera_metadata so the operator's persisted
                # `name`, `type`, `model`, `serial` beat the boot loop's default
                # ("USB Camera N", type=usb). Without this, a Basler that was
                # auto-detected + type-tagged as "pro" in watcher.py's boot
                # loop stays as "Basler Camera N" instead of the friendlier
                # persisted name like "Basler daA1280-54um (24613703)".
                if not hasattr(watcher_inst, 'camera_metadata'):
                    watcher_inst.camera_metadata = {}
                _cur_meta = dict(watcher_inst.camera_metadata.get(cam_id, {}))
                _cur_meta["name"] = cam_config.get("name") or _cur_meta.get("name")
                _cur_meta["type"] = cam_config.get("type") or _cur_meta.get("type") or "usb"
                if cam_config.get("model"):
                    _cur_meta["model"] = cam_config["model"]
                if cam_config.get("serial"):
                    _cur_meta["serial"] = cam_config["serial"]
                if cam_config.get("source"):
                    _cur_meta["source"] = cam_config["source"]
                watcher_inst.camera_metadata[cam_id] = _cur_meta
                cameras_loaded += 1
                logger.info(f"  Updated existing camera {cam_id}: {cam_config.get('name', f'Camera {cam_id}')}")
            elif cam_type == "ip":
                # IP camera doesn't exist - create it
                cam_url = cam_config.get("source") or cam_config.get("url")  # Support both "source" and legacy "url"
                cam_name = cam_config.get("name", f"IP Camera {cam_id}")

                if not cam_url:
                    logger.warning(f"  Skipping camera {cam_name}: missing URL")
                    continue

                try:
                    logger.info(f"  Initializing IP camera {cam_id}: {cam_name}")

                    # Create camera buffer for IP camera
                    cam = CameraBuffer(cam_url, exposure=cam_config.get("exposure", 100), gain=cam_config.get("gain", 100))
                    watcher_inst.cameras[cam_id] = cam

                    # Ensure camera_paths list is large enough
                    while len(watcher_inst.camera_paths) < cam_id:
                        watcher_inst.camera_paths.append(None)
                    if cam_id > len(watcher_inst.camera_paths):
                        watcher_inst.camera_paths.append(cam_url)
                    else:
                        watcher_inst.camera_paths[cam_id - 1] = cam_url

                    # Store camera metadata
                    if not hasattr(watcher_inst, 'camera_metadata'):
                        watcher_inst.camera_metadata = {}
                    watcher_inst.camera_metadata[cam_id] = {
                        "name": cam_name,
                        "type": "ip",
                        "ip": cam_config.get("ip"),
                        "path": cam_config.get("path"),
                        "url": cam_url
                    }

                    # Apply camera settings (ROI, etc.)
                    apply_camera_config_from_saved(cam, cam_config)

                    cameras_loaded += 1
                    logger.info(f"  ✓ IP Camera {cam_id} initialized: {cam_name} (success={cam.success})")

                except Exception as e:
                    logger.error(f"  ✗ Failed to initialize camera {cam_id}: {e}")
                    import traceback
                    logger.error(traceback.format_exc())

            elif cam_type == "pro":
                # 4.0.50 — Industrial ("pro") camera boot restore. Basler is the
                # first backend; Allied Vision / IDS / FLIR would slot in the
                # same way. The `basler://<serial>` URI is routed by
                # CameraBuffer.__new__ into BaslerBuffer in services/camera.py.
                cam_url = cam_config.get("source") or cam_config.get("url")
                cam_name = cam_config.get("name", f"Pro Camera {cam_id}")
                if not cam_url:
                    logger.warning(f"  Skipping pro camera {cam_name}: missing source")
                    continue
                # 4.0.62 — record every persisted pro cam we're TRYING to bring
                # up so the periodic reconciler can retry on failure. Anything
                # left in `_expected_pro_cams` after boot but NOT in the running
                # `cameras` set is a candidate for retry + surfaced to /api/status
                # so the operator sees "cam_3 configured but not present" instead
                # of it silently vanishing (which is exactly what happened on
                # vteam12 when the Basler dart's firmware locked and pypylon
                # returned 0 devices — no error, no log, camera just gone).
                if not hasattr(watcher_inst, "_expected_pro_cams"):
                    watcher_inst._expected_pro_cams = {}
                watcher_inst._expected_pro_cams[cam_id] = dict(cam_config)
                try:
                    logger.info(f"  Initializing pro camera {cam_id}: {cam_name} @ {safe_source(cam_url)}")
                    cam = CameraBuffer(
                        cam_url,
                        exposure=cam_config.get("exposure", 5000),
                        gain=cam_config.get("gain", 0),
                        fps=cam_config.get("fps", 30),
                        roi_config=cam_config if cam_config.get("roi_enabled") else None,
                        auto_exposure=cam_config.get("auto_exposure", False),
                    )
                    watcher_inst.cameras[cam_id] = cam
                    while len(watcher_inst.camera_paths) < cam_id:
                        watcher_inst.camera_paths.append(None)
                    if cam_id > len(watcher_inst.camera_paths):
                        watcher_inst.camera_paths.append(cam_url)
                    else:
                        watcher_inst.camera_paths[cam_id - 1] = cam_url
                    if not hasattr(watcher_inst, 'camera_metadata'):
                        watcher_inst.camera_metadata = {}
                    watcher_inst.camera_metadata[cam_id] = {
                        "name":   cam_name,
                        "type":   "pro",
                        "model":  cam_config.get("model"),
                        "serial": cam_config.get("serial"),
                        "source": cam_url,
                    }
                    apply_camera_config_from_saved(cam, cam_config)
                    cameras_loaded += 1
                    logger.info(f"  ✓ Pro camera {cam_id} initialized: {cam_name} (success={cam.success})")
                except Exception as e:
                    # 4.0.62 — LOUD failure. Previously this was a warning
                    # buried in the boot log; now every retry cycle also logs
                    # so an operator following logs can tell the camera is
                    # actively missing (not just "was skipped once at boot").
                    logger.error(
                        f"  ✗ Pro camera {cam_id} ({cam_name}, serial={cam_config.get('serial')}) "
                        f"could NOT be initialized at boot: {e}. It will be surfaced under "
                        f"/api/status.missing_pro_cameras and retried by the reconciler every "
                        f"60s until it appears — check that the physical device is powered "
                        f"and reseat the USB cable if the green LED is blinking without a claim."
                    )
                    import traceback
                    logger.error(traceback.format_exc())

    # IP cameras are now loaded from the unified "cameras" structure above

    # 4.0.466 — at boot the USB cameras were opened from the config read at import time,
    # before the boot DB wait (on a cold start: the disk copy). If the authoritative config
    # applied here differs, a SAVED USB camera it no longer has is stopped and its device
    # freed (it would keep reading a port another camera now owns), and saved cameras not
    # running yet (only in this config) are started on their own ports.
    if boot and watcher_inst is not None and isinstance(config.get("cameras"), dict) and config["cameras"]:
        for _rid, _rc in list(getattr(watcher_inst, "cameras", {}).items()):
            if (getattr(_rc, "_saved_at_boot", False) and str(_rid) not in config["cameras"]
                    and not getattr(_rc, "is_ip_camera", True) and hasattr(_rc, "shutdown")):
                logger.warning(f"[CAM-BOOT] camera {_rid} is not in the saved config - stopped, its USB port freed")
                _rc.shutdown()
                watcher_inst.cameras.pop(_rid, None)
        try:
            from routers.cameras import _open_unblocked_cameras
            _also = _open_unblocked_cameras(watcher_inst, config["cameras"])
            if _also:
                logger.info(f"[CAM-BOOT] started saved camera(s) {_also} on their own USB ports")
        except Exception as _oe:
            logger.warning(f"[CAM-BOOT] starting saved cameras failed: {_oe}")

    # Sync all config changes back to the config module so other modules see them
    for _name in [
        'EJECTOR_ENABLED', 'EJECTOR_OFFSET', 'EJECTOR_DELAY', 'EJECTOR_DURATION', 'EJECTOR_POLL_INTERVAL',
        'CAPTURE_MODE', 'REMOVE_RAW_IMAGE_WHEN_DM_DECODED',
        'PARENT_OBJECT_LIST', 'HISTOGRAM_ENABLED', 'HISTOGRAM_SAVE_IMAGE',
        'CHECK_CLASS_COUNTS_ENABLED', 'CHECK_CLASS_COUNTS_CLASSES', 'CHECK_CLASS_COUNTS_CONFIDENCE',
        'DM_CHARS_SIZES', 'DM_CONFIDENCE_THRESHOLD', 'DM_OVERLAP_THRESHOLD',
        'STORE_ANNOTATION_ENABLED', 'ENFORCE_PARENT_OBJECT',
        'YOLO_INFERENCE_URL', 'GRADIO_MODEL', 'GRADIO_CONFIDENCE_THRESHOLD',
        'capture_mode', 'remove_raw_image_when_dm_decoded', 'parent_object_list',
        'SERIAL_MODE',
    ]:
        setattr(cfg_module, _name, globals()[_name])

    return settings_applied, cameras_loaded

def apply_saved_config_at_startup(watcher_inst):
    """Load and apply saved service configuration at startup."""
    try:
        # Load both service_config and root-level configs (like timeline_config)
        full_data = load_data_file()
        config = full_data.get("service_config", {})

        if not config:
            logger.info("No saved configuration found - using defaults")
            _boot_default_timeline_config()
            return False

        logger.info(f"Loading saved configuration from {DATA_FILE} (saved at: {config.get('saved_at', 'unknown')})")

        # Use the helper function to apply all settings (pass full_data for root-level configs)
        settings_applied, cameras_loaded = apply_config_settings(config, watcher_inst, full_data, boot=True)

        # Log what was applied
        for setting in settings_applied:
            logger.info(f"  {setting}: configured")
        if cameras_loaded > 0:
            logger.info(f"  Cameras: {cameras_loaded} camera(s) configured")

        # States are loaded separately when state_manager is available
        if "states" in config:
            logger.info(f"  States config found: {len(config['states'])} state(s) (will load after state_manager init)")

        logger.info("Saved configuration applied successfully")
        return True

    except Exception as e:
        logger.error(f"Error loading saved config at startup: {e}")
        _boot_default_timeline_config()
        return False


def _boot_default_timeline_config():
    """4.0.439 — when the boot config apply fails (or finds nothing because the DB was
    down and there is no disk copy), make sure there IS a timeline_config and that it is
    flagged as defaults, so _timeline_config_selfheal re-reads the stored one once the DB
    answers. Without this the line could run with no procedures and nothing re-read them."""
    try:
        if getattr(app.state, "timeline_config", None) and not getattr(app.state, "timeline_config_is_default", False):
            return   # a real one was applied before the failure
        if not getattr(app.state, "timeline_config", None):
            app.state.timeline_config = {
                'show_bounding_boxes': True, 'camera_order': 'normal', 'image_quality': 85,
                'num_rows': 20, 'buffer_size': 100, 'object_filters': {}, 'procedures': []}
        app.state.timeline_config_is_default = True
        logger.warning("[BOOT-RACE] boot config apply failed — DEFAULT timeline_config in use; self-heal will re-read it")
    except Exception as _be:
        logger.error(f"default timeline_config fallback failed: {_be}")


def apply_states_from_config(sm):
    """Apply saved states configuration to state manager."""
    global state_manager
    try:
        config = load_service_config()
        if not config or "states" not in config:
            logger.info("No saved states configuration found")
            sm.ensure_ids()
            return False

        states_config = config["states"]
        states_loaded = 0

        for state_name, state_data in states_config.items():
            state = State.from_dict(state_data)
            sm.add_state(state)
            states_loaded += 1

        # 4.0.474 — the 9 built-in states are added ONCE to a site's saved states (a saved
        # state of the same name wins). After that the saved list is the truth: a built-in
        # state the operator deleted stays deleted after a restart.
        sm.ensure_ids()
        from services.state_machine import DEFAULT_STATES_VERSION
        if config.get("default_states_seeded") == DEFAULT_STATES_VERSION:
            for _n in list(sm.states):
                if _n not in states_config:
                    sm.states.pop(_n, None)
            if sm.states and (sm.current_state is None or sm.current_state.name not in sm.states):
                sm.current_state = next(iter(sm.states.values()))
        else:
            try:
                from config import mutate_service_config

                def _seed(c):
                    c["states"] = {n: s.to_dict() for n, s in sm.states.items()}
                    c["default_states_seeded"] = DEFAULT_STATES_VERSION
                mutate_service_config(_seed)
                logger.info(f"Built-in states added: {[n for n in sm.states if n not in states_config]}")
            except Exception as _se:
                logger.warning(f"could not save the built-in states: {_se}")

        # Set current state if specified
        current_state_name = config.get("current_state_name", "default")
        if current_state_name in sm.states:
            sm.set_current_state(current_state_name)

        logger.info(f"Loaded {states_loaded} states from saved config, current: {current_state_name}")
        return True

    except Exception as e:
        logger.error(f"Error applying states from config: {e}")
        return False


def apply_pipeline_config_at_startup(pm):
    """Apply saved pipeline configuration to pipeline manager."""
    global pipeline_manager
    try:
        config = load_service_config()
        if not config or "pipeline_config" not in config:
            logger.info("No saved pipeline configuration found - using defaults")
            return False

        pipeline_config = config["pipeline_config"]
        pm.from_config(pipeline_config)

        logger.info(f"Loaded pipeline config: current pipeline={pm.current_pipeline.name if pm.current_pipeline else 'none'}")
        return True

    except Exception as e:
        logger.error(f"Error applying pipeline config: {e}")
        return False


# =============================================================================
# ROUTERS
# =============================================================================
from routers.health import router as health_router
from routers.cameras import router as cameras_router
from routers.timeline import router as timeline_router
from routers.procedures import router as procedures_router
from routers.inference import router as inference_router
from routers.states import router as states_router
from routers.config_routes import router as config_router
from routers.ai import router as ai_router
from routers.ai_trainer import router as ai_trainer_router
from routers.commands import router as commands_router
from routers.websocket import router as ws_router
from routers.notifications import router as notifications_router  # 3.24.0
from routers.anomaly import router as anomaly_router  # 4.0.50 — anomaly baseline plumbing
from routers.knowledge import router as knowledge_router  # 4.0.224 — knowledge RAG proxy + kb_* helpers
from routers.security import router as security_router  # 4.0.357 — auth + audit + RBAC
from routers.watchers import router as watchers_router  # 4.0.359 — external-machine (Watcher Jet) metrics
from routers.billing import router as billing_router  # 4.0.362 — plans/subscription/payment/API-keys/service
from routers.support import router as support_router  # 4.0.381 — operator support chat over Matrix
from routers.ai_watch import router as ai_watch_router  # 4.0.477 — dashboard AI notifications that learn from 👍/👎


# 4.0.357 — audit every mutating request to a protected path, and (ONLY when an
# admin has enabled RBAC) enforce the minimum role. Fail-OPEN: any error logs and
# lets the request through, so this middleware can never lock the line out.
@app.middleware("http")
async def _audit_rbac_mw(request, call_next):
    from services import security as _sec
    method, path = request.method, request.url.path
    try:
        gated = _sec.is_mutating_protected(method, path)
    except Exception:
        gated = False
    actor, role = None, "viewer"
    # 4.0.425 — resolve() (DB lookup of the token), rbac_enabled() (config read) and
    # audit_record() (INSERT + COMMIT) are blocking; they ran on the event loop for EVERY
    # mutating /api request, each up to the 9 s statement timeout when the DB is slow.
    # Now in a worker thread; the audit row after the response is written in the
    # background so it adds no latency.
    import asyncio as _aio
    if gated:
        try:
            actor, role = await _aio.to_thread(_sec.resolve, _sec.token_from_request(request))
        except Exception:
            pass
        if await _aio.to_thread(_sec.rbac_enabled):
            try:
                need = _sec.required_role_for(method, path)
                if need and _sec.ROLE_RANK.get(role, 0) < _sec.ROLE_RANK.get(need, 0):
                    from fastapi.responses import JSONResponse as _JR
                    await _aio.to_thread(_sec.audit_record, actor, role, method, path, 403, "denied")
                    return _JR({"error": "forbidden", "required_role": need,
                                "detail": "Log in with a sufficient role."}, status_code=403)
            except Exception as _e:
                logger.warning("rbac check failed open: %s", _e)
    response = await call_next(request)
    if gated:
        _aio.get_running_loop().run_in_executor(
            None, _audit_record_quietly, _sec, actor, role, method, path,
            getattr(response, "status_code", None))
    return response


def _audit_record_quietly(_sec, *args):
    try:
        _sec.audit_record(*args)
    except Exception:
        pass

app.include_router(health_router)
app.include_router(cameras_router)
app.include_router(timeline_router)
app.include_router(procedures_router)
app.include_router(inference_router)
app.include_router(states_router)
app.include_router(config_router)
app.include_router(ai_router)
app.include_router(ai_trainer_router)  # 3.21.22 — AI Trainer integration
app.include_router(notifications_router)  # 3.24.0 — Telegram + AI usage
app.include_router(anomaly_router)  # 4.0.50 — /api/anomaly/{build-baseline,baseline}
app.include_router(knowledge_router)  # 4.0.224 — /api/kb/** proxy + /api/knowledge/status (before commands catch-all)
app.include_router(security_router)  # 4.0.357 — /api/auth/** + /api/audit (opt-in RBAC, default OFF)
app.include_router(watchers_router)  # 4.0.359 — /api/factory/update-watcher/ ingest + /api/watchers read
app.include_router(billing_router)  # 4.0.362 — /api/billing/** plans/subscription/payment/keys/service
app.include_router(support_router)  # 4.0.381 — /api/support/** operator support chat (Matrix-backed)
app.include_router(ai_watch_router)  # 4.0.477 — /api/ai_watch/**
app.include_router(ws_router)
app.include_router(commands_router)  # MUST be last (catch-all /{command})


# 3.24.0 — Background scheduler for shift-end notification fires.
@app.on_event("startup")
async def _start_notifications_scheduler():
    try:
        from services.scheduler import start_scheduler
        start_scheduler(app)
    except Exception as _e:
        logger.warning(f"notifications scheduler failed to start: {_e}")


@app.on_event("startup")
async def _start_ai_watch():
    """4.0.477 — AI Watch: periodic line checks + optional AI review → dashboard notifications."""
    try:
        from services.ai_watch import start as _aw_start
        _aw_start(app)
    except Exception as _e:
        logger.warning(f"AI watch failed to start: {_e}")


@app.on_event("startup")
async def _larger_default_executor():
    """4.0.427 — asyncio's default executor (used by every run_in_executor(None, …) and
    asyncio.to_thread) is min(32, CPUs+4) threads — 12 on an 8-core box. The camera
    live-feed WebSockets (cam.read + JPEG encode, 3 fps per camera), each dashboard's
    timeline WebSocket (a blocking Redis wait held back-to-back + composite builds) and
    the support / health offloads all share it; on a 28-camera site it saturated and
    every to_thread caller queued for seconds. 32 threads removes the queueing (they are
    mostly blocked on I/O, not using CPU)."""
    try:
        import asyncio as _aio_x
        import concurrent.futures as _cf
        _aio_x.get_running_loop().set_default_executor(
            _cf.ThreadPoolExecutor(max_workers=32, thread_name_prefix="aio-default"))
        logger.info("default executor: 32 threads")
    except Exception as _e:
        logger.warning(f"could not enlarge the default executor: {_e}")


@app.on_event("startup")
async def _start_camera_station_counter():
    """4.0.419 — camera stations (Hardware tab) report their detection counts each minute."""
    try:
        from services.watcher_metrics import start_camera_counter
        start_camera_counter()
        from services.watcher_metrics import start_oee_history
        start_oee_history(app)       # 4.0.488 — OEE stored through every shift
    except Exception as _e:
        logger.warning(f"camera-station counter failed to start: {_e}")


@app.on_event("startup")
async def _start_timeline_config_selfheal():
    """4.0.385 BOOT-RACE — recover a boot that fell back to default timeline_config.

    No timeout is ever provably long enough, so rather than tuning the race we make
    LOSING it recoverable: if boot ended up on defaults, keep re-reading the config DB
    in the background and apply the persisted timeline_config the moment it answers.

    Stops as soon as it heals, or when the operator changes anything themselves
    (their edit wins — we must never revert a live change).

    4.0.391 — the task ALWAYS starts, even on a clean boot, because it also carries
    the disk->DB reconcile: a config written while the database was unreachable lives
    only on disk, and the next boot prefers the DB, so without a re-push the older
    database copy silently wins. That can happen on a perfectly healthy boot, so it
    must not be gated on the timeline_config repair.
    """

    async def _heal():
        # 4.0.391 — runs for the LIFE OF THE PROCESS. The 4.0.385 version gave up after
        # 30 minutes, which was a guessed bound on something whose whole purpose is that
        # no bound is provable: if the DB was slow to come back, the site then served
        # default config until a human noticed. It now keeps trying, cheaply (one small
        # read per tick), and stops only when it heals or the operator edits the config.
        import asyncio as _a
        tick = 0
        while True:
            tick += 1
            await _a.sleep(10 if tick <= 30 else 60)   # eager for 5 min, then relaxed
            try:
                # opportunistically push a disk-only write back into the DB
                # 4.0.442 — in a worker thread: this is the event loop, and the reconcile
                # takes the config lock and writes the DB (the pool has no connect timeout,
                # so exactly while the DB is down a slow connect froze every request)
                try:
                    from config import reconcile_db_from_disk as _recon
                    await _a.to_thread(_recon)
                except Exception:
                    pass
                if not getattr(app.state, "timeline_config_is_default", False):
                    continue                # config is fine; keep running for reconcile only
                cur = getattr(app.state, "timeline_config", {}) or {}
                # Operator edited it live → their value is authoritative, stop healing.
                if cur.get("procedures") or cur.get("num_rows") not in (20, None):
                    logger.info("[BOOT-RACE] timeline_config changed since boot — self-heal stands down")
                    app.state.timeline_config_is_default = False
                    continue
                from config import invalidate_config_cache as _inv, load_data_file as _load
                _inv()
                data = (await _a.to_thread(_load)) or {}   # 4.0.442 — off the loop
                tc = data.get("timeline_config")
                if isinstance(tc, dict) and tc:
                    app.state.timeline_config = tc
                    app.state.timeline_config_is_default = False
                    logger.warning(
                        "[BOOT-RACE] RECOVERED timeline_config from persistence after a "
                        "degraded boot: %d procedure(s), num_rows=%s, camera_order=%s",
                        len(tc.get("procedures") or []), tc.get("num_rows"), tc.get("camera_order"))
                    continue
                if tick % 30 == 0:
                    logger.warning("[BOOT-RACE] STILL on default timeline_config after %d "
                                   "attempts — ejection rules / camera order are NOT loaded", tick)
            except Exception as _e:
                logger.debug(f"[BOOT-RACE] self-heal retry failed: {_e}")
        logger.error("[BOOT-RACE] self-heal loop exited unexpectedly")

    try:
        import asyncio as _aio
        _aio.create_task(_heal())
        if getattr(app.state, "timeline_config_is_default", False):
            logger.warning("[BOOT-RACE] booted on DEFAULT timeline_config — self-heal task started")
        else:
            logger.info("[ONE-KEY] config reconcile task started (disk->DB re-push watchdog)")
    except Exception as _e:
        logger.warning(f"[BOOT-RACE] could not start self-heal: {_e}")


@app.on_event("startup")
async def _start_support_command_listener():
    # 4.0.384 — support-side !commands. Runs regardless of whether anyone has the
    # Support tab open, so support can pull diagnostics from an unattended site.
    try:
        from routers.support import start_command_listener
        start_command_listener(app)
    except Exception as _e:
        logger.warning(f"support command listener failed to start: {_e}")


@app.on_event("shutdown")
async def _stop_support_command_listener():
    try:
        from routers.support import stop_command_listener
        stop_command_listener()
    except Exception:
        pass


@app.on_event("shutdown")
async def _stop_notifications_scheduler():
    try:
        from services.scheduler import stop_scheduler
        stop_scheduler()
    except Exception:
        pass


_WEB_SERVER = None   # 4.0.460 — so a SIGTERM can stop it (it runs in a thread: no signal handlers)


def start_web_server():
    """Start the FastAPI web server in a separate thread."""
    try:
        logger.info(f"Starting web server on {WEB_SERVER_HOST}:{WEB_SERVER_PORT}")
        import asyncio
        config = uvicorn.Config(
            app,
            host=WEB_SERVER_HOST,
            port=WEB_SERVER_PORT,
            log_level="warning",
            access_log=False,
            loop="asyncio",
            # 4.0.442 — 400 (was 100): uvicorn counts every open WebSocket — the Cameras
            # tab holds one per camera — so three dashboards on a 28-camera site hit the
            # cap and uvicorn answered 503 to EVERYTHING, the container health check
            # included. Env MVE_LIMIT_CONCURRENCY overrides.
            limit_concurrency=int(os.environ.get("MVE_LIMIT_CONCURRENCY", "400") or 400),
            timeout_keep_alive=5
        )
        server = uvicorn.Server(config)
        global _WEB_SERVER
        _WEB_SERVER = server
        asyncio.run(server.serve())
    except Exception as e:
        logger.error(f"Web server error: {e}")

# =============================================================================

# Legacy variable names for backward compatibility
capture_mode = CAPTURE_MODE
remove_raw_image_when_dm_decoded = REMOVE_RAW_IMAGE_WHEN_DM_DECODED
parent_object_list = PARENT_OBJECT_LIST

try:
    os.mkdir("raw_images")
except:
    pass

# prepared data based on: https://docs.google.com/spreadsheets/d/1G1StYfEsSuQq9S6EWPO7WDpGGeqtRcZu6vN2-ixSqV8/edit?gid=1480612965#gid=1480612965&range=46:46
try:
    with open(DATA_FILE, "r") as file:
        data = json.load(file)
        if isinstance(data, list):
            prepared_query_data = data
        elif isinstance(data, dict) and "prepared_query_data" in data:
            prepared_query_data = data["prepared_query_data"]
        else:
            logger.info(f"No prepared_query_data found in {DATA_FILE}, using empty list (detection only mode)")
            prepared_query_data = []
except Exception as e:
    logger.error(f"Error loading data from {DATA_FILE}: {e}")
    prepared_query_data = []

# =============================================================================
# Startup
# =============================================================================

# Load saved camera settings BEFORE creating cameras so they initialize correctly
_startup_cam_configs = {}
try:
    _startup_config = load_service_config()
    if _startup_config and "cameras" in _startup_config:
        _startup_cam_configs = _startup_config["cameras"]
        logger.info(f"Pre-loaded camera configs for {len(_startup_cam_configs)} camera(s)")
except Exception as e:
    logger.warning(f"Could not pre-load camera config: {e}")

# 3.21.22 + 3.22.0 — startup migrations. Idempotent; each migration self-
# detects whether it has already run. Persists changes through both DB +
# file via the standard save_* helpers.
try:
    from services.migrations import (
        migrate_object_filters_into_audio_settings,
        migrate_data_file_into_db,
    )
    _svc = load_service_config() or {}
    _data = load_data_file() or {}
    _changed = migrate_object_filters_into_audio_settings(_svc, _data)
    from config import config_db_was_down_at_load as _db_down_at_load
    if _changed and _db_down_at_load():
        # 4.0.444 — this runs BEFORE the boot DB wait: with the DB not up yet the inputs
        # came from the disk fallback, and persisting them would later be pushed over the
        # (newer) DB copy. Idempotent — it simply runs again at the next boot.
        logger.warning("startup migrations: DB not ready yet — persist deferred to the next boot")
    elif _changed:
        save_service_config(_svc)
        save_data_file(_data)
        logger.info("startup migrations: persisted")

    # 3.22.0 — bootstrap the DB from the file if this is the first boot after
    # upgrade. Safe no-op when DB already has rows or DB is unreachable.
    migrate_data_file_into_db()
except Exception as e:
    logger.warning(f"startup migrations failed: {e}")

watcher = ArduinoSocket(
    camera_paths=DETECTED_CAMERAS if DETECTED_CAMERAS else None,
    camera_configs=_startup_cam_configs,
    serial_port=WATCHER_USB,
    serial_baudrate=SERIAL_BAUDRATE
)
# Set global reference for FastAPI endpoints
watcher_instance = watcher

# Initialize state manager with watcher
state_manager = StateManager(watcher)
set_state_manager(state_manager)

# Initialize pipeline manager for inference
pipeline_manager = PipelineManager()
logger.info(f"Pipeline manager initialized: current pipeline={pipeline_manager.current_pipeline.name if pipeline_manager.current_pipeline else 'none'}")

# Store in app.state for FastAPI endpoint access
app.state.watcher = watcher
app.state.watcher_instance = watcher  # Alias used by routers
app.state.cameras = watcher.cameras


def _usb_hotplug_loop():
    """4.0.473 — USB hot-plug. Every 3 s: a camera on a USB port no saved camera owns is
    added (next number, default settings), opened and joins the active state — no restart,
    no UI needed, no prompt. Waits 45 s first so boot opens the saved cameras."""
    import time as _t
    import glob as _glob
    _t.sleep(45)
    from routers.cameras import _auto_add_detected_usb
    last, last_t = None, 0.0
    while True:
        try:
            links = tuple(sorted(_glob.glob('/dev/v4l/by-path/*-video-index0')))
            # work when the set of plugged-in ports changed (and once a minute regardless)
            if links != last or _t.monotonic() - last_t > 60:
                added = _auto_add_detected_usb(watcher, force=True, state_manager=state_manager)
                if added:
                    logger.info(f"[CAM-ADD] hot-plug: added camera(s) {added}")
                # a saved camera that is not running (never opened) opens on its own port now
                from routers.cameras import _open_unblocked_cameras, _AUTO_ADD_LOCK
                with _AUTO_ADD_LOCK:
                    opened = _open_unblocked_cameras(
                        watcher, (load_service_config() or {}).get("cameras") or {})
                if opened:
                    logger.info(f"[CAM-ADD] hot-plug: opened saved camera(s) {opened}")
                last, last_t = links, _t.monotonic()
        except Exception as e:
            logger.warning(f"[CAM-ADD] hot-plug check failed: {e}")
            last = None
        _t.sleep(3)


threading.Thread(target=_usb_hotplug_loop, daemon=True, name="usb-hotplug").start()
app.state.redis_conn = watcher.redis_connection
app.state.state_manager = state_manager
app.state.pipeline_manager = pipeline_manager
app.state.apply_config_settings = apply_config_settings
# 4.0.456 — a config backup upload loads its states + pipelines too (see routers/cameras.py)
app.state.apply_states_from_config = apply_states_from_config
app.state.apply_pipeline_config = apply_pipeline_config_at_startup
app.state.apply_saved_config_at_startup = apply_saved_config_at_startup
# System capacity — detected once at startup
_cpu_logical = psutil.cpu_count(logical=True) or 1
_cpu_physical = psutil.cpu_count(logical=False) or 1
_mem = psutil.virtual_memory()
_mem_total_gb = round(_mem.total / (1024**3), 1)
# v4.0.269 — disk writers are CPU-BOUND (each runs cv2.imencode BEFORE the
# write), NOT I/O-bound as v4.0.123 assumed. That assumption was disproven on
# khoy 2026-08-01: the max(16, cpu*2)=16 ceiling let the autoscaler pile 16
# encode-threads onto an 8-core box → thrash — write-await 196 ms, ~2 MB/s,
# 296 dropped-image-writes / 30 s. Capping the ramp (~6 effective writers) →
# 6 ms await, ~30 MB/s, ZERO drops. The v4.0.123 "cap-8 refused to scale"
# symptom was NOT too-few threads — it was the disk/CPU unable to keep up, and
# adding more encode-threads made it strictly worse. So scale CONSERVATIVELY
# with cores (half the logical cores, floor 4). If the queue still saturates,
# dropping image writes is the intended graceful degradation (the ejector is
# never starved) — far better than thrashing the whole box. Operators can
# still override per site via MAX_DISK_WRITERS.
_max_disk_writers = int(os.environ.get("MAX_DISK_WRITERS", str(max(4, _cpu_logical // 2))))
_max_inference_workers = max(8, min(_cpu_logical * 2, 32))
app.state.system_capacity = {
    "cpu_logical": _cpu_logical,
    "cpu_physical": _cpu_physical,
    "ram_total_gb": _mem_total_gb,
    "max_disk_writers": _max_disk_writers,
    "max_inference_workers": _max_inference_workers,
}
logger.info(
    f"System capacity: {_cpu_physical} physical cores ({_cpu_logical} logical), "
    f"{_mem_total_gb}GB RAM | Max workers: {_max_disk_writers} disk, {_max_inference_workers} inference"
)

# Autoscaler status — published here, read by /api/inference/stats
app.state.autoscaler = {
    "disk_level": "OK",
    "inf_level": "OK",
    "disk_writers": 0,
    "inference_workers": 0,
    "disk_queue_pct": 0,
    "inf_queue_len": 0,
}
set_app(app)

# Initialize detection module with runtime references
detection.init(watcher, pipeline_manager, app, prepared_query_data)

# 4.0.352 TIMELINE-PERSIST — wait for the config DB before the boot config read so we
# load the authoritative DB config, not a stale disk fallback that a boot-save would
# then clobber the good DB row with. Returns the instant the DB responds; only a
# genuinely-down DB waits out the timeout (then boot proceeds on disk, writes deferred).
# 4.0.385 BOOT-RACE — 30s was not enough on a COLD MACHINE REBOOT. Docker honours
# compose `depends_on: service_healthy` only for `docker compose up`; when the daemon
# restarts containers from their restart policy after a reboot it starts them all at
# once, so MVE races TimescaleDB's WAL replay on a cold box. Losing that race meant
# booting on default timeline_config — no ejection rules, no camera order — and never
# re-reading. MVE is useless without its config, so waiting minutes beats running wrong.
try:
    _cfg_wait = float(os.environ.get("MVE_CONFIG_DB_WAIT_SEC", "180") or 180)
except Exception:
    _cfg_wait = 180.0
try:
    from config import wait_for_config_db, invalidate_config_cache
    if wait_for_config_db(timeout=_cfg_wait):
        invalidate_config_cache()   # force the boot read below to hit the now-ready DB, not a cached disk load
        # 4.0.448 — the first-run bootstrap (disk → empty DB) also ran at import time, BEFORE
        # this wait: on a cold boot the DB was still starting, it was skipped and never retried
        try:
            from services.migrations import migrate_data_file_into_db as _boot_migrate
            if _boot_migrate():
                invalidate_config_cache()
        except Exception as _bm:
            logger.warning(f"[BOOT-DB] config bootstrap after the DB wait failed: {_bm}")
    else:
        logger.error(f"[BOOT-RACE] config DB did not answer within {_cfg_wait:.0f}s — "
                     f"booting on the disk fallback; self-heal will keep retrying")
except Exception as _dbw:
    logger.warning(f"[BOOT-DB] wait_for_config_db failed: {_dbw}")

# Load and apply saved configuration at startup
apply_saved_config_at_startup(watcher)

# Load saved states configuration
apply_states_from_config(state_manager)

# Load saved pipeline configuration
apply_pipeline_config_at_startup(pipeline_manager)

# 4.0.456 — only now (saved state + pipeline in place) may the line be captured
try:
    watcher.arm_capture("saved state and pipeline applied")
except Exception as _ae:
    logger.warning(f"arm_capture failed: {_ae}")

# Concurrent inference threads — each thread independently pops a frame from
# the hot queue (RAM) or cold queue (disk), calls YOLO, and handles results.
# Docker DNS round-robin distributes requests across YOLO replicas.
_num_cameras = len(watcher.cameras) if watcher.cameras else 1
# 4.0.442 — clamped to the worker cap: cams × 4 gave 112–124 threads on the 28–31-camera
# sites, ABOVE the cap (≤32) — so the autoscaler's min > max and it could never scale
# either way, and every idle worker polled the queues (thundering herd on each put).
INFERENCE_WORKERS = min(max(4, _num_cameras * 4), _max_inference_workers)
# No semaphore — worker count IS the concurrency limit.
# Autoscaler adds workers when queue backs up, which naturally increases
# concurrency to match the API's capacity (local or remote).

# Initialize hot (RAM) + cold (disk) inference queues
from services.watcher import init_queues
init_queues(_num_cameras, cfg_module.EJECTOR_OFFSET, cfg_module.EJECTOR_ENABLED)

# Flush stale cold queue frames from previous run (no point processing old frames)
# 4.0.64 — also start the periodic janitor so stale frames don't accumulate
# between reboots. Interval and stale-age come from env vars via the queue itself.
# 4.0.82 — hasattr guards so an older watcher.py (deployed on canary sites that lag
# the repo, e.g. vteam12 which still runs a pre-4.0.64 ColdDiskQueue) doesn't crash
# MVE startup. If the method is absent → the periodic janitor just doesn't run;
# flush_stale() is old enough that both accept an empty call.
from services.watcher import _cold_queue_disk
if hasattr(_cold_queue_disk, 'flush_stale'):
    try:
        _cold_queue_disk.flush_stale()
    except TypeError:
        # Very old signature required kwargs — accept and skip.
        pass
if hasattr(_cold_queue_disk, 'start_janitor'):
    _cold_queue_disk.start_janitor()

# v4.0.121 — start the disk-pressure janitor thread so `_ensure_disk_space`
# no longer needs to fire from the disk-writer hot path. Runs continuously,
# evicts oldest hourly chunks in the background when disk crosses
# `_DISK_MAX_PCT - _DISK_EVICT_MARGIN_PCT` (default 70 %).
try:
    from services.watcher import start_disk_pressure_janitor
    start_disk_pressure_janitor()
except Exception as _e:
    logger.warning(f"failed to start disk-pressure janitor: {_e}")

# v4.0.105 — start the DB disk-pressure janitor. Mirrors raw_images
# retention shape: reactive on host disk usage crossing DB_MAX_DISK_PCT
# (default 75). Drops oldest hypertable chunks one at a time until back
# under the threshold. No time-based cutoff, per operator design decision.
try:
    from services.db import start_db_disk_pressure_janitor
    start_db_disk_pressure_janitor()
except Exception as _dbj_e:
    logger.warning(f"DB disk-pressure janitor could not start: {_dbj_e}")

logger.info(f"Inference workers: {INFERENCE_WORKERS} threads for {_num_cameras} camera(s)")

# Update autoscaler initial state with actual values
from services.watcher import _disk_writers_count as _initial_disk
app.state.autoscaler["disk_writers"] = _initial_disk
app.state.autoscaler["inference_workers"] = INFERENCE_WORKERS

# Start web server in a separate thread
web_server_thread = threading.Thread(target=start_web_server, daemon=True)
web_server_thread.start()
logger.info(f"Web server started on http://{WEB_SERVER_HOST}:{WEB_SERVER_PORT}")


# ── Shared frame processing logic ──
# 4.0.442 — counters shared by the inference worker threads
_COUNTER_LOCK = threading.Lock()
# 4.0.444 — see the fail-safe branch in inference_worker_thread
_FAILSAFE_EJECT = os.environ.get("MVE_FAILSAFE_EJECT", "0").strip().lower() in ("1", "true", "yes")


def _process_frame_batch(frames_data, allow_eject=True, precomputed_yolo_per_frame=None):
    """Process a frame batch through YOLO and handle results.

    Args:
        frames_data: dict with 'frames', 'encoder', 'shipment', 'capture_t'
        allow_eject: if True, evaluate ejector rules (hot path). If False, skip (cold path).
        precomputed_yolo_per_frame: v4.0.82 — optional list of (detections, model_name) tuples,
            one per valid frame in the SAME order as frames_data['frames']. When present, the
            per-frame YOLO call is skipped and these results are threaded straight into
            process_frame_helper (which then does color extraction, area, audio, DB — all the
            per-frame work that isn't the yolo POST). When None, behavior matches pre-v4.0.82.

    Returns:
        True if YOLO produced results, False if inference failed.
    """
    st_ts = time.time()
    frames = frames_data.get("frames", [])
    capture_encoder = frames_data.get("encoder", 0)
    capture_shipment = frames_data.get("shipment", "no_shipment")
    capture_t = frames_data.get("capture_t", None)

    # Validate frame structure before processing
    valid_frames = []
    for frame in frames:
        if isinstance(frame, (list, tuple)) and len(frame) > 0:
            valid_frames.append(frame)

    if not valid_frames:
        return True  # Nothing to process, not a failure

    # v4.0.82 — batched dispatch path: use precomputed yolo results if the caller supplied a
    # correctly-sized list. Any size mismatch → discard the precomputed list and fall through to
    # the current per-frame path (safety net: never lose a frame).
    use_precomputed = (
        precomputed_yolo_per_frame is not None
        and len(precomputed_yolo_per_frame) == len(valid_frames)
    )
    if use_precomputed:
        results = [
            process_frame_helper(f, capture_t=capture_t, encoder=capture_encoder, precomputed_yolo=py,
                                 shipment=capture_shipment)
            for f, py in zip(valid_frames, precomputed_yolo_per_frame)
        ]
    else:
        results = [process_frame_helper(f, capture_t=capture_t, encoder=capture_encoder, shipment=capture_shipment)
                   for f in valid_frames]

    # 4.0.449 — retry EACH failed frame once (the non-batched single-frame path). Only an
    # all-failed group was retried / replayed: with one camera's inference down, its frame
    # was dropped for good and the product judged on the other cameras alone.
    for _i, _r in enumerate(results):
        if _r is None:
            results[_i] = process_frame_helper(valid_frames[_i], capture_t=capture_t, encoder=capture_encoder,
                                               shipment=capture_shipment)
    valid_results = [r for r in results if r is not None]
    if not valid_results:
        return False  # Inference failed
    _failed_frames = [f for f, r in zip(valid_frames, results) if r is None]
    if _failed_frames:
        # replay just those frames (stored + evaluated later; never a physical eject)
        _n = int(frames_data.get('_cold_attempts', 0) or 0) + (0 if allow_eject else 1)
        if _n < 5:
            try:
                import services.watcher as _wm
                _sub = {k: v for k, v in frames_data.items() if k != "frames"}   # keeps _enqueue_t (10-min limit)
                _sub["frames"] = _failed_frames
                _sub["_cold_attempts"] = _n
                _wm._cold_queue_disk.put(_sub)
            except Exception as _pe:
                logger.warning(f"partial-failure replay not queued: {_pe}")
        logger.warning(f"Inference failed for {len(_failed_frames)} of {len(valid_frames)} frame(s) of this product "
                       f"(encoder={capture_encoder}) — judged on the rest, failed frames replayed")

    queue_messages, processed_frames = zip(*valid_results)

    # Filter and collect all valid messages in one go
    valid_queue_messages = [
        msg for msg in queue_messages
        if isinstance(msg.get('dms'), list) and len(msg['dms']) > 0 and msg['dms'][0] not in [None, '']
    ]

    if valid_queue_messages:
        all_dms = [msg['dms'][0] for msg in valid_queue_messages]
        most_frequent = most_frequent_string(all_dms)

        # Sort queue messages with safe handling of None values
        queue_messages = sorted(
            queue_messages,
            key=lambda x: (
                x.get('priority', 0),
                not isinstance(x.get('dms'), list) or len(x.get('dms', [])) == 0 or x['dms'][0] is None,
                -len(x['dms'][0]) if isinstance(x.get('dms'), list) and len(x.get('dms', [])) > 0 and x['dms'][0] is not None else float('-inf'),
                x['dms'][0] != most_frequent if isinstance(x.get('dms'), list) and len(x.get('dms', [])) > 0 and x['dms'][0] is not None else True
            )
        )

    # Add histogram data to the first queue message if available
    if hasattr(watcher, 'stream_histogram_data') and watcher.stream_histogram_data:
        if len(queue_messages) > 0:
            queue_messages[0]["extra_info"] = {"data": watcher.stream_histogram_data}
            watcher.stream_histogram_data = []

    # 4.0.460 — these two pushes are optional (external dms consumers, histogram stream) and ran
    # OUTSIDE any try: a Redis timeout here skipped the eject evaluation below (no physical
    # eject) and the hot handler then replayed the group (duplicate result rows).
    try:
        if queue_messages:
            # Add encoder value to each queue message for ejector tracking
            for msg in queue_messages:
                msg['encoder'] = capture_encoder
            watcher.send_queue_messages(json.dumps(queue_messages))
        if processed_frames:
            watcher.redis_connection.update_queue_messages_redis(
                json.dumps(processed_frames),
                stream_name="stream_queue"
            )
    except Exception as _pe:
        logger.warning(f"result push to Redis failed (eject evaluation continues): {_pe}")

    # Log results
    first_dms = None
    for msg in queue_messages:
        ts = msg.get('ts', 'N/A')
        dms_list = msg.get('dms', [])
        first_dms = dms_list[0] if isinstance(dms_list, list) and len(dms_list) > 0 else None
        timestamp = time.time() - st_ts
        detection_info = msg.get('detection', [])
        if not isinstance(detection_info, list):
            detection_info = []
        classes = [d.get('name', '?') for d in detection_info if isinstance(d, dict)]
        logger.info(f"TS:{ts} | DM:{first_dms} | {','.join(classes)} | {timestamp:.2f}s")

    # 3.21.10: Evaluate procedure-based eject rules on EVERY path (hot + cold).
    # Storing eject decisions to the DB shouldn't depend on whether the frame
    # arrived in real-time. Only the PHYSICAL eject signal (pushing to the
    # ejector_queue) is gated by `allow_eject` — that part must stay hot-only,
    # because cold frames are already past the ejector and can't be physically
    # rejected. DB writes (ejection_events) happen on both paths.
    try:
        _tl_cfg = getattr(app.state, 'timeline_config', {})
        _procedures = _tl_cfg.get('procedures', [])
        _enabled_procs = [p for p in _procedures if p.get('enabled', True)]
        # 4.0.449 — evaluated with the ejector OFF too (event rows / shipment_close rules are
        # analytics + shipment logic; that used to come from a per-frame duplicate). Only the
        # physical push + the OK/NG counters below need the ejector.
        if _enabled_procs:
            # Collect all detections across all messages
            all_detections = []
            for msg in queue_messages:
                det_list = msg.get('detection', [])
                if isinstance(det_list, list):
                    all_detections.extend(d for d in det_list if isinstance(d, dict))

            should_eject, eject_reasons = evaluate_eject_from_detections(all_detections, _enabled_procs,
                                                                         side_effects=True,
                                                                         shipment=capture_shipment)
            if (not should_eject and _failed_frames and allow_eject and cfg_module.EJECTOR_ENABLED
                    and _FAILSAFE_EJECT):
                should_eject = True     # opt-in fail-safe: the product was not fully inspected
                eject_reasons = [f"fail-safe: inference failed on {len(_failed_frames)} of {len(valid_frames)} frames"]
            det_names = [d.get('name', '?') for d in all_detections]
            logger.info(f"[EJECT_EVAL] {len(_enabled_procs)} procs, {len(all_detections)} dets ({','.join(det_names)}), result={'EJECT' if should_eject else 'OK'} path={'hot' if allow_eject else 'cold'}")

            if should_eject:
                if allow_eject and cfg_module.EJECTOR_ENABLED:
                    eject_data = json.dumps({"encoder": capture_encoder, "dm": first_dms})
                    watcher.redis_connection.update_queue_messages_redis(eject_data, stream_name="ejector_queue")
                    with _COUNTER_LOCK:   # 4.0.442 — N worker threads: unlocked += lost increments
                        watcher.eject_ng_counter += 1
                    logger.info(f"EJECT triggered: {' '.join(eject_reasons)} | encoder={capture_encoder}")
                else:
                    logger.info(f"EJECT condition met ({'ejector off' if allow_eject else 'cold path'}, no physical eject) "
                                f"| reasons={' '.join(eject_reasons)} | encoder={capture_encoder}")

                # 4.0.439 — the ejection_events row is written by evaluate_eject_from_detections
                # itself (side_effects=True above; deduped per shipment/procedure/encoder). This
                # block wrote a SECOND row for every Store=ON eject, with no dedupe — doubling the
                # per-procedure eject analytics.
            elif allow_eject and cfg_module.EJECTOR_ENABLED:
                with _COUNTER_LOCK:
                    watcher.eject_ok_counter += 1
    except Exception as e:
        logger.warning(f"Procedure eject evaluation error: {e}")

    return True


# ── v4.0.82 — Adaptive queue-depth batch mode ──────────────────────────────
# Batching activates automatically when the hot queue is stacking up (system falling behind)
# and deactivates when it drains (single-frame path is cheaper for the ejector). Hysteresis
# on HIGH/LOW thresholds prevents flapping. Independent of ejector state — safe by design
# because under queue pressure, batching *reduces* worst-case eject latency (a batched 8-image
# yolo call at ~40 ms drains the queue much faster than 8 sequential 12 ms calls).
#
# Env-tunable per-site. Set MVE_BATCH_QUEUE_HIGH=0 to hard-disable batching (falls back to
# pure single-frame behavior).
MVE_BATCH_QUEUE_HIGH = int(os.environ.get("MVE_BATCH_QUEUE_HIGH", "8"))   # enter batch mode at qsize >=
MVE_BATCH_QUEUE_LOW  = int(os.environ.get("MVE_BATCH_QUEUE_LOW",  "2"))   # exit batch mode at qsize <=
MVE_BATCH_GATHER_MS  = int(os.environ.get("MVE_BATCH_GATHER_MS",  "20"))  # max wait (ms) to fill a batch
MVE_BATCH_MAX        = int(os.environ.get("MVE_BATCH_MAX",        "16"))  # hard cap on batched frames
_batch_mode_lock = threading.Lock()
app.state.batch_mode = False
app.state.batch_stats = {"enters": 0, "exits": 0, "batches": 0, "batched_frames": 0}

def _update_batch_mode(hot_q):
    """Flip app.state.batch_mode based on hot queue depth (with hysteresis)."""
    if MVE_BATCH_QUEUE_HIGH <= 0:
        return  # batching disabled at boot
    try:
        qsize = hot_q.qsize()
    except Exception:
        return
    with _batch_mode_lock:
        if app.state.batch_mode:
            if qsize <= MVE_BATCH_QUEUE_LOW:
                app.state.batch_mode = False
                app.state.batch_stats["exits"] += 1
                logger.info(f"batch mode OFF (qsize={qsize} <= {MVE_BATCH_QUEUE_LOW})")
        else:
            if qsize >= MVE_BATCH_QUEUE_HIGH:
                app.state.batch_mode = True
                app.state.batch_stats["enters"] += 1
                logger.info(f"batch mode ON (qsize={qsize} >= {MVE_BATCH_QUEUE_HIGH})")

def _gather_more_groups(hot_q, gathered):
    """Drain the hot queue into `gathered` up to MVE_BATCH_MAX total frames within the
    MVE_BATCH_GATHER_MS latency budget. Mutates `gathered` in-place. No-op if the yolo model
    doesn't advertise batching or the pipeline already has the cap."""
    if not pipeline_manager or not hasattr(pipeline_manager, "effective_max_batch"):
        return
    max_batch = pipeline_manager.effective_max_batch()
    if max_batch < 2:
        return
    max_batch = min(max_batch, MVE_BATCH_MAX)
    total = sum(len(g.get("frames", [])) for g in gathered)
    if total >= max_batch:
        return
    deadline = time.monotonic() + (MVE_BATCH_GATHER_MS / 1000.0)
    while total < max_batch:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            fd2 = hot_q.get(timeout=remaining)
        except queue.Empty:
            break
        gathered.append(fd2)
        total += len(fd2.get("frames", []))

def _process_gathered_groups_batched(gathered, allow_eject=True, failed_out=None):
    """Flatten frames across the gathered groups, call pipeline.run_inference_multi ONCE,
    then dispatch per-group post-processing with the precomputed yolo results threaded through.

    Falls back cleanly:
      - run_inference_multi raises → per-group _process_frame_batch call with no precomputed
      - individual chunk fails inside run_inference_multi → that chunk's images silently
        fall back per-image (handled inside pipeline.run_inference_multi itself)

    Returns True if all groups' post-processing succeeded (or had nothing to do); False if any
    group's yolo failed after retry. 4.0.439 — the groups that failed are appended to
    `failed_out`: the caller fail-safe-ejected and replayed ALL gathered groups (up to 16)
    when one failed — a physical eject of good product plus duplicate result rows for the
    groups that had already succeeded.
    """
    # Slice each group's valid frames + their raw bytes, and build one flat byte list.
    per_group_valid_frames = []
    all_img_bytes = []
    all_stream_keys = []
    for fd in gathered:
        frames = fd.get("frames", [])
        vfs = []
        for f in frames:
            if isinstance(f, (list, tuple)) and len(f) >= 2 and f[1]:
                vfs.append(f)
                all_img_bytes.append(f[1])  # jpeg_bytes
                all_stream_keys.append(pipeline_manager.stream_key(f[0]))   # 4.0.445 — per-camera stride
        per_group_valid_frames.append(vfs)

    if not all_img_bytes:
        return True

    try:
        multi_results = pipeline_manager.run_inference_multi(all_img_bytes, all_stream_keys)
    except Exception as e:
        logger.error(f"run_inference_multi failed: {e} — reverting gathered groups to non-batched path")
        ok = True
        for fd in gathered:
            _r = _process_frame_batch(fd, allow_eject=allow_eject)
            if not _r and failed_out is not None:
                failed_out.append(fd)
            ok = _r and ok
        return ok

    # Distribute per-image results back to each group.
    with _COUNTER_LOCK:   # 4.0.442
        app.state.batch_stats["batches"] += 1
        app.state.batch_stats["batched_frames"] += len(all_img_bytes)
    ok = True
    cursor = 0
    for fd, vfs in zip(gathered, per_group_valid_frames):
        n = len(vfs)
        precomputed = multi_results[cursor:cursor + n] if n else []
        cursor += n
        _r = _process_frame_batch(fd, allow_eject=allow_eject, precomputed_yolo_per_frame=precomputed)
        if not _r and failed_out is not None:
            failed_out.append(fd)
        ok = _r and ok
    return ok


# ── Inference worker thread: hot (RAM, LIFO) first, then cold (disk, FIFO) ──
# Stop events for scale-down: autoscaler appends events here, workers check & exit
_worker_stop_events = []
_worker_stop_lock = threading.Lock()

def inference_worker_thread():
    """
    Two-phase inference worker:
    1. Try hot queue (RAM, LIFO) — for ejector decisions. On YOLO failure → fail-safe eject + spill to cold.
    2. If hot empty → try cold queue (disk, FIFO) — for historical processing, no ejector.
    No frame is ever dropped.
    """
    # Re-read module globals (set by init_queues before threads start)
    import services.watcher as _watcher_mod
    hot_q = _watcher_mod._hot_queue
    cold_q = _watcher_mod._cold_queue_disk

    # Register stop event for this worker (autoscaler can signal it to exit)
    stop_event = threading.Event()
    with _worker_stop_lock:
        _worker_stop_events.append(stop_event)

    # v4.0.101 — cache the `hasattr(pipeline_manager, "batch_available")` probe
    # once per worker instead of paying the __dict__/__getattr__ walk on every
    # frame at 60+ fps. pipeline_manager identity doesn't change during a
    # worker's lifetime (autoscaler restarts workers on pipeline swap).
    _pipeline_has_batch = pipeline_manager is not None and hasattr(pipeline_manager, "batch_available")

    logger.info("Inference worker thread started")

    while not stop_event.is_set():
        try:
            # Phase 1: Try hot queue (LIFO — newest first for ejector)
            try:
                frames_data = hot_q.get(timeout=0.05)
            except queue.Empty:
                frames_data = None

            if frames_data:
                # v4.0.82 — adaptive mode: check queue depth, flip mode if hysteresis threshold
                # crossed, and gather more groups (up to MVE_BATCH_MAX frames / MVE_BATCH_GATHER_MS
                # budget) when in batch mode + yolo advertises batching.
                _update_batch_mode(hot_q)
                try:
                    gathered = [frames_data]
                    total_frames = len(frames_data.get("frames", []))
                    do_batch = (
                        app.state.batch_mode
                        and _pipeline_has_batch                    # v4.0.101 cached
                        and pipeline_manager.batch_available()
                    )
                    if do_batch:
                        _gather_more_groups(hot_q, gathered)
                        total_frames = sum(len(g.get("frames", [])) for g in gathered)
                    _failed = []
                    if do_batch and total_frames > 1:
                        success = _process_gathered_groups_batched(gathered, allow_eject=True, failed_out=_failed)
                    else:
                        # Unbatched — original behavior, for EVERY gathered group (4.0.460: with
                        # ≤1 frame in total, the extra groups the gather had pulled off the queue
                        # were dropped — never inferred, stored or eject-evaluated)
                        success = True
                        for _fd in gathered:
                            if not _process_frame_batch(_fd, allow_eject=True):
                                success = False
                                _failed.append(_fd)

                    if not success:
                        # YOLO failed after retry — fail-safe eject + spill the FAILED groups to cold
                        # (4.0.439 — only those; the others were already inferred, evaluated + stored)
                        for fd in (_failed or gathered):
                            # 4.0.444 — the PHYSICAL fail-safe eject is opt-in (MVE_FAILSAFE_EJECT=1).
                            # Until 4.0.444 a YOLO error never reached this branch (it was stored as
                            # "no detections"), so in practice it never fired; turning it on means
                            # every product is ejected while YOLO is down. The replay below always runs.
                            if cfg_module.EJECTOR_ENABLED and _FAILSAFE_EJECT:
                                capture_encoder = fd.get("encoder", 0)
                                eject_data = json.dumps({"encoder": capture_encoder, "dm": None})
                                watcher.redis_connection.update_queue_messages_redis(
                                    eject_data, stream_name="ejector_queue"
                                )
                                logger.warning(f"FAIL-SAFE EJECT: YOLO failed, ejecting encoder={capture_encoder}")
                            cold_q.put(fd)
                            logger.debug(f"Hot frame spilled to cold queue after YOLO failure (encoder={fd.get('encoder')})")
                except Exception as e:
                    logger.error(f"Hot processing error: {e}")
                    # Don't lose any gathered frames — spill all to cold.
                    for fd in (gathered if 'gathered' in locals() else [frames_data]):
                        try:
                            cold_q.put(fd)
                        except Exception:
                            pass
                continue

            # Phase 2: Hot queue empty — try cold queue (FIFO — oldest first).
            # v4.0.102 — REVERTED v4.0.101's `cold_q.get(timeout=1.0)`. That
            # change assumed cold_q was a stdlib queue.Queue but it's a
            # custom `services.watcher.ColdDiskQueue` whose `.get()` takes
            # NO arguments and returns `None` immediately when empty (does
            # NOT block). v4.0.101's kwarg raised TypeError on every poll,
            # spraying "unexpected keyword argument 'timeout'" errors and
            # effectively disabling cold-queue draining. Restoring the
            # original signature. The 50 ms hot_q timeout at the top of
            # this loop already provides the "re-poll" heartbeat I wanted.
            frames_data = cold_q.get()
            if frames_data:
                # Skip stale frames — no point running inference on frames
                # whose raw images have already been cleaned up
                enqueue_age = time.time() - frames_data.get('_enqueue_t', 0)
                if enqueue_age > 600:  # older than 10 minutes → discard
                    continue
                try:
                    _ok = _process_frame_batch(frames_data, allow_eject=False)
                except Exception as e:
                    _ok = False
                    logger.error(f"Cold processing error: {e}")
                if not _ok:
                    # 4.0.444 — inference failed (YOLO down): put it back for a later replay
                    # instead of dropping it (it is still discarded once >10 min old, above)
                    _n = int(frames_data.get('_cold_attempts', 0) or 0) + 1
                    if _n < 5:
                        frames_data['_cold_attempts'] = _n
                        try:
                            cold_q.put(frames_data)
                        except Exception:
                            pass
                        time.sleep(1.0)   # inference is down — don't spin on replays
                    else:
                        logger.warning(f"Cold frame dropped after {_n} failed inference attempts (encoder={frames_data.get('encoder')})")
                continue

            # Both queues empty — brief sleep to avoid busy-wait
            time.sleep(0.05)

        except Exception as e:
            logger.error(f"Inference worker error: {e}")
            time.sleep(0.1)

# Start inference worker threads
for i in range(INFERENCE_WORKERS):
    t = threading.Thread(target=inference_worker_thread, daemon=True, name=f"inference-worker-{i+1}")
    t.start()
logger.info(f"{INFERENCE_WORKERS} inference worker thread(s) started")


# =============================================================================
# Autoscaler — monitors queue pressure every 5 min, scales workers dynamically
# =============================================================================
AUTOSCALE_INTERVAL = 10    # 4.0.50 — was 30s; a 24-core box's disk queue can
                           # fill in <5s at 70+ fps, so 30s reaction guarantees
                           # a spike-to-CRITICAL every burst. 10s cuts that
                           # window to a single tick while keeping load nil.
MAX_DISK_WRITERS = _max_disk_writers
MAX_INFERENCE_WORKERS = _max_inference_workers
MIN_INFERENCE_WORKERS = INFERENCE_WORKERS  # baseline — never go below startup count
_ok_streak = 0  # consecutive OK checks before scaling down

def _autoscaler():
    """Background thread: checks queue depth every 5 min and scales resources.

    Levels based on actual queue pressure:
        OK       — queues near-empty          → no change
        WARNING  — queues building up         → double current resources
        CRITICAL — queues overflowing         → quadruple current resources
    """
    global INFERENCE_WORKERS, _ok_streak
    import services.watcher as _watcher_mod
    from services.watcher import _disk_queue, add_disk_writers
    # 4.0.51 — DB writer scaling now driven from here too. The db module
    # bootstraps 2 threads at import and exposes add_db_writers(count)
    # for the same growth pattern the disk pool uses.
    from services import db as _db_mod
    from services.db import _db_queue, add_db_writers
    try:
        import psutil as _ps
    except Exception:
        _ps = None
    # 4.0.51 — never add writer threads (disk OR db) when CPU is already
    # above this threshold. Contention on a CPU-bound workload cannot be
    # cured by adding more threads — the queue drains at the same rate
    # AND every additional thread makes latency worse for the rest of
    # the pipeline (inference, ejector, HTTP). This is the guard that
    # would have prevented the 4.0.50 khoy regression.
    CPU_HEADROOM_CEIL = 75.0  # percent, box-wide

    def _cpu_ok(scale_reason: str) -> bool:
        """Return True only if there is genuine CPU headroom to add threads.

        v4.0.269 — hardened after the khoy thrash. The old reading used
        `cpu_percent(interval=None)`, which is unreliable: the first call
        returns 0.0, and back-to-back calls (disk then db in the same loop)
        measure a near-zero window and always pass — so the gate never
        actually blocked the disk-writer ramp while the box was saturated.
        Now take a real BLOCKING sample AND check the run-queue: if the
        1-min load already meets/exceeds the logical core count, the box is
        oversubscribed and more encode-threads can only make it worse."""
        if _ps is None:
            return True   # unknown → don't refuse scale-up
        try:
            pct = _ps.cpu_percent(interval=0.3)   # blocking → accurate reading
        except Exception:
            pct = 0.0
        try:
            load1 = os.getloadavg()[0]
        except (OSError, AttributeError):
            load1 = 0.0
        if pct >= CPU_HEADROOM_CEIL or (load1 and load1 >= _cpu_logical):
            logger.warning(
                f"[Autoscaler] SKIP {scale_reason} scale-up — CPU {pct:.0f}% / "
                f"load {load1:.1f} on {_cpu_logical} cores. More threads worsen contention."
            )
            return False
        return True

    # First check after 30s (let system warm up), then every AUTOSCALE_INTERVAL
    time.sleep(30)
    while True:
        try:
            # ── Measure disk queue pressure ──
            disk_qsize = _disk_queue.qsize()
            disk_pct = (disk_qsize / _disk_queue.maxsize * 100) if _disk_queue.maxsize else 0
            disk_count = _watcher_mod._disk_writers_count  # read live value from module

            # 4.0.51 — DB queue pressure, same shape.
            db_qsize = _db_queue.qsize()
            db_pct = (db_qsize / _db_queue.maxsize * 100) if _db_queue.maxsize else 0
            db_count = _db_mod._db_writers_count

            # ── Measure inference queue pressure (hot=RAM, cold=disk) ──
            inf_hot = _watcher_mod._hot_queue.qsize() if _watcher_mod._hot_queue else 0
            inf_cold = _watcher_mod._cold_queue_disk.qsize() if _watcher_mod._cold_queue_disk else 0
            inf_qlen = inf_hot + inf_cold
            inf_qmax = _watcher_mod._hot_queue.maxsize if _watcher_mod._hot_queue else 0

            # ── Classify ──
            #   Disk:      >25% full → CRITICAL,  >5% → WARNING
            #   Inference: hot frames queuing means ejector can't keep up
            if disk_pct > 25:
                disk_level = "CRITICAL"
            elif disk_pct > 5:
                disk_level = "WARNING"
            else:
                disk_level = "OK"

            if inf_hot > 10 or inf_cold > 1000:
                inf_level = "CRITICAL"    # Hot backing up OR cold growing large
            elif inf_hot > 3 or inf_cold > 100:
                inf_level = "WARNING"
            else:
                inf_level = "OK"

            # ── Publish state so API/dashboard can read it ──
            app.state.autoscaler = {
                "disk_level": disk_level,
                "inf_level": inf_level,
                "disk_writers": disk_count,
                "inference_workers": INFERENCE_WORKERS,
                "disk_queue_pct": round(disk_pct, 1),
                "disk_queue_len": disk_qsize,
                "disk_queue_max": _disk_queue.maxsize,
                "inf_queue_len": inf_qlen,
                "inf_queue_max": inf_qmax,
                "inf_hot": inf_hot,
                "inf_cold": inf_cold,
            }

            logger.info(
                f"[Autoscaler] Disk: {disk_qsize}/{_disk_queue.maxsize} ({disk_pct:.0f}%) [{disk_level}] | "
                f"DB: {db_qsize}/{_db_queue.maxsize} ({db_pct:.0f}%) | "
                f"Inf: hot={inf_hot} cold={inf_cold} [{inf_level}] | "
                f"Workers: {disk_count} disk, {db_count} db, {INFERENCE_WORKERS} inference"
            )

            # ── Scale disk writers (gated on CPU headroom in 4.0.51) ──
            if disk_level == "CRITICAL" and disk_count < MAX_DISK_WRITERS and _cpu_ok("disk"):
                # Quadruple: add 3× current (so total = 4× current)
                add = min(disk_count * 3, MAX_DISK_WRITERS - disk_count)
                if add > 0:
                    add_disk_writers(add)
                    logger.warning(f"[Autoscaler] CRITICAL disk — scaled {disk_count} -> {_watcher_mod._disk_writers_count}")
            elif disk_level == "WARNING" and disk_count < MAX_DISK_WRITERS and _cpu_ok("disk"):
                # Double: add current count (so total = 2× current)
                add = min(disk_count, MAX_DISK_WRITERS - disk_count)
                if add > 0:
                    add_disk_writers(add)
                    logger.warning(f"[Autoscaler] WARNING disk — scaled {disk_count} -> {_watcher_mod._disk_writers_count}")

            # 4.0.51 — Scale DB writers (same shape as disk, same gate)
            MAX_DB_WRITERS = 12  # matches add_db_writers' internal cap
            if db_pct > 25 and db_count < MAX_DB_WRITERS and _cpu_ok("db"):
                add = min(db_count * 3, MAX_DB_WRITERS - db_count)
                if add > 0:
                    add_db_writers(add)
                    logger.warning(
                        f"[Autoscaler] CRITICAL db queue {db_pct:.0f}% — "
                        f"scaled {db_count} -> {_db_mod._db_writers_count}"
                    )
            elif db_pct > 5 and db_count < MAX_DB_WRITERS and _cpu_ok("db"):
                add = min(db_count, MAX_DB_WRITERS - db_count)
                if add > 0:
                    add_db_writers(add)
                    logger.warning(
                        f"[Autoscaler] WARNING db queue {db_pct:.0f}% — "
                        f"scaled {db_count} -> {_db_mod._db_writers_count}"
                    )

            # ── Scale inference workers (up AND down) ──
            # 4.0.272 — CPU-gate the scale-UP, same as disk/db. This was the third
            # death-spiral: inference queue backs up -> multiply workers x4 -> the
            # extra post-processing/dispatch threads add CPU contention -> queue
            # stays high -> ramp to max, even on an already-saturated box. The gate
            # holds the count steady when there's no CPU headroom (scale-DOWN below
            # is unaffected, so it still shrinks once the queue clears).
            if inf_level == "CRITICAL" and _cpu_ok("inference"):
                _ok_streak = 0
                new_workers = min(INFERENCE_WORKERS * 4, MAX_INFERENCE_WORKERS)
            elif inf_level == "WARNING" and _cpu_ok("inference"):
                _ok_streak = 0
                new_workers = min(INFERENCE_WORKERS * 2, MAX_INFERENCE_WORKERS)
            elif inf_level == "OK":
                _ok_streak += 1
                new_workers = INFERENCE_WORKERS
            else:
                # CRITICAL/WARNING but no CPU headroom: hold steady, don't ramp,
                # and don't count this as an OK tick (so scale-down doesn't trigger).
                new_workers = INFERENCE_WORKERS

            # Scale UP — spawn new threads
            if new_workers > INFERENCE_WORKERS:
                old_count = INFERENCE_WORKERS
                for i in range(old_count, new_workers):
                    t = threading.Thread(
                        target=inference_worker_thread, daemon=True,
                        name=f"inference-worker-{i+1}"
                    )
                    t.start()
                INFERENCE_WORKERS = new_workers
                logger.warning(
                    f"[Autoscaler] {inf_level} inference — "
                    f"scaled UP {old_count} → {new_workers} workers"
                )

            # Scale DOWN — after 3 consecutive OK checks (~90s idle), halve workers
            elif inf_level == "OK" and _ok_streak >= 3 and INFERENCE_WORKERS > MIN_INFERENCE_WORKERS:
                old_count = INFERENCE_WORKERS
                target = max(MIN_INFERENCE_WORKERS, INFERENCE_WORKERS // 2)
                kill_count = old_count - target

                # Signal excess workers to stop via their stop events
                with _worker_stop_lock:
                    stopped = 0
                    for ev in reversed(_worker_stop_events):
                        if stopped >= kill_count:
                            break
                        if not ev.is_set():
                            ev.set()
                            stopped += 1
                    # Clean up signaled events
                    _worker_stop_events[:] = [ev for ev in _worker_stop_events if not ev.is_set()]

                INFERENCE_WORKERS = target
                _ok_streak = 0
                logger.info(
                    f"[Autoscaler] OK inference — "
                    f"scaled DOWN {old_count} → {target} workers (freed {stopped} threads)"
                )

        except Exception as e:
            logger.error(f"[Autoscaler] Error: {e}")

        time.sleep(AUTOSCALE_INTERVAL)

threading.Thread(target=_autoscaler, daemon=True, name="autoscaler").start()
logger.info(f"Autoscaler started — first check in 30s, then every {AUTOSCALE_INTERVAL}s")


# 4.0.62 — Pro camera reconciler. On boot we record every persisted
# `type="pro"` camera as EXPECTED (main.py:394-457). If a Basler / USB3 Vision
# device's firmware locks (green LED blinking with no libusb claim) or the
# container was restarted while the hub was in mid-renegotiation, pypylon
# returns 0 devices at boot and the camera silently disappears from the running
# set. Prior versions of MVE just swallowed that failure: the operator saw
# cam_3 in the persisted config and the discovery panel, but /api/cameras
# didn't have it, and there was no log after the initial WARN.
#
# This reconciler runs every 60s and, for every expected pro cam that ISN'T
# currently in `watcher.cameras`, RE-runs the boot logic (CameraBuffer(basler://
# <serial>) + apply saved props). If pypylon has recovered visibility (e.g.
# because the operator reseated the cable), the camera reappears with zero
# operator action. If it hasn't, the cycle logs a WARN so the operator can see
# how long the camera has been missing.
PRO_RECONCILE_INTERVAL = 60
def _try_usb_soft_reset_for_serial(target_serial):
    """4.0.62 — best-effort software recovery escalation for a wedged USB3
    Vision device. Walk /sys/bus/usb/devices, find any Basler device (VID
    0x2676), and toggle its `authorized` flag. This forces the kernel to
    re-enumerate the port without a physical reseat. Recovers the softer
    firmware-detach state (device visible on lsusb but pylon returns 0);
    won't rescue a fully-wedged VBUS-locked state.

    We match by VID rather than by serial because reading the serial from
    sysfs requires the descriptor to be readable, which is exactly what
    fails in the detach state.
    """
    try:
        import glob as _g
        for vpath in _g.glob("/sys/bus/usb/devices/*/idVendor"):
            try:
                with open(vpath) as _f:
                    if _f.read().strip().lower() != "2676":
                        continue
                dev_dir = os.path.dirname(vpath)
                port_name = os.path.basename(dev_dir)
                # 4.0.442 — not a DIFFERENT, healthy Basler: with two cameras and one missing,
                # the first VID-2676 device found (often the working one) was de-authorized
                # every few minutes. A readable serial that isn't the target = a camera that
                # is enumerated fine; skip it. (The wedged one usually has no readable serial.)
                try:
                    with open(os.path.join(dev_dir, "serial")) as _sf:
                        _ser = _sf.read().strip()
                    if _ser and str(target_serial or "").strip() and _ser != str(target_serial).strip():
                        continue
                except OSError:
                    pass
                auth_path = os.path.join(dev_dir, "authorized")
                if not os.path.exists(auth_path):
                    continue
                logger.warning(
                    f"[ProReconcile] Soft-reset attempt on Basler USB port "
                    f"{port_name} (searching for serial={target_serial})"
                )
                with open(auth_path, "w") as _af:
                    _af.write("0\n")
                time.sleep(1.0)
                with open(auth_path, "w") as _af:
                    _af.write("1\n")
                time.sleep(3.0)  # give the device time to re-enumerate
                return True
            except OSError as _oe:
                logger.debug(f"[ProReconcile] soft-reset on {vpath}: {_oe}")
    except Exception as _e:
        logger.debug(f"[ProReconcile] soft-reset search failed: {_e}")
    return False


def _pro_camera_reconciler():
    time.sleep(20)  # let boot finish before the first reconcile
    consecutive_failures = {}
    while True:
        try:
            expected = getattr(watcher, "_expected_pro_cams", {}) or {}
            running_ids = set(getattr(watcher, "cameras", {}).keys())
            missing = {cid: cfg for cid, cfg in expected.items() if cid not in running_ids}
            if missing:
                for cam_id, cam_config in missing.items():
                    cam_url = cam_config.get("source") or cam_config.get("url")
                    cam_name = cam_config.get("name", f"Pro Camera {cam_id}")
                    if not cam_url:
                        continue
                    consecutive_failures[cam_id] = consecutive_failures.get(cam_id, 0) + 1
                    logger.warning(
                        f"[ProReconcile] cam_{cam_id} ({cam_name}, serial="
                        f"{cam_config.get('serial')}) still missing (attempt "
                        f"{consecutive_failures[cam_id]}) — retrying enumeration"
                    )
                    # After 2 failed plain retries, escalate to a soft USB
                    # reset (authorized flag toggle) before the next attempt.
                    # Rate-limited: only every 3rd cycle so we don't hammer
                    # the port. Skipped entirely for non-root or when sysfs
                    # is read-only (harmless best-effort).
                    if (consecutive_failures[cam_id] >= 3 and
                        consecutive_failures[cam_id] % 3 == 0):
                        _try_usb_soft_reset_for_serial(cam_config.get("serial"))
                    try:
                        cam = CameraBuffer(
                            cam_url,
                            exposure=cam_config.get("exposure", 5000),
                            gain=cam_config.get("gain", 0),
                            fps=cam_config.get("fps", 30),
                            roi_config=cam_config if cam_config.get("roi_enabled") else None,
                            auto_exposure=cam_config.get("auto_exposure", False),
                        )
                        watcher.cameras[cam_id] = cam
                        while len(watcher.camera_paths) < cam_id:
                            watcher.camera_paths.append(None)
                        watcher.camera_paths[cam_id - 1] = cam_url
                        if not hasattr(watcher, 'camera_metadata'):
                            watcher.camera_metadata = {}
                        watcher.camera_metadata[cam_id] = {
                            "name":   cam_name,
                            "type":   "pro",
                            "model":  cam_config.get("model"),
                            "serial": cam_config.get("serial"),
                            "source": cam_url,
                        }
                        apply_camera_config_from_saved(cam, cam_config)
                        _tries = consecutive_failures.pop(cam_id, 0) + 1   # 4.0.462 — read before popping
                        logger.info(
                            f"[ProReconcile] ✓ cam_{cam_id} ({cam_name}) recovered — "
                            f"back in the running set after {_tries} attempts"
                        )
                    except Exception as _pe:
                        # Keep the loop quiet on repeated failure — 1 WARN
                        # above per cycle already tells the operator.
                        logger.debug(f"[ProReconcile] cam_{cam_id} retry failed: {_pe}")
        except Exception as e:
            logger.error(f"[ProReconcile] loop error: {e}")
        time.sleep(PRO_RECONCILE_INTERVAL)

threading.Thread(target=_pro_camera_reconciler, daemon=True, name="pro-cam-reconciler").start()
logger.info(f"Pro camera reconciler started — every {PRO_RECONCILE_INTERVAL}s")


# Main thread - keep application alive
# All work is done in separate threads (uvicorn, inference, capture, etc.)
logger.info('All worker threads started - main thread entering keep-alive loop')
# 4.0.460 — handle SIGTERM. Python is PID 1 here with no handler, so `docker stop/restart`
# waited 10 s and SIGKILLed: queued result rows and un-inferred frames were lost and the
# shutdown hooks never ran. Now: stop capture, park un-inferred frames in the (disk) cold
# queue — replayed after the restart — let the DB writers drain, then stop the web server.
import signal as _signal
_STOP = threading.Event()


def _on_term(signum, frame):
    _STOP.set()


_signal.signal(_signal.SIGTERM, _on_term)
try:
    while not _STOP.is_set():
        _STOP.wait(1)
except KeyboardInterrupt:
    pass
logger.info('Shutting down...')
try:
    watcher.stop_thread = True
except Exception:
    pass
try:
    import queue as _q
    import services.watcher as _wm_stop
    _n_spill = 0
    while True:
        try:
            _fd = _wm_stop._hot_queue.get(timeout=0.01)
        except _q.Empty:
            break
        _wm_stop._cold_queue_disk.put(_fd)
        _n_spill += 1
    if _n_spill:
        logger.info(f"Shutdown: {_n_spill} un-inferred frame group(s) parked in the cold queue")
except Exception as _se:
    logger.warning(f"Shutdown: hot-queue spill failed: {_se}")
try:
    from services.db import _db_queue as _dbq_stop
    _t_stop = time.time()
    while not _dbq_stop.empty() and time.time() - _t_stop < 4.0:
        time.sleep(0.1)
    if not _dbq_stop.empty():
        logger.warning(f"Shutdown: {_dbq_stop.qsize()} result row(s) still queued for the database")
except Exception:
    pass
try:
    if _WEB_SERVER is not None:
        _WEB_SERVER.should_exit = True
        web_server_thread.join(timeout=2.0)
except Exception:
    pass
logger.info('Shutdown complete')
# non-daemon threads (capture, writers…) would keep the process alive until docker's SIGKILL
try:
    logging.shutdown()
finally:
    os._exit(0)
