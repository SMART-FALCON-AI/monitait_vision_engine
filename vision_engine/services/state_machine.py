from enum import Enum
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
import json
import os
import time
import threading
import logging

logger = logging.getLogger(__name__)


# =============================================================================
# STATE MANAGEMENT CLASSES (inspired by fabriqc-local-server)
# =============================================================================

class CaptureState(Enum):
    """Capture states for camera triggering."""
    IDLE = "idle"              # No capture pending
    READY = "ready"            # Ready to capture on trigger
    CAPTURING = "capturing"    # Currently capturing
    PROCESSING = "processing"  # Processing captured images
    ERROR = "error"           # Error state


LIGHT_MODES = ("U_ON_B_OFF", "U_OFF_B_ON", "U_ON_B_ON", "U_OFF_B_OFF")
MAX_PHASE_DELAY_S = 10.0


@dataclass
class CapturePhase:
    """Represents a single capture phase (light mode + delay + cameras + trigger thresholds).

    A capture sequence can have multiple phases, each with different light settings.
    Example: Phase 1 (U light) captures cam 1,2,3, Phase 2 (B light) captures cam 4.

    steps threshold:
      -1 = infinite loop (always capture, no encoder check)
       1 = capture on every 1 step change (default)
       N = capture on every N step changes
    """
    light_mode: str = "U_ON_B_OFF"  # Light mode: U_ON_B_OFF, U_OFF_B_ON, U_ON_B_ON, U_OFF_B_OFF
    delay: float = 0.13  # Delay in seconds after setting light before capture
    cameras: List[int] = field(default_factory=lambda: [1, 2, 3])  # Camera IDs to capture in this phase
    steps: int = 1  # Step/encoder count threshold (1 = every step, -1 = infinite loop)
    analog: int = -1  # Analog value threshold (-1 = disabled)
    # 4.0.474 — "All cameras": the phase captures every camera MVE has right now, including
    # ones hot-plugged later (`cameras` is then only what was there when it was saved).
    all_cameras: bool = False

    def camera_ids(self, all_ids=None) -> List[int]:
        if self.all_cameras and all_ids is not None:
            return sorted(int(c) for c in all_ids)
        return list(self.cameras)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "light_mode": self.light_mode,
            "delay": self.delay,
            "cameras": self.cameras,
            "steps": self.steps,
            "analog": self.analog,
            "all_cameras": bool(self.all_cameras),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any], strict: bool = True) -> 'CapturePhase':
        # 4.0.456 — validated / clamped: the single capture thread sleeps `delay` per phase
        # per trigger, so a typo such as 130 (meant as ms) froze capture for 130 s per product
        # and 1e400 (inf) raised on every trigger; cameras=null raised TypeError on every
        # trigger; an unknown light mode was sent to the board as command 1.
        # strict (the API): a bad value is a 400. Not strict (saved states at boot): fall
        # back + warn, so one odd old phase can't stop every state from loading.
        def _bad(msg, fallback):
            if strict:
                raise ValueError(msg)
            logger.warning(f"saved state phase: {msg} — using {fallback!r}")
            return fallback
        try:
            delay = float(data.get('delay', 0.13))
        except (TypeError, ValueError):
            delay = _bad(f"phase delay must be a number of seconds (got {data.get('delay')!r})", 0.13)
        delay = _clamp_delay(delay)
        cams = data.get('cameras', [1, 2, 3])
        if cams is None:
            cams = []
        if not isinstance(cams, list):
            cams = _bad("phase cameras must be a list of camera numbers", [])
        cam_ids = []
        for c in cams:
            try:
                cam_ids.append(int(c))
            except (TypeError, ValueError):
                _bad(f"phase camera {c!r} is not a camera number", None)
        mode = str(data.get('light_mode') or 'U_ON_B_OFF')
        if mode not in LIGHT_MODES:
            mode = _bad(f"unknown light mode {mode!r} (one of {', '.join(LIGHT_MODES)})", 'U_ON_B_OFF')
        return cls(
            light_mode=mode,
            delay=delay,
            cameras=cam_ids,
            steps=int(data.get('steps', 1)),  # Default: 1 step change
            analog=int(data.get('analog', -1)),
            all_cameras=bool(data.get('all_cameras', False)),
        )


def _clamp_delay(delay):
    if delay != delay or delay in (float('inf'), float('-inf')):
        return 0.13
    if delay < 0 or delay > MAX_PHASE_DELAY_S:
        logger.warning(f"phase delay {delay} s clamped to 0..{MAX_PHASE_DELAY_S} s")
        return min(max(delay, 0.0), MAX_PHASE_DELAY_S)
    return delay


def _get_default_cameras() -> List[int]:
    """Get default camera IDs based on detected cameras."""
    try:
        from services.camera import DETECTED_CAMERAS
        num_cameras = len(DETECTED_CAMERAS) if DETECTED_CAMERAS else 4
    except ImportError:
        num_cameras = 4
    return list(range(1, num_cameras + 1))


@dataclass
class State:
    """Represents a capture state configuration with multiple phases.

    This class defines a complete capture sequence:
    - Multiple capture phases (each with light mode, delay, cameras)
    - Light status check (closed-loop serial verification before capture)
    - Trigger thresholds (steps and analog) for when to activate

    Default: Single phase with U_ON_B_OFF light, 0.1s delay, all detected cameras.
    """
    name: str
    # 4.0.286 — COMPACT stable integer id, assigned server-side by StateManager.
    # This (NOT the name) is the capture-side id stamped on inference rows, so the
    # DB carries a tiny int and the name/config is "foreign-keyed" from state config.
    # 0 = unassigned; add_state() fills it. Survives renames.
    id: int = 0
    phases: List[CapturePhase] = field(default_factory=lambda: [
        CapturePhase(light_mode="U_ON_B_OFF", delay=0.1, cameras=_get_default_cameras())
    ])
    light_status_check: bool = False  # Verify light state via serial before capturing
    # Trigger thresholds (kept for backward compatibility, prefer phase-level thresholds)
    steps: int = 1  # Step/encoder count threshold (1 = every step, -1 = infinite loop)
    analog: int = -1  # Analog value threshold (-1 = disabled)
    # Per-state camera-prop override. None → "don't touch on activation"; an int → applied
    # to every camera in this state's phases via cv2.CAP_PROP_EXPOSURE / CAP_PROP_GAIN.
    # On switching to a state where these are None, the StateManager restores each camera
    # to the value saved in service_config["cameras"][cid].
    exposure: Optional[int] = None
    gain: Optional[int] = None

    def should_trigger(self, encoder_value: int, analog_value: int) -> bool:
        """Check if state trigger conditions are met.

        Args:
            encoder_value: Current encoder/step count
            analog_value: Current analog sensor value

        Returns:
            True if both thresholds are met (or disabled), False otherwise
        """
        steps_met = self.steps < 0 or encoder_value >= self.steps
        analog_met = self.analog < 0 or analog_value >= self.analog
        return steps_met and analog_met

    def get_all_cameras(self, all_ids=None) -> List[int]:
        """Get all cameras used across all phases (all_ids = MVE's cameras now, for
        'All cameras' phases)."""
        cameras = []
        for phase in self.phases:
            cameras.extend(phase.camera_ids(all_ids))
        return list(set(cameras))

    def is_camera_active(self, camera_id: int) -> bool:
        """Check if a specific camera is active in any phase."""
        return camera_id in self.get_all_cameras()

    def to_dict(self) -> Dict[str, Any]:
        """Convert state to dictionary for JSON serialization."""
        return {
            "name": self.name,
            "id": self.id,
            "phases": [p.to_dict() for p in self.phases],
            "light_status_check": self.light_status_check,
            "steps": self.steps,
            "analog": self.analog,
            "exposure": self.exposure,
            "gain": self.gain,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any], strict: bool = False) -> 'State':
        """Create a State instance from a dictionary. strict=True (the states API): a bad
        phase value is an error; otherwise it falls back with a warning (saved states)."""
        phases_data = data.get('phases', [])
        if phases_data:
            phases = [CapturePhase.from_dict(p, strict=strict) for p in phases_data]
        else:
            # Legacy format support - convert old single-phase format
            phases = [CapturePhase(
                light_mode=data.get('light_mode', 'U_ON_B_OFF'),
                delay=_clamp_delay(float(data.get('delay', 0.13))),
                cameras=data.get('active_cameras', [1, 2, 3, 4])
            )]

        # exposure / gain are optional. Empty string and None both mean "unset".
        def _opt_int(v):
            if v is None or v == "":
                return None
            try:
                return int(v)
            except (TypeError, ValueError):
                return None

        return cls(
            name=data.get('name', 'default'),
            id=int(data.get('id', 0) or 0),
            phases=phases,
            light_status_check=data.get('light_status_check', False),
            steps=int(data.get('steps', 1)),
            analog=int(data.get('analog', -1)),
            exposure=_opt_int(data.get('exposure')),
            gain=_opt_int(data.get('gain')),
        )


# 4.0.475 — named by light + trigger (operator's choice): Encoder = one capture per encoder
# step, -Fast = 0.01 s light settle, Timer = every 5 s, independent of the encoder.
DEFAULT_STATE_NAMES = ["TopLight-Encoder", "TopLight-Encoder-Fast", "TopLight-Timer",
                       "BackLight-Encoder", "BackLight-Encoder-Fast", "BackLight-Timer",
                       "Dual-Encoder", "Dual-Encoder-Fast", "Dual-Timer"]
DEFAULT_STATES_VERSION = 2   # bump when the built-in set changes: sites get the new ones once


def default_states() -> List['State']:
    """4.0.474 — the 9 built-in states, in this order."""
    U, B = "U_ON_B_OFF", "U_OFF_B_ON"
    kinds = {"-Encoder": (0.1, 1), "-Encoder-Fast": (0.01, 1), "-Timer": (5.0, -1)}
    out = []
    for base, modes in (("TopLight", [U]), ("BackLight", [B]), ("Dual", [B, U])):
        for suffix, (delay, steps) in kinds.items():
            phases = [CapturePhase(light_mode=m, delay=delay, cameras=[], all_cameras=True,
                                   steps=(steps if i == 0 else -1), analog=-1)
                      for i, m in enumerate(modes)]
            out.append(State(name=base + suffix, phases=phases))
    return out


class StateManager:
    """Manages state transitions and camera capture synchronization.

    This class handles:
    - State transitions based on encoder and analog values
    - Camera synchronization - which cameras are active
    - Light mode changes
    - Capture timing and delays
    """

    def __init__(self, watcher=None):
        self.watcher = watcher
        self.current_state: Optional[State] = None
        self.capture_state: CaptureState = CaptureState.IDLE
        self.states: Dict[str, State] = {}  # Named states
        self.last_light_mode: Optional[str] = None

        # State synchronization
        self.state_lock = threading.Lock()
        self.state_ready = threading.Event()
        self.capture_complete = threading.Event()

        # Camera-specific events
        self.camera_ready: Dict[int, threading.Event] = {}
        self.camera_complete: Dict[int, threading.Event] = {}

        # Metrics
        self.last_error: Optional[str] = None
        self.error_time: Optional[float] = None
        self.capture_count: int = 0
        self.last_capture_time: Optional[float] = None

        # Initialize default state
        self._init_default_states()

    def _init_default_states(self):
        """4.0.474 — the built-in states (instead of one 'default'): TopLight / BackLight /
        Dual, each -Encoder, -Encoder-Fast and -Timer, all on 'All cameras'. TopLight = U light,
        BackLight = B light, Dual = B then U. See DEFAULT_STATE_NAMES (4.0.475 names).
        A site's saved states load over these (see apply_states_from_config)."""
        self.states = {}
        for st in default_states():
            self.states[st.name] = st
        self.current_state = self.states["TopLight-Encoder"]
        # ids are given by ensure_ids() AFTER the saved states load, so a built-in state
        # never takes (or changes) the id of one of the site's own states

    def ensure_ids(self):
        """4.0.474 — every state without an id gets the next free one (max + 1)."""
        with self.state_lock:
            used = [getattr(s, "id", 0) or 0 for s in self.states.values()]
            nxt = max(used, default=0) + 1
            for st in self.states.values():
                if not getattr(st, "id", 0):
                    st.id = nxt
                    nxt += 1

    def add_state(self, state: State) -> bool:
        """Add or update a named state."""
        try:
            with self.state_lock:
                # 4.0.286 — assign a stable compact id (see State.id). Keep an existing
                # state's id on update; allocate max(existing)+1 on create. This id — not
                # the name — is the capture tag stamped on inference rows.
                existing = self.states.get(state.name)
                if existing is not None and getattr(existing, "id", 0):
                    state.id = existing.id
                elif not state.id:
                    state.id = max([getattr(s, "id", 0) or 0 for s in self.states.values()], default=0) + 1
                self.states[state.name] = state
                # 4.0.438 — editing the ACTIVE state: the capture loop reads current_state, which
                # still pointed to the OLD object, so the edit did nothing until re-activated.
                was_current = getattr(self.current_state, "name", None) == state.name
                if was_current:
                    self.current_state = state
                logger.info(f"Added/updated state: {state.name} (id={state.id})" + (" — active, applied now" if was_current else ""))
            if was_current:
                try:
                    self._apply_state_camera_overrides(state)   # outside the lock (V4L2 writes)
                except Exception as ce:
                    logger.warning(f"State '{state.name}' camera-override apply failed (non-fatal): {ce}")
            return True
        except Exception as e:
            self._handle_error(f"Error adding state: {e}")
            return False

    def remove_state(self, name: str) -> bool:
        """Remove a named state."""
        try:
            with self.state_lock:
                if name in self.states:
                    del self.states[name]
                    logger.info(f"Removed state: {name}")
                    return True
                return False
        except Exception as e:
            self._handle_error(f"Error removing state: {e}")
            return False

    def set_current_state(self, name: str) -> bool:
        """Set the current active state by name."""
        try:
            with self.state_lock:
                if name not in self.states:
                    logger.error(f"State not found: {name}")
                    return False

                state = self.states[name]

                # Handle light mode change for first phase if needed
                if state.phases:
                    first_phase_mode = state.phases[0].light_mode
                    if first_phase_mode != self.last_light_mode:
                        self._handle_light_mode_change(first_phase_mode)
                    self.last_light_mode = first_phase_mode

                self.current_state = state
                self.state_ready.set()
                logger.info(f"Set current state to: {name}")
            # Apply per-state camera-prop override (exposure / gain). If the new
            # state has neither set, restore each affected camera to its own
            # configured value from service_config["cameras"][cid]. Done outside
            # the state_lock critical section — V4L2 prop writes can block for
            # hundreds of ms per camera; we don't want to hold the state_lock for that.
            # (4.0.435 — it actually ran INSIDE the lock, despite this comment.)
            try:
                self._apply_state_camera_overrides(state)
            except Exception as ce:
                logger.warning(f"State '{name}' camera-override apply failed (non-fatal): {ce}")
            return True
        except Exception as e:
            self._handle_error(f"Error setting state: {e}")
            return False

    def _apply_state_camera_overrides(self, state: 'State') -> None:
        """Apply or restore per-state camera exposure/gain on state activation.

        Behaviour per spec:
        - If `state.exposure` is set → push it to every camera in `state.get_all_cameras()`
          via OpenCV `CAP_PROP_EXPOSURE`. Same for `state.gain` with `CAP_PROP_GAIN`.
        - If either is None → for each camera the state uses, restore that camera's
          own configured value from `service_config["cameras"][cid].exposure/gain`
          (so the previous state's override doesn't linger on the hardware).
        - Cameras not in this state's phases are untouched.
        - Cameras with `auto_exposure=true` skip the manual exposure write (still
          allow gain override).
        - Cameras with `auto=true` (4.0.416) skip both: the camera runs them itself.
        """
        if self.watcher is None or not getattr(self.watcher, "cameras", None):
            return
        try:
            import cv2  # local import — keep state_machine import surface light
            from config import load_service_config
            svc = load_service_config() or {}
            cam_cfg_root = svc.get("cameras", {}) or {}
        except Exception as e:
            logger.debug(f"Skipping state camera override (no service config available): {e}")
            return

        cam_ids = state.get_all_cameras(list(self.watcher.cameras.keys()))
        for cid in cam_ids:
            cam = self.watcher.cameras.get(cid) if isinstance(self.watcher.cameras, dict) else None
            if cam is None or not getattr(cam, "camera", None):
                continue
            cam_cfg = cam_cfg_root.get(str(cid), {}) if isinstance(cam_cfg_root, dict) else {}
            auto_exposure = bool(cam_cfg.get("auto_exposure", False))
            if cam_cfg.get("auto") or getattr(cam, "auto", False):
                logger.info(f"State '{state.name}': cam {cid} is in Auto — exposure/gain left to the camera")
                cam._state_override_props = {}   # 4.0.435 — no stale override if Auto is switched off later
                continue

            # Decide target exposure
            target_exp = state.exposure if state.exposure is not None else cam_cfg.get("exposure")
            target_gain = state.gain if state.gain is not None else cam_cfg.get("gain")
            # 4.0.435 — remember the STATE's own values on the camera so its reconnect /
            # restart re-applies them (camera.py _apply_manual_controls); cleared when the
            # state sets none, so the camera's own config comes back.
            try:
                _ov = {}
                if state.exposure is not None:
                    _ov[cv2.CAP_PROP_EXPOSURE] = float(state.exposure)
                if state.gain is not None:
                    _ov[cv2.CAP_PROP_GAIN] = float(state.gain)
                cam._state_override_props = _ov
            except Exception:
                pass
            try:
                if target_exp is not None and not auto_exposure:
                    cam.camera.set(cv2.CAP_PROP_EXPOSURE, float(target_exp))
                if target_gain is not None:
                    cam.camera.set(cv2.CAP_PROP_GAIN, float(target_gain))
                logger.info(
                    f"State '{state.name}' applied to cam {cid}: "
                    f"exposure={'auto-skipped' if auto_exposure else target_exp} gain={target_gain}"
                )
            except Exception as ce:
                logger.warning(f"V4L2 prop set on cam {cid} failed: {ce}")

        # 4.0.456 — cameras the NEW state doesn't use but the previous one overrode: their
        # override stayed on the hardware AND in _state_override_props, so every reconnect
        # re-applied the old state's exposure over the operator's Cameras-tab value
        # ("settings don't stick"). Back to the camera's own configured values.
        try:
            _all = list(self.watcher.cameras.items()) if isinstance(self.watcher.cameras, dict) else []
        except Exception:
            _all = []
        for cid, cam in _all:
            if cid in cam_ids or cam is None or not getattr(cam, "_state_override_props", None):
                continue
            cam._state_override_props = {}
            cam_cfg = cam_cfg_root.get(str(cid), {}) if isinstance(cam_cfg_root, dict) else {}
            if cam_cfg.get("auto") or getattr(cam, "auto", False) or not getattr(cam, "camera", None):
                continue
            try:
                if cam_cfg.get("exposure") is not None and not cam_cfg.get("auto_exposure", False):
                    cam.camera.set(cv2.CAP_PROP_EXPOSURE, float(cam_cfg.get("exposure")))
                if cam_cfg.get("gain") is not None:
                    cam.camera.set(cv2.CAP_PROP_GAIN, float(cam_cfg.get("gain")))
                logger.info(f"State '{state.name}': cam {cid} is not in this state — its own exposure/gain restored")
            except Exception as ce:
                logger.warning(f"V4L2 restore on cam {cid} failed: {ce}")

    def _handle_light_mode_change(self, new_mode: str) -> None:
        """Handle light mode changes via watcher commands."""
        if self.watcher is None:
            return
        try:
            # Map light mode to watcher command
            mode_commands = {
                "U_ON_B_OFF": "U_ON_B_OFF",
                "U_OFF_B_ON": "B_ON_U_OFF",
                "U_ON_B_ON": "U_ON_B_ON",
                "U_OFF_B_OFF": "B_OFF_U_OFF"
            }
            if new_mode in mode_commands:
                cmd = mode_commands[new_mode]
                # Use watcher's light control methods
                if hasattr(self.watcher, 'send_command'):
                    self.watcher.send_command(cmd)
                    logger.info(f"Changed light mode to: {new_mode}")
                else:
                    # 4.0.432 — the watcher has no send_command: nothing was sent here, yet
                    # this logged "Changed light mode". The capture loop applies each phase's
                    # light mode itself (watcher._set_light_mode) on its next capture.
                    logger.info(f"Light mode {new_mode} will be applied by the capture loop on the next capture")
        except Exception as e:
            self._handle_error(f"Error changing light mode: {e}")

    def _handle_error(self, error_msg: str) -> None:
        """Handle errors consistently."""
        self.last_error = error_msg
        self.error_time = time.time()
        self.capture_state = CaptureState.ERROR
        logger.error(error_msg)

    def is_camera_active(self, camera_id: int) -> bool:
        """Check if a camera is active in the current state."""
        if self.current_state is None:
            return True  # Default to active if no state set
        return self.current_state.is_camera_active(camera_id)


    def trigger_capture(self) -> bool:
        """Trigger a capture cycle."""
        try:
            with self.state_lock:
                if self.capture_state == CaptureState.CAPTURING:
                    logger.warning("Capture already in progress")
                    return False

                self.capture_state = CaptureState.CAPTURING
                self.capture_complete.clear()

                # Note: Delays are handled per-phase in capture_frames(), not here

                self.capture_count += 1
                self.last_capture_time = time.time()
                return True
        except Exception as e:
            self._handle_error(f"Error triggering capture: {e}")
            return False

    def complete_capture(self) -> None:
        """Signal that capture is complete."""
        with self.state_lock:
            self.capture_state = CaptureState.IDLE
            self.capture_complete.set()

    def get_status(self) -> Dict[str, Any]:
        """Get current state manager status."""
        return {
            "current_state": self.current_state.to_dict() if self.current_state else None,
            "capture_state": self.capture_state.value,
            "states": {name: s.to_dict() for name, s in self.states.items()},
            "capture_count": self.capture_count,
            "last_capture_time": self.last_capture_time,
            "last_error": self.last_error,
            "error_time": self.error_time
        }



# Global state manager instance (initialized after watcher)
state_manager: Optional[StateManager] = None
