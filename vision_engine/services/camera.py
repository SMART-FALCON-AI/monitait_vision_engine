import cv2
import os
import re
import time
import logging
import threading
import numpy as np
from typing import Optional, Dict, Any, List
from datetime import datetime

logger = logging.getLogger(__name__)

# Force RTSP over TCP to prevent half-grey frames from UDP packet loss
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

# Camera configuration (from environment)
IP_CAMERA_SUBNET = os.environ.get("IP_CAMERA_SUBNET", "")
IP_CAMERA_BRIGHTNESS = int(os.environ.get("IP_CAMERA_BRIGHTNESS", 128))
IP_CAMERA_CONTRAST = int(os.environ.get("IP_CAMERA_CONTRAST", 128))
IP_CAMERA_SATURATION = int(os.environ.get("IP_CAMERA_SATURATION", 128))
CAM_1_PATH = os.environ.get("CAM_1_PATH", "")
CAM_2_PATH = os.environ.get("CAM_2_PATH", "")
CAM_3_PATH = os.environ.get("CAM_3_PATH", "")
CAM_4_PATH = os.environ.get("CAM_4_PATH", "")

# 4.0.415 — frozen-stream watchdog for IP cameras. OpenCV's FFMPEG defaults wait 30 s
# per read, and the buffer only reconnected after 100 failed reads, so a stream that
# went silent while its TCP connection stayed open (the camera dropped the session
# during a network blip and the goodbye never arrived) stayed frozen ~50 min — shoga
# cams .2/.3/.6 on 2026-10-30. Now: reads give up after IP_READ_TIMEOUT_MS, and no
# accepted frame for IP_STALL_SECONDS means "frozen" → log it and reconnect.
IP_OPEN_TIMEOUT_MS = 10000
IP_READ_TIMEOUT_MS = 10000
IP_STALL_SECONDS = 20
# 4.0.452 — the same freeze watchdog for USB: an open camera that stops delivering
# frames (each V4L2 grab() then blocks ~10 s) took 100 failed reads ≈ 17 min to
# reconnect and ≈ 50 min to reach the USB rescue; grey (truncated) frames never
# counted at all, so the last good image was re-captured for every product.
USB_STALL_SECONDS = max(5, int(os.environ.get("MVE_USB_STALL_SECONDS", "30") or 30))


def open_ip_capture(url, open_timeout_ms=IP_OPEN_TIMEOUT_MS, read_timeout_ms=IP_READ_TIMEOUT_MS):
    """Open an RTSP/HTTP stream on FFMPEG with explicit open/read timeouts.

    Pinned to FFMPEG: with no backend, a failed open falls through to OpenCV's
    CAP_IMAGES reader, whose error message prints the full URL (password)."""
    return cv2.VideoCapture(url, cv2.CAP_FFMPEG, [
        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, int(open_timeout_ms),
        cv2.CAP_PROP_READ_TIMEOUT_MSEC, int(read_timeout_ms),
    ])


# 4.0.416 — per-camera "Auto" mode (USB). MVE normally forces every image control
# (manual exposure, gain, brightness, contrast, saturation, gamma, sharpness). Some
# cameras only work in their own automatic mode: nafis-pardis cam 10, an RGB
# "Global Shutter Camera", outputs pure black in manual exposure at ANY value, so
# MVE's forced settings showed a flat grey frame while Cheese (which leaves the
# camera alone) showed a good colour picture. "Auto" hands the camera back to its
# firmware: auto exposure, auto white balance, auto gain where it exists, and every
# other image control at the camera's OWN default (as after a fresh plug-in) — so
# values MVE wrote earlier (e.g. gain 255) don't linger. OpenCV cannot read a
# control's default, hence the raw V4L2 ioctls; a second fd on the device is fine
# while OpenCV streams (v4l2-ctl does the same).
_VIDIOC_QUERYCTRL = 0xC0445624      # _IOWR('V', 36, struct v4l2_queryctrl) — 68 bytes
_VIDIOC_S_CTRL = 0xC008561C         # _IOWR('V', 28, struct v4l2_control)  — 8 bytes
_V4L2_CTRL_FLAG_DISABLED = 0x0001
_V4L2_CTRL_FLAG_READ_ONLY = 0x0004
_V4L2_AUTO_RESET_CTRLS = {          # image controls MVE otherwise forces
    0x00980900: "brightness", 0x00980901: "contrast", 0x00980902: "saturation",
    0x00980903: "hue", 0x00980910: "gamma", 0x00980913: "gain",
    0x0098091b: "sharpness", 0x0098091c: "backlight_compensation",
    0x009a090c: "focus_automatic_continuous",
}
_V4L2_CID_AUTOGAIN = 0x00980912


def v4l2_reset_to_camera_defaults(node):
    """Set the camera's image controls back to its own defaults and switch on its
    auto gain (if it has one). Returns {control: value} actually written; {} if the
    device can't be opened (never raises — Auto mode must not break capture)."""
    import fcntl
    import struct
    written = {}
    try:
        fd = os.open(node, os.O_RDWR | os.O_NONBLOCK)
    except OSError as e:
        logger.warning(f"Auto mode: cannot open {node} to reset controls: {e}")
        return written
    try:
        def _query(cid):
            buf = bytearray(struct.pack("<II32siiiiI2I", cid, 0, b"", 0, 0, 0, 0, 0, 0, 0))
            fcntl.ioctl(fd, _VIDIOC_QUERYCTRL, buf)
            _, ctype, _, mn, mx, _, dflt, flags, _, _ = struct.unpack("<II32siiiiI2I", buf)
            usable = ctype in (1, 2, 3, 9) and not flags & (_V4L2_CTRL_FLAG_DISABLED | _V4L2_CTRL_FLAG_READ_ONLY)
            return usable, dflt

        def _set(cid, name, value):
            try:
                fcntl.ioctl(fd, _VIDIOC_S_CTRL, bytearray(struct.pack("<Ii", cid, int(value))))
                written[name] = int(value)
            except OSError:
                pass        # e.g. EBUSY on a control that is inactive in this mode

        for cid, name in _V4L2_AUTO_RESET_CTRLS.items():
            try:
                usable, dflt = _query(cid)
            except OSError:
                continue    # camera has no such control
            if usable:
                _set(cid, name, dflt)
        try:
            if _query(_V4L2_CID_AUTOGAIN)[0]:
                _set(_V4L2_CID_AUTOGAIN, "gain_automatic", 1)
        except OSError:
            pass
    finally:
        os.close(fd)
    return written


# ---------------------------------------------------------------------------
# 4.0.54 — Self-healing V4L2 path recovery.
#
# Problem observed on kiancord: MVE addresses cameras by /dev/videoN which
# is NOT stable across USB re-enumeration. When one physical camera drops
# and re-attaches (bad cable / hub renegotiation / firmware watchdog), the
# kernel reassigns node numbers — the surviving cameras keep their old
# numbers, the flaky one lands on a NEW pair (e.g. video10/11 → video11/12).
# The saved config still points at the OLD path, so cv2.VideoCapture opens
# a metadata sibling or a vanished node, grab() returns nothing forever,
# and the existing reconnect loop at buffer() line ~766 spins on the same
# broken path indefinitely.
#
# Recovery strategy (kept minimal, ships with no image rebuild required):
#   1. Track which V4L2 paths are currently bound by a live CameraBuffer
#      in a module-level set so the resolver never steals another cam's
#      device node.
#   2. After N consecutive reconnect cycles yield zero valid frames, probe
#      the unclaimed EVEN /dev/videoN nodes — the first one that opens AND
#      delivers a frame with non-zero geometry within ~2s replaces the
#      stale source. Metadata siblings (odd nodes by convention, or nodes
#      that open but never yield a valid frame) are filtered by the probe.
#   3. On self.stop / release, the path is unregistered so a future rebind
#      can reclaim it.
#
# This is a per-instance heal, not a global rescan — each broken camera
# fixes itself independently and other cams keep serving frames the whole
# time. If no replacement is found, the existing reconnect loop continues
# unchanged, so the failure mode is at worst identical to today's.
# ---------------------------------------------------------------------------
_V4L_BINDINGS_LOCK = threading.Lock()
_V4L_BOUND_PATHS: set = set()

# v4.0.138 — deterministic USB-renumber recovery via /dev/v4l/by-path.
# Every time we open a /dev/videoN successfully, we snapshot the current
# `/dev/v4l/by-path/…` symlink that resolves to that node. That symlink is
# tied to the physical USB bus:port, not the /dev/videoN index. When the
# same physical camera later comes back on a DIFFERENT /dev/videoN because
# a hub or another device renumbered the bus, following the SAME by-path
# lands us on the same physical camera again — no fuzzy "grab the next
# unclaimed videoN" logic, no risk of swapping cam-4's ROI onto cam-6's
# frames. Memo lives in-process only; on MVE restart it's rebuilt on the
# first successful open per camera (usually within the first frame poll).
_V4L_BY_PATH_MEMO: Dict[str, str] = {}          # last-known-good /dev/videoN → its by-path
_V4L_BY_PATH_MEMO_LOCK = threading.Lock()

# 4.0.367 — AUTHORITATIVE config by-path per boot-resolved /dev/videoN. Unlike the
# memo above (which is only learned AFTER a node delivers a frame), this is seeded
# straight from the persisted config's by-path source at boot, so a camera can
# ALWAYS re-resolve its stable /dev/v4l/by-path/… on reconnect — even when the
# boot-resolved raw node was already stale and never delivered a single frame
# (the kiancord cam6 "breaks on every restart" case). Keyed: resolved node → by-path.
_CONFIG_BYPATH_FOR_SOURCE: Dict[str, str] = {}

# 4.0.380 CAM-ID-STABLE — persisted config ID per boot-resolved source. USB cameras
# are keyed POSITIONALLY by the watcher (`enumerate(camera_paths, start=1)`), but the
# persisted `cameras` dict is keyed by the operator's camera ID. Those two agree only
# while the persisted IDs happen to be a contiguous 1..N. Once a middle entry is
# removed — a deleted camera, or a ghost entry (a dead raw /dev/videoN, or a UVC
# `-video-index1` METADATA node added as if it were a capture device) — every source
# after the gap reads the config of a DIFFERENT physical camera, and any position with
# no matching key silently falls back to CameraBuffer defaults (gain=100/exposure=100).
# The wrong values are then auto-saved, so the config LOOKS consistent afterwards while
# cameras quietly lost their settings (hashtgerd 2026-09-01: keys 3,4,6,7,8,9 → cams
# 1,2,5 reset to gain 100). Keyed: resolved node → persisted config ID (str).
_PERSISTED_CFG_ID_FOR_SOURCE: Dict[str, str] = {}

# 4.0.466 — saved USB cameras that were NOT opened at boot, and why (config ID → reason):
# their USB port is empty, or another camera is saved on the same port. Shown on the
# camera's card so a camera never just disappears from the list.
_CAMERA_PORT_PROBLEMS: Dict[str, str] = {}


def usb_port_label(source) -> str:
    """`/dev/v4l/by-path/pci-0000:00:14.0-usb-0:4.4:1.0-video-index0` → `usb-0:4.4`
    (newer udev also names it `…-usbv2-0:4.4:…` → `usbv2-0:4.4`)."""
    m = re.search(r"(usb(?:v\d+)?-\d+:[\d.]+)", str(source or ""))
    return m.group(1) if m else str(source or "")


def usb_port_key(source) -> str:
    """One spelling per port (aliases compare equal even while the port is empty)."""
    return re.sub(r"-usbv\d+-", "-usb-", str(source or ""))


def same_usb_port(a, b) -> bool:
    """4.0.466 — do two USB sources name the same device? Compared by what they resolve
    to, so one port under two by-path names (usb-0:7 / usbv2-0:7), or a stale raw
    /dev/videoN that is a saved port's node right now, count as the same."""
    a, b = str(a or ""), str(b or "")
    if not a or not b:
        return False
    if a == b or usb_port_key(a) == usb_port_key(b):
        return True
    if not (a.startswith("/dev/") and b.startswith("/dev/")):
        return False
    try:
        ra, rb = os.path.realpath(a), os.path.realpath(b)
        return ra == rb and ra.startswith("/dev/video") and os.path.exists(ra)
    except Exception:
        return False


def camera_port_problems() -> Dict[str, str]:
    """Copy of the boot-time port problems (config ID → reason)."""
    return dict(_CAMERA_PORT_PROBLEMS)


def set_camera_port_problem(cam_id, reason=None):
    """Set (or clear, reason=None) a camera's port problem after an operator port edit."""
    if reason:
        _CAMERA_PORT_PROBLEMS[str(cam_id)] = reason
    else:
        _CAMERA_PORT_PROBLEMS.pop(str(cam_id), None)


def mask_url_password(source) -> str:
    """4.0.452 — `rtsp://user:pass@host/path` → `rtsp://user:***@host/path` (for the UI).
    Split at the LAST '@' of the address so a password containing '@' or '#' is hidden whole."""
    s = str(source or "")
    if "://" not in s or "@" not in s:
        return s
    scheme, rest = s.split("://", 1)
    creds, _, host = rest.rpartition("@")
    if ":" not in creds:
        return s
    return f"{scheme}://{creds.split(':', 1)[0]}:***@{host}"


def safe_source(source) -> str:
    """4.0.413 — a camera source that is safe to LOG: `rtsp://user:pass@host/path`
    → `host/path`; USB paths / basler:// URIs pass through unchanged. Was inlined
    as `src.split('@')[-1]` at four log sites while five others printed the full
    URL — camera passwords landed in the container log on every open/reconnect."""
    s = str(source or "")
    return s.rsplit("@", 1)[-1] if "@" in s else s


def persisted_cfg_id_for_source(source: str):
    """Config ID the given boot-resolved source was persisted under, or None.

    None means "no persisted identity" (fresh install, auto-detect fallback, or a
    camera added after boot) — callers fall back to the positional index.
    """
    try:
        return _PERSISTED_CFG_ID_FOR_SOURCE.get(source)
    except Exception:
        return None

# 4.0.353 USB-RESCUE — last-resort recovery for a camera whose video node is
# ENUMERATED but WEDGED: the device shows in lsusb and the /dev/videoN + by-path
# symlink exist, yet cv2.VideoCapture().open() never delivers a frame (a UVC
# streaming interface left in a bad state by a flaky USB link — exactly the
# kiancord cam-6 case). No amount of release/reopen on the same node recovers it;
# only a physical re-enumeration does. We force one from software by toggling the
# backing USB device's sysfs `authorized` 0→1 (same effect as an unplug/replug),
# then follow the STABLE by-path to whatever /dev/videoN the port re-enumerates
# as. Requires the privileged container's rw /sys (verified present). Rate-limited
# per USB device so a genuinely dead camera can't become a reset storm.
_USB_RESET_LAST: Dict[str, float] = {}          # sysfs usb-device dir → last reset monotonic ts
_USB_RESET_LOCK = threading.Lock()
_USB_RESET_MIN_INTERVAL = 45.0                   # seconds between resets of the SAME port


def _by_path_for_video_node(video_node: str) -> Optional[str]:
    """Return the currently-active /dev/v4l/by-path/… symlink whose target
    resolves to ``video_node`` (e.g. `/dev/video7`). None when the machine
    doesn't have v4l by-path symlinks (very minimal container base) or when
    the node isn't reachable through any."""
    if not video_node or not video_node.startswith('/dev/video'):
        return None
    import glob
    try:
        target = os.path.realpath(video_node)
    except Exception:
        return None
    for link in glob.glob('/dev/v4l/by-path/*'):
        try:
            if os.path.realpath(link) == target:
                return link
        except Exception:
            continue
    return None


def _remember_by_path(video_node: str) -> Optional[str]:
    """After a successful open on ``video_node``, snapshot the by-path so
    a later USB renumber can be recovered deterministically. Returns the
    resolved by-path for the caller's log line; None when no symlink exists.
    Safe to call with any source — no-op for RTSP / basler / by-path itself.
    """
    if not video_node or not video_node.startswith('/dev/video'):
        return None
    bp = _by_path_for_video_node(video_node)
    if bp:
        with _V4L_BY_PATH_MEMO_LOCK:
            _V4L_BY_PATH_MEMO[video_node] = bp
    return bp


def _recover_via_by_path(original_video_node: str) -> Optional[str]:
    """If ``original_video_node`` has vanished and we previously remembered
    its by-path, return whatever /dev/videoN that by-path resolves to now.
    Only returns a NEW node (different from original) that:
      - exists on disk (by-path symlink still resolves),
      - is not already claimed by another live CameraBuffer.
    Callers still probe the returned node with _probe_v4l_capture_capable
    before adopting it, so a metadata-sibling swap can't sneak through."""
    with _V4L_BY_PATH_MEMO_LOCK:
        bp = _V4L_BY_PATH_MEMO.get(original_video_node)
    if not bp or not os.path.exists(bp):
        return None
    try:
        target = os.path.realpath(bp)
    except Exception:
        return None
    if not target.startswith('/dev/video') or target == original_video_node:
        return None
    with _V4L_BINDINGS_LOCK:
        if target in _V4L_BOUND_PATHS:
            return None
    return target


def _register_v4l_binding(path: str) -> None:
    """Record that ``path`` is currently held by a CameraBuffer.
    The resolver skips bound paths so it never steals another cam's node.
    Safe to call with any path — no-op for non-/dev/video sources."""
    if not path or not path.startswith('/dev/video'):
        return
    with _V4L_BINDINGS_LOCK:
        _V4L_BOUND_PATHS.add(path)


def _unregister_v4l_binding(path: str) -> None:
    """Drop ``path`` from the bound set (e.g. on release, restart, self-heal)."""
    if not path:
        return
    with _V4L_BINDINGS_LOCK:
        _V4L_BOUND_PATHS.discard(path)


def _probe_v4l_capture_capable(path: str, timeout_s: float = 2.0) -> bool:
    """Return True iff ``path`` opens and delivers a frame with non-zero
    geometry within ``timeout_s``. Filters out metadata siblings (open OK
    but read() returns success=False forever) and unpowered / wedged nodes.
    Never raises; always releases the temporary handle."""
    cap = None
    try:
        cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
        if not cap.isOpened():
            return False
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            ok, frame = cap.read()
            if ok and frame is not None and getattr(frame, 'size', 0) > 0:
                shape = getattr(frame, 'shape', None)
                if shape and len(shape) >= 2 and shape[0] > 0 and shape[1] > 0:
                    return True
            time.sleep(0.05)
        return False
    except Exception:
        return False
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass


def _usb_device_dir_for_video_node(video_node: str) -> Optional[str]:
    """Return the sysfs USB *device* directory (e.g. /sys/bus/usb/devices/1-9)
    that backs a /dev/videoN, or None.

    Walks /sys/class/video4linux/<name>/device — which points at the USB
    *interface* (…/1-9:1.0) — up to the first ancestor whose basename looks like
    a USB device id (has '-', no ':'), e.g. `1-9` or `1-10.3`. That directory
    holds the `authorized` toggle used for a soft re-enumeration.
    Accepts a by-path symlink too (resolves it to its /dev/videoN first)."""
    try:
        node = video_node
        if node and not node.startswith('/dev/video'):
            rp = os.path.realpath(node)
            node = rp if rp.startswith('/dev/video') else None
        if not node:
            return None
        name = os.path.basename(node)                       # videoN
        dp = f'/sys/class/video4linux/{name}/device'
        if not os.path.exists(dp):
            return None
        cur = os.path.realpath(dp)                           # …/1-9:1.0 (interface)
        for _ in range(5):
            b = os.path.basename(cur)
            if b and ':' not in b and '-' in b:             # …/1-9 (device)
                return cur
            parent = os.path.dirname(cur)
            if parent == cur:
                break
            cur = parent
        return None
    except Exception:
        return None


def _usb_reset_video_node(video_node: str) -> bool:
    """Force a USB re-enumeration of the port backing ``video_node`` by toggling
    its sysfs ``authorized`` 0→1 (equivalent to an unplug/replug). Rate-limited
    per USB device (``_USB_RESET_MIN_INTERVAL``). Returns True when the toggle was
    written (device should re-appear within a few seconds on the SAME by-path),
    False when the sysfs path is missing, not writable, or throttled.

    Safe: only touches the ONE USB device backing this camera; other cameras on
    other ports are untouched. Best-effort — never raises."""
    dev = _usb_device_dir_for_video_node(video_node)
    if not dev:
        return False
    auth = os.path.join(dev, 'authorized')
    if not os.path.exists(auth) or not os.access(auth, os.W_OK):
        return False
    now = time.monotonic()
    with _USB_RESET_LOCK:
        if now - _USB_RESET_LAST.get(dev, 0.0) < _USB_RESET_MIN_INTERVAL:
            return False
        _USB_RESET_LAST[dev] = now
    port = os.path.basename(dev)
    try:
        with open(auth, 'w') as f:
            f.write('0')
        time.sleep(2.0)                                     # let the device fully drop
        with open(auth, 'w') as f:
            f.write('1')
        time.sleep(3.0)                                     # let udev re-create node + by-path symlink
        logger.warning(
            f"usb-rescue: toggled authorized 0→1 on USB port {port} to recover a "
            f"wedged camera (was {video_node})"
        )
        return True
    except Exception as e:
        logger.warning(f"usb-rescue: reset of USB port {port} failed: {e}")
        return False


def _find_replacement_v4l_path(current_path: str) -> Optional[str]:
    """Look for a replacement /dev/videoN for a stale source.

    v4.0.138 — DETERMINISTIC FIRST: consult the by-path memo. If we opened
    ``current_path`` successfully before, we know which USB bus:port it was
    on. Following the SAME by-path lands us on the same physical camera even
    when the /dev/videoN index changed. Then AND ONLY THEN fall back to
    probing unclaimed nodes — which is the old behaviour, kept for the
    fresh-boot case where the memo is empty.

    Prefers EVEN-numbered nodes in the fallback (metadata siblings are
    conventionally odd), then falls back to odd nodes if no even candidate
    probes green.

    Returns the replacement path, or None if nothing works.
    """
    # v4.0.138 — deterministic by-path recovery. Zero risk of grabbing the
    # wrong physical camera because the bus:port is baked into the symlink.
    recovered = _recover_via_by_path(current_path)
    if recovered and _probe_v4l_capture_capable(recovered, timeout_s=2.0):
        logger.info(
            f"v4l-recover: {current_path} → {recovered} via by-path memo "
            f"(bus:port preserved, no fuzzy hunt needed)"
        )
        return recovered
    import glob
    even_candidates: List[tuple] = []
    odd_candidates: List[tuple] = []
    with _V4L_BINDINGS_LOCK:
        bound_snapshot = set(_V4L_BOUND_PATHS)
    for p in glob.glob('/dev/video*'):
        try:
            n = int(p.replace('/dev/video', ''))
        except ValueError:
            continue
        if p == current_path:
            continue
        if p in bound_snapshot:
            continue
        (even_candidates if n % 2 == 0 else odd_candidates).append((n, p))
    even_candidates.sort()
    odd_candidates.sort()
    for _, p in even_candidates + odd_candidates:
        if _probe_v4l_capture_capable(p, timeout_s=2.0):
            return p

    # 4.0.353 USB-RESCUE — nothing opened. The camera may be WEDGED: enumerated
    # (lsusb + /dev/videoN + by-path all present) but its UVC streaming node never
    # delivers a frame, so release/reopen can't recover it — only a physical
    # re-enumeration can. Find the by-path (memo, or current_path if it already IS
    # a by-path), resolve it to the wedged node, soft re-enumerate that USB port,
    # then follow the SAME stable by-path to whatever /dev/videoN it comes back as.
    bp = None
    with _V4L_BY_PATH_MEMO_LOCK:
        bp = _V4L_BY_PATH_MEMO.get(current_path)
    if not bp and current_path and 'by-path' in current_path:
        bp = current_path
    if bp and os.path.exists(bp):
        wedged = os.path.realpath(bp)
        if _usb_reset_video_node(wedged):
            # after re-enumeration udev re-points the by-path at the fresh node
            if os.path.exists(bp):
                fresh = os.path.realpath(bp)
                with _V4L_BINDINGS_LOCK:
                    _busy = fresh in _V4L_BOUND_PATHS
                if (fresh.startswith('/dev/video') and not _busy
                        and _probe_v4l_capture_capable(fresh, timeout_s=3.0)):
                    logger.warning(f"usb-rescue: recovered {current_path} → {fresh} after USB re-enumeration")
                    return fresh
    return None


def normalize_camera_sources_to_by_path(svc: Dict[str, Any]) -> Dict[str, tuple]:
    """4.0.195 — Rewrite raw `/dev/videoN` in `service_config.cameras[*].source`
    to their `/dev/v4l/by-path/pci-...` equivalents.

    Called at boot from main.py's `apply_saved_config` BEFORE cameras are
    opened. The `/dev/v4l/by-path` directory is populated by udev at OS boot
    and reflects the physical USB port→video-node mapping for THIS run.
    Rewriting the raw path to the by-path form makes the persisted source
    stable against kernel-plug-order renumbering across future boots — a
    port :7 camera that came up as /dev/video6 today and /dev/video8 tomorrow
    still opens correctly because the by-path binds to the USB port, not
    the enumeration order.

    Args:
        svc: service_config dict (modified in place).

    Returns:
        Dict[cam_id -> (old_source, new_source)] for each camera actually
        rewritten. Callers use this to decide whether to persist to DB
        (skip the write when nothing changed — idempotent).

    Safety:
      - Only rewrites when a stable by-path symlink currently resolves to
        the raw source. If the raw path is dead this boot, leave it
        untouched — the operator sees a real "camera disconnected" error
        rather than a silent rewrite to nothing.
      - Skips non-USB sources (rtsp://, http://, basler://, empty).
      - Skips sources that are already a by-path form.
      - Never rewrites metadata siblings (video-index1) — those aren't the
        capture nodes an operator would have configured.
    """
    changes: Dict[str, tuple] = {}
    cams = svc.get("cameras") if isinstance(svc, dict) else None
    if not isinstance(cams, dict):
        return changes
    # 4.0.466 — the ports other cameras are saved on: a stale raw node whose number now
    # belongs to one of them must not be "upgraded" onto that camera's port
    _saved_ports = {str(k): str((c or {}).get("source") or "") for k, c in cams.items()
                    if isinstance(c, dict) and str(c.get("source") or "").startswith("/dev/v4l/by-path/")}
    for cam_id, cfg in cams.items():
        if not isinstance(cfg, dict):
            continue
        src = cfg.get("source")
        if not isinstance(src, str):
            continue
        # Already a by-path form → nothing to do.
        if src.startswith("/dev/v4l/by-path/"):
            continue
        # Only handle raw /dev/videoN. Everything else (rtsp, http, basler,
        # empty) passes through untouched.
        if not (src.startswith("/dev/video") and src[len("/dev/video"):].isdigit()):
            continue
        bp = _by_path_for_video_node(src)
        if not bp:
            # No stable symlink resolves to this raw node right now — likely
            # dead this boot. Leave the config alone so the operator sees
            # the disconnect surface up in the UI instead of a silent
            # rewrite to a non-existent path.
            logger.warning(
                f"[CAM-NORMALIZE] cam {cam_id}: source={src} has no /dev/v4l/by-path "
                f"symlink resolving to it — likely disconnected. Leaving config unchanged."
            )
            continue
        _holder = next((k for k, p in _saved_ports.items() if k != str(cam_id) and same_usb_port(p, bp)), None)
        if _holder is not None:
            logger.error(f"[CAM-NORMALIZE] cam {cam_id}: source={src} is camera {_holder}'s USB port "
                         f"{usb_port_label(bp)} right now - NOT rewritten (pick its own port on the Cameras tab)")
            continue
        cfg["source"] = bp
        _saved_ports[str(cam_id)] = bp
        changes[str(cam_id)] = (src, bp)
    return changes


def _load_persisted_usb_sources_ordered() -> List[str]:
    """v4.0.143 — return the list of USB camera sources from persistence,
    ordered by cam ID (1, 2, 3, ...). Each source is:
      - resolved from `/dev/v4l/by-path/…` symlink to the current /dev/videoN
        target (so downstream code that does `os.path.exists` / registration
        by raw path still works), OR
      - kept as raw /dev/videoN when persistence still has one.
    Skips cams whose source doesn't exist on disk (physically absent).
    Returns an empty list when persistence is empty / unreadable, so callers
    fall back to auto-detection.
    """
    try:
        # Lazy import: config module isn't ready at services.camera import time
        # in every entry-point (some tools import services.camera standalone).
        from config import load_service_config
        svc = load_service_config() or {}
        cams = svc.get("cameras") or {}
        _CAMERA_PORT_PROBLEMS.clear()
        if not cams:
            return []
        try:
            ordered_ids = sorted(cams.keys(), key=lambda k: int(k))
        except (ValueError, TypeError):
            ordered_ids = sorted(cams.keys())
        # 4.0.466 — saved PORTS claim their devices first; a stale raw /dev/videoN entry
        # (pre-4.0.143 config, upload) only gets a device no saved port owns. Otherwise a
        # lower-numbered raw entry whose number now belongs to another camera's port took
        # that camera's place, and its first save made the theft permanent.
        ordered_ids = sorted(ordered_ids, key=lambda k: not str(
            (cams.get(k) or {}).get("source") or "").startswith("/dev/v4l/by-path/"))
        result = []
        _PERSISTED_CFG_ID_FOR_SOURCE.clear()   # 4.0.380 CAM-ID-STABLE — rebuild, never merge
        # 4.0.466 — ONE camera per USB port. Two saved cameras on the same port made the
        # second fail to open, and (with positional numbers) every camera after it took the
        # next one's number (kiancord 2026-11-04: cameras 3 and 4 both saved on usb-0:4.4 —
        # the real camera 4 on usb-0:7 sat unused for 31 h). Now:
        #   * two saved PORTS on one device: one entry is certainly wrong and nothing can
        #     tell which, so NEITHER opens (opening one filed one camera's images,
        #     detections and ejections under the other's number); every card says so.
        #   * a legacy raw /dev/videoN entry never takes a device a saved port owns.
        # 4.0.466 — ONE shared wait for late-enumerating cameras (it was 20 s PER missing
        # camera, before the web server starts: 4 unplugged cameras = ~85 s down at every
        # start). A camera still missing after it waits on its own port and opens by itself.
        try:
            _wait_total = float(os.environ.get("MVE_CAMERA_BYPATH_WAIT_SEC", "20") or 20)
        except Exception:
            _wait_total = 20.0
        _wait_until = time.monotonic() + max(0.0, _wait_total)
        _claims = {}      # device/port key → (camera id, boot-list element, is a saved port)
        _contested = {}   # device/port key → camera ids saved on it

        def _flag(ids, label):
            for i in ids:
                _CAMERA_PORT_PROBLEMS[i] = (
                    f"Cameras {', '.join(ids)} are all saved on USB port {label} - one of them is wrong, "
                    f"so none of them is opened. Give each camera its own port on the Cameras tab.")
            logger.error(f"[CAM-DUP] cameras {', '.join(ids)} are all saved on USB port {label} - none opened")

        def _claim(key, cid, elem, is_port, label):
            """True = this camera owns the device/port; False = not opened (reason set)."""
            cid = str(cid)
            if key in _contested:
                if is_port:
                    _contested[key].append(cid)
                    _flag(_contested[key], label)
                else:
                    _CAMERA_PORT_PROBLEMS[cid] = (f"Saved on a device that is USB port {label}, which other "
                                                  f"cameras are saved on. Pick its own USB port on the Cameras tab.")
                return False
            if key not in _claims:
                _claims[key] = (cid, elem, is_port)
                return True
            owner, owner_elem, owner_is_port = _claims[key]
            if owner_is_port and not is_port:
                logger.error(f"[CAM-DUP] camera {cid}'s saved device is camera {owner}'s USB port {label} "
                             f"right now - camera {cid} is NOT opened")
                _CAMERA_PORT_PROBLEMS[cid] = (f"Its saved device is camera {owner}'s USB port {label} now. "
                                              f"Pick this camera's own port on the Cameras tab.")
                return False
            del _claims[key]                                  # both saved ports (or both raw): neither
            if owner_elem in result:
                result.remove(owner_elem)
            _PERSISTED_CFG_ID_FOR_SOURCE.pop(owner_elem, None)
            _CONFIG_BYPATH_FOR_SOURCE.pop(owner_elem, None)
            _CAMERA_PORT_PROBLEMS.pop(owner, None)
            _contested[key] = [owner, cid]
            _flag(_contested[key], label)
            return False

        for cid in ordered_ids:
            c = cams.get(cid) or {}
            ct = str(c.get("type") or "usb").lower()
            if ct != "usb":
                continue  # skip IP and pro (basler) — those are opened by other paths
            if not c.get("enabled", True):
                continue  # 4.0.466 — a disabled camera never claims its port (boot skips it too)
            src = c.get("source")
            if not isinstance(src, str) or not src:
                continue
            if src.startswith("/dev/v4l/by-path/"):
                # 4.0.344 — a USB camera can enumerate LATE at boot (a slow hub, or a camera that
                # powers up after the app starts), so its /dev/v4l/by-path symlink isn't there yet.
                # WAIT with backoff for the node to appear — up to MVE_CAMERA_BYPATH_WAIT_SEC (default
                # 20 s; 0 disables) IN TOTAL for all missing cameras (4.0.466).
                if not os.path.exists(src):
                    _wait_s = _wait_until - time.monotonic()
                    if _wait_s > 0:
                        logger.warning(f"persisted USB cam {cid}: by-path missing, waiting up to "
                                       f"{_wait_s:.0f}s for late USB enumeration: {src}")
                        _deadline = _wait_until
                        _delay = 0.5
                        while time.monotonic() < _deadline and not os.path.exists(src):
                            time.sleep(_delay)
                            _delay = min(_delay * 1.5, 3.0)   # backoff, capped at 3s
                    if not os.path.exists(src):
                        # 4.0.466 — the camera still runs under its number, WAITING on its own
                        # port: it opens by itself the moment a camera answers there (it used
                        # to be skipped until the next restart). Never on any other device.
                        if not _claim(usb_port_key(src), cid, src, True, usb_port_label(src)):
                            continue
                        logger.warning(f"persisted USB cam {cid}: USB port {usb_port_label(src)} empty - "
                                       f"waiting for its camera on that port")
                        _CAMERA_PORT_PROBLEMS[str(cid)] = (
                            f"No camera answers on its USB port {usb_port_label(src)}. Check the cable; "
                            f"it opens by itself when its camera answers on that port.")
                        _PERSISTED_CFG_ID_FOR_SOURCE[src] = str(cid)
                        result.append(src)   # the buffer is bound to this by-path (see CameraBuffer)
                        continue
                    logger.info(f"persisted USB cam {cid}: by-path appeared after wait: {src}")
                # v4.0.143 — resolve the by-path symlink to its current /dev/videoN target so
                # downstream code sees a normal /dev/video* path. The identity is the port: the
                # CameraBuffer is bound to `src` (_CONFIG_BYPATH_FOR_SOURCE below) and follows it.
                try:
                    resolved = os.path.realpath(src)
                except Exception:
                    resolved = None
                if not resolved or not resolved.startswith("/dev/video") or not os.path.exists(resolved):
                    logger.warning(f"persisted USB cam {cid}: by-path resolves to bad target ({resolved}), skip")
                    continue
                if not _claim(resolved, cid, resolved, True, usb_port_label(src)):
                    continue
                logger.info(f"persisted USB cam {cid}: by-path {src} -> {resolved}")
                # 4.0.367 — the AUTHORITATIVE config by-path for this boot-resolved node: the
                # CameraBuffer is bound to it (consumed once, see CameraBuffer.__init__).
                _CONFIG_BYPATH_FOR_SOURCE[resolved] = src
                # 4.0.380 CAM-ID-STABLE — carry the persisted ID through (its own settings)
                _PERSISTED_CFG_ID_FOR_SOURCE[resolved] = str(cid)
                result.append(resolved)
            elif src.startswith("/dev/video"):
                if not os.path.exists(src):
                    logger.warning(f"persisted USB cam {cid}: raw path missing on disk, skip: {src}")
                    _CAMERA_PORT_PROBLEMS[str(cid)] = "Its saved device is gone. Pick its USB port on the Cameras tab."
                    continue
                if not _claim(os.path.realpath(src), cid, src, False, usb_port_label(_bypath_for_node(src) or src)):
                    continue
                _PERSISTED_CFG_ID_FOR_SOURCE[src] = str(cid)   # 4.0.380 CAM-ID-STABLE
                result.append(src)
            # anything else (rtsp/http/basler/...) doesn't belong in the USB
            # boot list — it's added elsewhere.
        return result
    except Exception as e:
        logger.warning(f"_load_persisted_usb_sources_ordered failed, falling back to auto-detect: {e}")
        return []


def detect_video_devices() -> List[str]:
    """Auto-detect available video devices from /dev/video* (even numbers only).

    Returns a sorted list of video device paths like ['/dev/video0', '/dev/video2', '/dev/video4'].
    Only even-numbered devices are returned as odd numbers are typically metadata devices.

    NOTE: This function only sees UVC / V4L2 cameras. Basler USB3 Vision
    cameras (and other industrial "pro" cameras) do NOT register as
    /dev/video* — they need their own SDK to enumerate. See
    detect_pro_cameras() below.
    """
    import glob
    video_devices = []

    # Find all /dev/video* devices
    pattern = "/dev/video*"
    all_devices = glob.glob(pattern)

    for device in all_devices:
        try:
            # Extract the number from device path
            device_num = int(device.replace("/dev/video", ""))
            # Only use even-numbered devices (odd ones are typically metadata)
            if device_num % 2 == 0:
                video_devices.append((device_num, device))
        except ValueError:
            continue

    # Sort by device number and return just the paths
    video_devices.sort(key=lambda x: x[0])
    return [path for _, path in video_devices]


def detect_pro_cameras() -> List[Dict[str, Any]]:
    """Auto-detect all industrial ("pro") cameras attached to the host.

    Currently only Basler USB3 Vision (via services.basler_camera). As new
    industrial vendors are added (Allied Vision, IDS, FLIR/Teledyne), each
    ships an enumeration function and this aggregator concatenates them so
    the UI sees a single unified "pro" camera list.

    Each entry is: {source, serial, model, vendor, device_class, type: 'pro'}.
    Returns [] when no drivers are installed or no devices are present —
    never raises, so it's safe to call at module load time.
    """
    results: List[Dict[str, Any]] = []
    try:
        from services.basler_camera import detect_basler_cameras
        results.extend(detect_basler_cameras())
    except Exception as e:
        logger.debug(f"Basler enumeration skipped: {e}")
    # Future: Allied Vision (VimbaX), IDS (peak), FLIR/Teledyne (Spinnaker)
    # would append here.
    return results


def scan_network_for_camera_devices(subnet: str = None) -> List[Dict[str, Any]]:
    """Quick scan to detect devices with camera ports open (no authentication needed).

    Returns list of potential cameras with IP, port, and protocol info.
    """
    import socket
    discovered_devices = []

    try:
        # Get subnet
        if subnet:
            scan_subnet = subnet
            logger.info(f"Using custom subnet: {scan_subnet}.0/24")
        elif IP_CAMERA_SUBNET:
            scan_subnet = IP_CAMERA_SUBNET
            logger.info(f"Using configured subnet: {scan_subnet}.0/24")
        else:
            # Auto-detect local subnet
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            local_ip = s.getsockname()[0]
            s.close()
            ip_parts = local_ip.split('.')
            scan_subnet = f"{ip_parts[0]}.{ip_parts[1]}.{ip_parts[2]}"
            logger.info(f"Auto-detected subnet: {scan_subnet}.0/24")

        logger.info(f"Scanning subnet {scan_subnet}.0/24 for camera devices...")

        # Common camera ports and their protocols
        camera_ports = [
            (554, "RTSP", ["stream1", "Streaming/Channels/101", "cam/realmonitor?channel=1&subtype=0", "onvif1", "h264Preview_01_main", "videoMain"]),
            (8554, "RTSP", ["stream1", "live"]),
            (80, "HTTP", ["video.mjpg", "mjpg/video.mjpg", "video", "axis-media/media.amp"]),
            (8080, "HTTP", ["video.mjpg", "video"]),
        ]

        # Scan IP range
        for ip_suffix in range(1, 255):
            ip = f"{scan_subnet}.{ip_suffix}"

            for port, protocol, paths in camera_ports:
                try:
                    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    sock.settimeout(0.1)  # Fast scan
                    result = sock.connect_ex((ip, port))
                    sock.close()

                    if result == 0:
                        # Port is open - this is a potential camera
                        logger.info(f"📹 Found {protocol} service at {ip}:{port}")

                        # Add all potential paths for this camera
                        for path in paths:
                            if protocol == "RTSP":
                                port_str = f":{port}" if port != 554 else ""
                                url = f"rtsp://{ip}{port_str}/{path}"
                            else:  # HTTP
                                port_str = f":{port}" if port != 80 else ""
                                url = f"http://{ip}{port_str}/{path}"

                            discovered_devices.append({
                                "ip": ip,
                                "port": port,
                                "protocol": protocol,
                                "path": path,
                                "url": url
                            })

                        break  # Found open port, move to next IP

                except Exception:
                    continue

        logger.info(f"Quick scan complete. Found {len(set([d['ip'] for d in discovered_devices]))} potential cameras with {len(discovered_devices)} possible paths.")
        return discovered_devices

    except Exception as e:
        logger.error(f"Network scan failed: {e}")
        return []




# Note: IP camera detection is now handled through the camera discovery API
# and saved to the unified "cameras" configuration structure


def get_all_cameras() -> List[str]:
    """Get all available auto-discoverable camera sources (USB + pro).

    Returns a list of camera source strings — /dev/videoN for UVC + basler://SN
    for Basler etc. IP cameras are still stored in the "cameras" config table
    and re-added by the operator, not auto-detected on the local host.

    Priority for UVC (V4L2) sources:
      1. If environment variables (CAM_X_PATH) are set, use those
      2. Otherwise, auto-detect from /dev/video*

    Pro cameras (Basler etc.) are always auto-enumerated via their vendor
    SDKs (Pylon in Basler's case) and appended at the end so operator's
    UVC ordering is preserved.
    """
    all_cameras = []

    # First check if any env vars are explicitly set
    usb_env_vars = [CAM_1_PATH, CAM_2_PATH, CAM_3_PATH, CAM_4_PATH]
    env_cameras_set = any(p for p in usb_env_vars if p)

    if env_cameras_set:
        # Use env vars if set - only add if device exists
        for cam_path in usb_env_vars:
            if cam_path and os.path.exists(cam_path):
                all_cameras.append(cam_path)
                logger.info(f"Found USB camera from env: {cam_path}")
    else:
        # v4.0.143 — PREFER persistence sources over raw /dev/video* scan.
        # If the operator has persisted USB cams (typically with by-path
        # sources written by the save-time normaliser), boot in the SAME
        # cam-ID → physical-device order every time, even after a USB
        # re-enumeration renumbered /dev/videoN. Falls back to raw scan
        # when persistence has no USB cams (fresh install, first boot).
        persisted = _load_persisted_usb_sources_ordered()
        if persisted:
            for cam_path in persisted:
                all_cameras.append(cam_path)
                logger.info(f"Boot: using persisted USB source: {cam_path}")
        else:
            # Auto-detect USB cameras from /dev/video*
            detected = detect_video_devices()
            for cam_path in detected:
                if os.path.exists(cam_path):
                    all_cameras.append(cam_path)
                    logger.info(f"Auto-detected USB camera: {cam_path}")

    # 4.0.50 — append auto-detected "pro" cameras (Basler etc.) after UVC.
    # `type: "pro"` is a first-class camera category alongside "usb" and "ip"
    # so future non-Basler industrial vendors slot in with no schema change.
    for pro in detect_pro_cameras():
        src = pro.get("source")
        if src:
            all_cameras.append(src)
            logger.info(
                f"Auto-detected pro camera: {pro.get('model')} "
                f"(serial={pro.get('serial')}) → {src}"
            )

    # Remove duplicates while preserving order
    seen = set()
    unique_cameras = []
    for cam in all_cameras:
        if cam not in seen:
            seen.add(cam)
            unique_cameras.append(cam)
        else:
            logger.info(f"Skipping duplicate camera: {cam}")

    return unique_cameras


# Detect cameras at module load time
DETECTED_CAMERAS = get_all_cameras()


def _bypath_for_node(node: str):
    """Find the /dev/v4l/by-path/… symlink that resolves to `node`, or None.

    Filesystem-only and frame-independent: unlike the by-path memo it works for a
    camera that has never delivered a single frame, which is exactly the camera that
    most needs a stable path recorded.
    """
    try:
        base = "/dev/v4l/by-path"
        target = os.path.realpath(node)
        for name in os.listdir(base):
            if not name.endswith("-video-index0"):
                continue          # index1+ are metadata siblings, never capture nodes
            link = os.path.join(base, name)
            try:
                if os.path.realpath(link) == target:
                    return link
            except Exception:
                continue
    except Exception:
        pass
    return None


def get_camera_config_for_save(cam, cam_id, camera_metadata=None):
    """Extract camera configuration for saving."""
    if cam is None:
        return None

    config = {
        "roi_enabled": getattr(cam, 'roi_enabled', False),
        "roi_xmin": getattr(cam, 'roi_xmin', 0),
        "roi_ymin": getattr(cam, 'roi_ymin', 0),
        "roi_xmax": getattr(cam, 'roi_xmax', 1280),
        "roi_ymax": getattr(cam, 'roi_ymax', 720),
        # Per-camera auto-exposure opt-in (USB only). Persisted so it survives
        # restart; watcher.py reads it back on next init via
        # CameraBuffer(..., auto_exposure=cc.get('auto_exposure', False))
        "auto_exposure": bool(getattr(cam, 'auto_exposure', False)),
        # 4.0.416 — per-camera "Auto" (USB): the camera runs everything itself.
        "auto": bool(getattr(cam, 'auto', False)),
        # 4.0.15 — Per-camera pixel-to-millimetre calibration. None until
        # the operator enters it on the Cameras tab. Consumers convert
        # px → mm only when present.
        "px_per_mm": getattr(cam, 'px_per_mm', None),
        "px_scale_unit": getattr(cam, 'px_scale_unit', 'mm'),   # 4.0.486
    }

    # Include name from metadata if available
    if camera_metadata and cam_id in camera_metadata:
        meta = camera_metadata[cam_id]
        config["name"] = meta.get("name", f"Camera {cam_id}")
        # Also include type from metadata if available
        if "type" in meta:
            config["type"] = meta["type"]
        # 4.0.50 — pro-camera identity (model + serial). Without this, every
        # auto-save (Save All Configuration, camera edit, AI-model change,
        # state change) would strip model/serial from the persisted config
        # and next boot would show `Basler Camera 3` instead of the friendly
        # `Basler daA1280-54um (24613703)`.
        if meta.get("model"):
            config["model"] = meta["model"]
        if meta.get("serial"):
            config["serial"] = meta["serial"]

    # Add camera source (URL/path)
    if hasattr(cam, 'source'):
        # v4.0.143 — persistence records the physical USB port (/dev/v4l/by-path/…),
        # never the kernel-assigned /dev/videoN. Never fails the save: any exception
        # falls back to the raw source.
        _src_to_save = cam.source
        try:
            # 4.0.466 — a USB camera's saved port IS its identity: save the port it was
            # configured on, never one worked out from the device number it reads right
            # now. That number is reassigned on every USB re-enumeration, and the memo
            # below is keyed by it, so a camera could be saved on ANOTHER camera's port
            # (kiancord 2026-11-04: camera 4 saved on camera 3's usb-0:4.4). Only an
            # explicit operator edit (Cameras tab port picker / config upload) changes it.
            _cfg_bp = getattr(cam, '_config_bypath', None)
            if isinstance(_cfg_bp, str) and _cfg_bp.startswith('/dev/v4l/by-path/'):
                _src_to_save = _cfg_bp
            elif isinstance(_src_to_save, str) and _src_to_save.startswith('/dev/video'):
                # A camera opened on a raw node (no port saved yet): the port of the node it
                # is reading NOW, resolved on the filesystem. 4.0.385 — this works with zero
                # frames delivered (a never-streaming camera kept its raw node in the config,
                # kiancord cam6 /dev/video10). The memo (keyed by node number, possibly stale)
                # only stands in when that node is gone.
                _bp = _bypath_for_node(_src_to_save)
                if not _bp and not os.path.exists(_src_to_save):
                    with _V4L_BY_PATH_MEMO_LOCK:
                        _bp = _V4L_BY_PATH_MEMO.get(_src_to_save)
                if _bp and os.path.exists(_bp):
                    _src_to_save = _bp
                    cam._config_bypath = _bp   # from its first save on, this port is its identity
        except Exception:
            pass
        config["source"] = _src_to_save
        # Determine camera type if not already set from metadata
        if "type" not in config:
            if isinstance(cam.source, str) and cam.source.startswith(("rtsp://", "http://", "https://")):
                config["type"] = "ip"
            elif isinstance(cam.source, str) and cam.source.startswith("basler://"):
                # 4.0.50 — recognise Basler / pro-camera URIs so a save without
                # metadata (rare edge case) still tags the entry correctly and
                # boot-restore picks the "pro" branch.
                config["type"] = "pro"
            else:
                config["type"] = "usb"

        # Extract IP and path from RTSP URL if IP camera
        if config.get("type") == "ip":
            try:
                from urllib.parse import urlparse
                # 4.0.452 — parse WITHOUT the credentials: a password with '#' (or '?')
                # made urlparse return hostname=None, path='' → every save wrote ip None
                _src = str(cam.source)
                _scheme, _, _rest = _src.partition("://")
                parsed = urlparse(f"{_scheme}://{_rest.rpartition('@')[2]}")
                config["ip"] = parsed.hostname
                config["path"] = parsed.path + ("?" + parsed.query if parsed.query else "")
            except:
                pass

    # Set default name if not already set
    if "name" not in config:
        cam_type = config.get("type", "usb")
        config["name"] = f"{'IP' if cam_type == 'ip' else 'USB'} Camera {cam_id}"

    # Prefer _saved_props (user-configured values) over live camera.get() which
    # may return auto-exposure defaults if the camera reset itself
    saved = getattr(cam, '_saved_props', {})
    prop_to_key = {
        cv2.CAP_PROP_EXPOSURE: "exposure",
        cv2.CAP_PROP_GAIN: "gain",
        cv2.CAP_PROP_BRIGHTNESS: "brightness",
        cv2.CAP_PROP_CONTRAST: "contrast",
        cv2.CAP_PROP_SATURATION: "saturation",
        cv2.CAP_PROP_FPS: "fps",
    }
    if saved:
        for prop, key in prop_to_key.items():
            if prop in saved:
                config[key] = int(saved[prop])
    elif hasattr(cam, 'camera'):
        # Fallback: read live values only if no saved props exist
        try:
            for prop, key in prop_to_key.items():
                config[key] = int(cam.camera.get(prop))
        except:
            pass

    return config

def apply_camera_config_from_saved(cam, saved_config, hardware=True):
    """Apply configuration to a running camera (runtime changes from UI/API).

    Also used at startup for IP cameras added after initial USB camera creation.
    hardware=False (4.0.466): only RECORD the values (ROI, flags, _saved_props) — for a
    USB camera about to re-open on another port: its current device may be another
    camera's sensor, and the re-open applies the recorded values to its own.
    """
    if cam is None or saved_config is None:
        return

    # 4.0.460 — pixel/mm calibration: restored only for USB cameras at boot, so an IP / pro
    # camera came back blank and the next save persisted px_per_mm: null
    if 'px_per_mm' in saved_config:
        try:
            _ppm = saved_config.get('px_per_mm')
            cam.px_per_mm = float(_ppm) if _ppm not in (None, "") else None
        except (TypeError, ValueError):
            pass
    if saved_config.get('px_scale_unit') in ('mm', 'cm', 'm', 'in'):
        cam.px_scale_unit = saved_config['px_scale_unit']   # 4.0.486

    # Apply ROI settings
    cam.roi_enabled = saved_config.get('roi_enabled', False)
    cam.roi_xmin = saved_config.get('roi_xmin', 0)
    cam.roi_ymin = saved_config.get('roi_ymin', 0)
    cam.roi_xmax = saved_config.get('roi_xmax', 1280)
    cam.roi_ymax = saved_config.get('roi_ymax', 720)

    # Apply OpenCV settings and update _saved_props for reconnect persistence
    prop_map = {
        'exposure': cv2.CAP_PROP_EXPOSURE,
        'gain': cv2.CAP_PROP_GAIN,
        'brightness': cv2.CAP_PROP_BRIGHTNESS,
        'contrast': cv2.CAP_PROP_CONTRAST,
        'saturation': cv2.CAP_PROP_SATURATION,
        'fps': cv2.CAP_PROP_FPS,
    }
    # If the saved config flips the auto-exposure preference, mirror it onto the
    # CameraBuffer object so subsequent reconnects pick up the new mode.
    if 'auto_exposure' in saved_config:
        cam.auto_exposure = bool(saved_config['auto_exposure'])

    # 4.0.416 — "Auto" (USB): remember the manual values for when Auto is switched
    # off again, but write only FPS; the camera runs the image controls itself.
    _usb = not getattr(cam, 'is_ip_camera', False) and not getattr(cam, 'is_pro_camera', False)
    if 'auto' in saved_config and _usb:
        cam.auto = bool(saved_config['auto'])
    if _usb and not hardware:
        for key, prop in prop_map.items():
            if key in saved_config and hasattr(cam, '_saved_props'):
                cam._saved_props[prop] = saved_config[key]
        return
    if _usb and getattr(cam, 'auto', False) and hasattr(cam, '_apply_auto_controls'):
        try:
            for key, prop in prop_map.items():
                if key in saved_config:
                    cam._saved_props[prop] = saved_config[key]
            if 'fps' in saved_config:
                cam.camera.set(cv2.CAP_PROP_FPS, saved_config['fps'])
            cam._apply_auto_controls()
        except Exception as e:
            logger.error(f"Error applying camera config (auto): {e}")
        return

    if getattr(cam, 'is_pro_camera', False) and hasattr(cam, 'update_prop'):
        # 4.0.452 — Basler (pylon InstantCamera has no .set): through its own update_prop,
        # which maps exposure / gain / fps onto the NodeMap and keeps _saved_props, so a
        # config upload is applied and not written back with the old values by the next save
        try:
            for key, prop in prop_map.items():
                if key in saved_config:
                    cam.update_prop(prop, saved_config[key])
            if 'auto_exposure' in saved_config:
                cam.update_prop("basler.auto_exposure", bool(saved_config['auto_exposure']))
        except Exception as e:
            logger.error(f"Error applying pro camera config: {e}")
        return

    if hasattr(cam, 'camera'):
        try:
            auto_exp = not getattr(cam, 'is_ip_camera', False) and getattr(cam, 'auto_exposure', False)
            if not getattr(cam, 'is_ip_camera', False):
                if auto_exp:
                    # Camera-firmware AE. Skip toggling to manual (mode 1) and also
                    # skip the manual EXPOSURE write below.
                    cam.camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3)
                else:
                    cam.camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3)
                    cam.camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
            for key, prop in prop_map.items():
                if key in saved_config:
                    if auto_exp and key == 'exposure':
                        continue  # don't clobber camera-side AE
                    cam.camera.set(prop, saved_config[key])
                    if hasattr(cam, '_saved_props'):
                        cam._saved_props[prop] = saved_config[key]
            logger.info(
                f"Applied camera config: { {k: saved_config[k] for k in prop_map if k in saved_config} }"
                + (" | auto_exposure=ON (manual exposure skipped)" if auto_exp else "")
            )
        except Exception as e:
            logger.error(f"Error applying camera config: {e}")


class CameraBuffer:
    def __new__(cls, source, *args, **kwargs):
        """Route to BaslerBuffer when the URI says so.

        Preserves the existing `CameraBuffer(source, exposure=...)` call
        sites transparently — no need to change every caller to use the
        factory. If the source is a basler:// URI, __new__ returns a
        BaslerBuffer instance and __init__ below is skipped by Python
        because the returned instance's type is not a CameraBuffer subclass.
        """
        # 4.0.50 — transparent Basler dispatch.
        from services import basler_camera as _basler
        if _basler.is_basler_source(source):
            return _basler.BaslerBuffer(source, *args, **kwargs)
        return super().__new__(cls)

    def __init__(self, source, exposure=100, gain=100, brightness=100,
                 contrast=0, saturation=50, fps=10, roi_config=None,
                 auto_exposure=False, auto=False) -> None:
        """Open a video source (USB /dev/videoX or RTSP URL) and start the buffer thread.

        auto_exposure (USB only): when True, MVE does NOT force the camera into manual
        exposure mode — the camera firmware's own AE algorithm runs and the user-set
        `exposure` value is ignored. `gain`, `brightness`, `contrast`, `saturation`,
        `fps` still apply. Use this for venues where lighting changes a lot and a
        per-state exposure override (state_machine.State.exposure) isn't enough.

        auto (USB only, 4.0.416): the camera runs EVERYTHING itself — auto exposure,
        auto white balance, auto gain where it has one, and every other image control
        at the camera's own default. The manual values are kept (for when Auto is
        switched off) but not written. Only `fps` still applies.
        """
        # If we somehow ended up here for a basler:// source (shouldn't
        # happen thanks to __new__), reroute proactively so we don't crash.
        try:
            from services.basler_camera import is_basler_source
            if is_basler_source(source):
                logger.warning("CameraBuffer.__init__ reached with basler:// source; expected __new__ to route. Ignoring init.")
                return
        except Exception:
            pass

        self.source = source
        self.auto_exposure = bool(auto_exposure)
        self.is_ip_camera = isinstance(source, str) and source.startswith(("rtsp://", "http://", "https://"))
        self.auto = bool(auto) and not self.is_ip_camera
        # 4.0.367 — the camera's STABLE /dev/v4l/by-path/… source (from the config).
        # If set, the reconnect loop re-resolves THIS directly to the current
        # /dev/videoN, so a USB re-enumeration mid-run can never leave the camera
        # hammering a vanished raw node. None for raw-path / RTSP / basler sources.
        self._config_bypath = None
        try:
            if isinstance(source, str):
                if source.startswith("/dev/v4l/by-path/"):
                    self._config_bypath = source
                else:
                    # 4.0.466 — consumed ONCE, by the buffer it was resolved for (boot loader /
                    # port picker set it right before): a later camera started on the same node
                    # NUMBER must not inherit a port that number no longer has.
                    self._config_bypath = _CONFIG_BYPATH_FOR_SOURCE.pop(source, None)
                    if not self._config_bypath and source.startswith("/dev/video"):
                        # 4.0.466 — a USB camera started on a raw node (fresh install,
                        # auto-detect, CAM_n_PATH) is bound to the port of that node from
                        # the start: its reconnects follow that port only, and it never
                        # runs the hunt that took over other cameras' nodes.
                        self._config_bypath = _bypath_for_node(source)
        except Exception:
            self._config_bypath = None
        # 4.0.54 — register this V4L2 path so the self-heal resolver never
        # picks it as a "replacement" for another cam's stuck source.
        # No-op for RTSP/HTTP sources.
        _register_v4l_binding(source)
        # 4.0.50 — expose is_pro_camera on classic UVC/IP buffers too so
        # downstream code can uniformly check `if getattr(cam, 'is_pro_camera', False)`
        # without needing to import BaslerBuffer to distinguish types.
        self.is_pro_camera = False

        # Initialize camera with appropriate backend
        if self.is_ip_camera:
            self.camera = open_ip_capture(source)
            logger.info(f"Initializing IP camera: {safe_source(source)}")
        else:
            self.camera = self._open_usb_capture()     # 4.0.466 — its own port only
            logger.info(f"Initializing USB camera: {self.source}"
                        + (f" (USB port {usb_port_label(self._config_bypath)})" if self._config_bypath else "")
                        + ("" if self._capture_open() else " — port empty, waiting for the camera"))

        # Set resolution
        self.camera.set(cv2.CAP_PROP_FPS, 30)
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        if self.is_ip_camera:
            self.camera.set(cv2.CAP_PROP_BRIGHTNESS, IP_CAMERA_BRIGHTNESS)
            self.camera.set(cv2.CAP_PROP_CONTRAST, IP_CAMERA_CONTRAST)
            self.camera.set(cv2.CAP_PROP_SATURATION, IP_CAMERA_SATURATION)
        else:
            # USB camera: set format, then either force manual exposure (default) or
            # leave auto-exposure on if the user opted in via camera config.
            self.camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M','J', 'P', 'G'))
            if self.auto:
                self._apply_auto_controls()
            elif self.auto_exposure:
                # Mode 3 = aperture priority / camera-side AE. We deliberately do NOT
                # toggle back to mode 1 (manual). Skip the `set(CAP_PROP_EXPOSURE, …)`
                # call too — writing a value would re-enable manual mode on some
                # firmwares and override the AE we just asked for.
                self.camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3)
                logger.info(f"Camera {safe_source(source)}: auto_exposure=True — manual exposure override skipped")
            else:
                self.camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3)
                self.camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
            if not self.auto:
                self.camera.set(cv2.CAP_PROP_AUTO_WB, 1)
                self.camera.set(cv2.CAP_PROP_WB_TEMPERATURE, 6000)
                self.camera.set(cv2.CAP_PROP_AUTOFOCUS, 0)
                self.camera.set(cv2.CAP_PROP_SHARPNESS, 0)
                self.camera.set(cv2.CAP_PROP_GAMMA, 1)
                if not self.auto_exposure:
                    self.camera.set(cv2.CAP_PROP_EXPOSURE, exposure)
                self.camera.set(cv2.CAP_PROP_GAIN, gain)
                self.camera.set(cv2.CAP_PROP_BRIGHTNESS, brightness)
                self.camera.set(cv2.CAP_PROP_CONTRAST, contrast)
                self.camera.set(cv2.CAP_PROP_SATURATION, saturation)
            self.camera.set(cv2.CAP_PROP_FPS, fps)

        success, frame = self.camera.retrieve(0)
        self.success = success
        self.frame = frame
        self.stop = False
        # 4.0.415 — freeze visibility (/api/cameras): wall time of the last accepted
        # frame and how many times the watchdog found this stream frozen.
        self.last_frame_time = None
        self.frozen_reconnects = 0

        # ROI (Region of Interest) settings
        if roi_config:
            self.roi_enabled = roi_config.get('roi_enabled', False)
            self.roi_xmin = roi_config.get('roi_xmin', 0)
            self.roi_ymin = roi_config.get('roi_ymin', 0)
            self.roi_xmax = roi_config.get('roi_xmax', 1280)
            self.roi_ymax = roi_config.get('roi_ymax', 720)
        else:
            self.roi_enabled = False
            self.roi_xmin = 0
            self.roi_ymin = 0
            self.roi_xmax = 1280
            self.roi_ymax = 720

        # Store user-configured values for reconnect persistence and save-to-disk.
        # These are the SOURCE OF TRUTH — not camera.get() which may differ.
        self._saved_props = {
            cv2.CAP_PROP_EXPOSURE: exposure,
            cv2.CAP_PROP_GAIN: gain,
            cv2.CAP_PROP_BRIGHTNESS: brightness,
            cv2.CAP_PROP_CONTRAST: contrast,
            cv2.CAP_PROP_SATURATION: saturation,
            cv2.CAP_PROP_FPS: fps,
        }
        logger.info(f"Camera {safe_source(source)}: exposure={exposure}, gain={gain}, brightness={brightness}, contrast={contrast}, saturation={saturation}, fps={fps}"
                    + (" | auto=ON (camera controls its own image settings)" if self.auto else ""))
        self._restart_requested = False
        self._buffer_thread = threading.Thread(target=self.buffer)
        self._buffer_thread.start()

    def _own_port_node(self):
        """4.0.466 — the /dev/videoN this camera may open: for a camera bound to a USB
        port, the node that PORT has right now, or None while the port is empty. A camera
        with no port (raw node, never saved) keeps its own source."""
        bp = getattr(self, '_config_bypath', None)
        if not bp:
            return self.source
        try:
            if not os.path.exists(bp):
                return None
            node = os.path.realpath(bp)
        except Exception:
            return None
        return node if node.startswith('/dev/video') and os.path.exists(node) else None

    def _open_usb_capture(self):
        """4.0.466 — open this USB camera on ITS OWN PORT only. Reconnects used to re-open
        the last /dev/videoN when the port was empty, and the kernel hands that number to
        the next camera that re-enumerates: the camera then read ANOTHER camera's sensor
        (its images, detections and ejections filed under the wrong number) and pushed its
        own settings onto it. Port empty → nothing is opened (a closed capture; the
        reconnect loop retries). Returns the capture."""
        node = self._own_port_node()
        if node is None:
            # port empty: drop the old node NUMBER too — the kernel gives it to the next camera
            # that enumerates, and it must not count as this camera's device anywhere
            if getattr(self, '_config_bypath', None) and self.source != self._config_bypath:
                _unregister_v4l_binding(self.source)
                self.source = self._config_bypath
            return cv2.VideoCapture()
        if node != self.source:
            if self.source:
                logger.warning(f"USB port {usb_port_label(self._config_bypath)}: now {node} (was {self.source})")
            _unregister_v4l_binding(self.source)
            self.source = node
            _register_v4l_binding(node)
        cap = cv2.VideoCapture(node, cv2.CAP_V4L2)
        if getattr(self, '_config_bypath', None) and self._own_port_node() != node:
            # the port re-enumerated while it opened: this node may be another camera's now
            try:
                cap.release()
            except Exception:
                pass
            return cv2.VideoCapture()
        _remember_by_path(node)
        return cap

    def _capture_open(self) -> bool:
        try:
            return bool(self.camera is not None and self.camera.isOpened())
        except Exception:
            return False

    def set_port(self, by_path) -> bool:
        """4.0.466 — the operator moved this saved camera to another USB port (port
        picker / config upload): follow it NOW. Left on the old port, every later save
        wrote the old port back, or matched this camera to the entry that owns that port
        (names and settings swapped between cameras)."""
        if self.is_ip_camera or not by_path or same_usb_port(by_path, self._config_bypath):
            return False
        logger.warning(f"camera port changed by the operator: USB port {usb_port_label(self._config_bypath)} "
                       f"→ {usb_port_label(by_path)}")
        self._config_bypath = by_path
        try:
            self.restart_camera()      # the buffer thread re-opens on the new port between reads
        except Exception as e:
            logger.warning(f"re-open on USB port {usb_port_label(by_path)} deferred: {e}")
        return True

    def _apply_saved_props(self):
        """Re-apply saved camera properties after reconnect.

        Mirrors the auto_exposure logic from __init__: if the user opted into
        camera-firmware AE via the Auto-Exposure checkbox, leave AE mode on and
        skip the manual CAP_PROP_EXPOSURE write — otherwise the reconnect path
        would clobber the AE every time the camera dropped and re-attached.
        """
        if not self.is_ip_camera and not self._capture_open():
            return   # 4.0.466 — nothing open (port empty): never touch a device that isn't ours
        # Re-apply base camera settings (resolution, format)
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        if not self.is_ip_camera:
            try:
                self.camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
            except Exception:
                pass
            if getattr(self, 'auto', False):
                if cv2.CAP_PROP_FPS in self._saved_props:
                    self.camera.set(cv2.CAP_PROP_FPS, self._saved_props[cv2.CAP_PROP_FPS])
                self._apply_auto_controls()
                return
        self._apply_manual_controls()

    def _apply_auto_controls(self):
        """4.0.416 — "Auto" (USB): the camera runs exposure, white balance and gain
        itself; every other image control goes back to the camera's own default."""
        if not self._capture_open():
            return   # 4.0.466 — the reset opens self.source itself: only when it is OUR port's node
        try:
            reset = v4l2_reset_to_camera_defaults(self.source)
            self.camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3)
            self.camera.set(cv2.CAP_PROP_AUTO_WB, 1)
            logger.info(f"Camera {safe_source(self.source)}: auto=ON — camera runs exposure/white balance/gain "
                        f"itself; controls at camera defaults {reset}")
        except Exception as e:
            logger.warning(f"Camera {safe_source(self.source)}: auto mode apply failed: {e}")

    def _apply_manual_controls(self):
        """MVE-controlled image settings (the default): manual exposure unless the
        Auto-Exposure checkbox is on, then the saved exposure/gain/brightness/
        contrast/saturation/fps."""
        if not self.is_ip_camera:
            try:
                if getattr(self, 'auto_exposure', False):
                    # Mode 3 = aperture priority / camera-side AE. Do NOT toggle back
                    # to manual (mode 1). Below we also skip the EXPOSURE prop write.
                    self.camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3)
                else:
                    self.camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3)
                    self.camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
                self.camera.set(cv2.CAP_PROP_AUTO_WB, 1)
                self.camera.set(cv2.CAP_PROP_WB_TEMPERATURE, 6000)
                self.camera.set(cv2.CAP_PROP_AUTOFOCUS, 0)
                self.camera.set(cv2.CAP_PROP_SHARPNESS, 0)
                self.camera.set(cv2.CAP_PROP_GAMMA, 1)
            except Exception:
                pass
        # 4.0.435 — the ACTIVE STATE's exposure/gain override (StateManager) goes on top of the
        # camera's own saved values, so a reconnect / restart keeps it. It used to be written to
        # the hardware only, and the next reconnect silently reverted to the camera's value. Kept
        # apart from _saved_props: those are what "save camera config" persists.
        props = dict(self._saved_props or {})
        props.update(getattr(self, '_state_override_props', None) or {})
        if not props:
            return
        skip_props = set()
        if not self.is_ip_camera and getattr(self, 'auto_exposure', False):
            # Writing CAP_PROP_EXPOSURE re-enables manual mode on most firmwares,
            # negating the AE we just asked for. Skip just this one prop.
            skip_props.add(cv2.CAP_PROP_EXPOSURE)
        for prop, val in props.items():
            if prop in skip_props:
                continue
            try:
                self.camera.set(prop, val)
            except Exception:
                pass
        logger.info(
            f"Re-applied saved camera config after reconnect: {safe_source(self.source)} | "
            f"props={ {p: v for p, v in props.items() if p not in skip_props} }"
            + (" | auto_exposure=ON (manual exposure skipped)" if cv2.CAP_PROP_EXPOSURE in skip_props else "")
            + (" | state override on top" if getattr(self, '_state_override_props', None) else "")
        )

    def update_prop(self, prop, value):
        """Update a camera property and save it for reconnect persistence.
        In Auto mode the camera owns exposure/gain/brightness/contrast/saturation:
        the value is remembered (for when Auto is switched off) but not written."""
        if prop in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT):
            # 4.0.452 — the resolution is fixed (1280×720, _apply_saved_props) and setting it
            # stops + re-maps the V4L2 buffers while the buffer thread may be inside grab():
            # a native crash (exit 139). Refused.
            raise ValueError("resolution is fixed at 1280x720")
        if prop == cv2.CAP_PROP_FPS and not self.is_ip_camera:
            # 4.0.452 — uvcvideo refuses a frame-rate change while streaming (EBUSY): it was
            # saved but never took effect. Apply it by a re-open on the camera's own thread.
            self._saved_props[prop] = value
            self._restart_requested = True
            return
        if not (getattr(self, 'auto', False) and prop in (
                cv2.CAP_PROP_EXPOSURE, cv2.CAP_PROP_GAIN, cv2.CAP_PROP_BRIGHTNESS,
                cv2.CAP_PROP_CONTRAST, cv2.CAP_PROP_SATURATION)):
            self.camera.set(prop, value)
        self._saved_props[prop] = value

    def set_auto(self, on):
        """4.0.416 — switch "Auto" on/off live (no camera restart needed)."""
        on = bool(on) and not self.is_ip_camera
        if on == getattr(self, 'auto', False):
            return
        self.auto = on
        if on:
            self._apply_auto_controls()
        else:
            self._apply_manual_controls()

    def buffer(self):
        failure_count = 0
        max_failures = 100  # Reconnect after 100 consecutive failures
        # 4.0.412 - exponential reconnect backoff. A camera that stays dead (IP cam
        # off the network, fiber cut, powered off) must NOT be re-opened in a tight
        # loop: the reconnect storm from dead cameras drags the healthy ones down
        # too (shoga: ~2,200 reconnect log lines / 30 min from 2 dead cams). The
        # first loss keeps the original 1s pause (fast recovery from a blip); each
        # further failed cycle waits longer BEFORE re-opening - 5s,10s,20s,... -
        # capped at 1h for IP cams (60s for USB: a re-open is cheap there and a
        # replugged camera should come back quickly). The first real frame resets it.
        consecutive_reconnects = 0
        RECONNECT_BACKOFF_BASE = 5      # seconds; wait before the 2nd re-open
        RECONNECT_BACKOFF_MAX = 3600 if self.is_ip_camera else 60
        # restart_camera() bumps _buffer_gen and starts a fresh buffer thread; this
        # thread then exits even if it is parked mid-backoff (no duplicate readers).
        _my_gen = getattr(self, "_buffer_gen", 0)
        # 4.0.54 — after this many blind reconnect cycles (each = max_failures
        # blank reads + one release/reopen on the same path) we assume the
        # source path itself is stale (e.g. UVC re-enumeration renumbered the
        # device or MVE captured a metadata sibling). At that point, try to
        # resolve a working alternate node instead of spinning forever.
        stale_reconnect_cycles = 0
        STALE_CYCLES_BEFORE_HEAL = 3
        _bypath_ctr = 0   # 4.0.368 — throttle for the proactive by-path drift check
        _gone_checks = 0  # 4.0.466 — consecutive drift checks that found the port link missing
        _last_live = time.monotonic()   # 4.0.415 — last accepted frame (or (re)open), for the freeze watchdog

        while True:
            try:
                if self.stop or getattr(self, "_buffer_gen", 0) != _my_gen:
                    break
                # 4.0.431 — an operator restart (restart_camera) is carried out HERE, by the
                # thread that owns the capture, between reads — never by the web thread
                # while this one may be inside grab() (use-after-free → exit 139).
                if getattr(self, "_restart_requested", False):
                    self._restart_requested = False
                    self._reopen_owned("operator restart")
                    failure_count = 0
                    consecutive_reconnects = 0
                    stale_reconnect_cycles = 0
                    _last_live = time.monotonic()
                    continue
                # 4.0.368 — PROACTIVE by-path tracking. The reactive reconnect below
                # only fires after max_failures(=100) blank reads (~10s) AND only if
                # grab() actually fails; a lingering stale node (exists but streams
                # nothing) could keep the camera dead far longer. So ~once a second,
                # cheaply check whether this camera's STABLE by-path now resolves to a
                # DIFFERENT /dev/videoN than we're reading — if so the USB port
                # re-enumerated, and we switch to the live node AT ONCE, no matter how
                # the old node died (vanished OR lingering). This is what makes cam
                # recovery truly node-number-independent across any number of renumbers.
                _bypath_ctr += 1
                if not self.is_ip_camera and self._config_bypath and _bypath_ctr >= 10:
                    _bypath_ctr = 0
                    # a port link missing on TWO checks in a row (~2 s) is gone, not a udev flicker
                    _gone_checks = 0 if os.path.exists(self._config_bypath) else _gone_checks + 1
                    try:
                        _fresh = os.path.realpath(self._config_bypath)
                    except Exception:
                        _fresh = None
                    if (_fresh and _fresh != self.source and _fresh.startswith("/dev/video")
                            and os.path.exists(_fresh)):
                        logger.warning(f"by-path drift: {self.source} → {_fresh} (proactive switch)")
                        try:
                            self.camera.release()
                        except Exception:
                            pass
                        self.camera = self._open_usb_capture()   # 4.0.466 — re-checks the port after opening
                        self._apply_saved_props()
                        failure_count = 0
                        stale_reconnect_cycles = 0
                    elif self._capture_open() and not os.path.exists(self._config_bypath) and _gone_checks >= 2:
                        # 4.0.466 — its port vanished (unplugged): close now, so this camera never
                        # holds or re-opens the old node number the kernel will hand out again
                        logger.warning(f"USB port {usb_port_label(self._config_bypath)} gone - camera closed, "
                                       f"waiting for it on that port")
                        try:
                            self.camera.release()
                        except Exception:
                            pass
                        self.camera = self._open_usb_capture()   # port empty → closed, source = port
                        self.success = False
                # 4.0.415 — a read that ran into the read timeout is a failed read even
                # when grab() "succeeds": on timeout OpenCV flushes FFMPEG's decoder, which
                # hands back one delayed picture. Counting it as live reset failure_count
                # every timeout, so a frozen stream never reached max_failures and never
                # reconnected (shoga cams 21-23, 2026-10-30). A healthy read takes ~0.1 s.
                _t_grab = time.monotonic()
                grabbed = self.camera.grab()
                if self.is_ip_camera and (time.monotonic() - _t_grab) * 1000 >= IP_READ_TIMEOUT_MS * 0.9:
                    grabbed = False
                success, frame = self.camera.retrieve(0) if grabbed else (False, None)
                grey = False
                if success:
                    # Reject half-grey frames (incomplete decode)
                    # Check bottom 25% of frame for uniform grey (128) pixels
                    h = frame.shape[0]
                    bottom = frame[h * 3 // 4:, :]
                    if np.mean(bottom == 128) > 0.9:
                        success = False
                        grey = True
                        logger.debug("Rejected grey frame (incomplete decode)")
                    else:
                        self.frame = frame
                        self.success = success
                        self.last_frame_time = time.time()
                        _last_live = time.monotonic()
                        failure_count = 0  # Reset counter on successful read
                        consecutive_reconnects = 0  # 4.0.412 - live frame clears reconnect backoff
                        # 4.0.54 — a run of successful reads means the current
                        # source is delivering; clear the stale-cycle budget so
                        # a future drift episode gets the full 3-cycle grace
                        # before the resolver kicks in.
                        stale_reconnect_cycles = 0
                if not success:
                    # Grey frames keep the previous state, as before; they only
                    # count toward the freeze watchdog below.
                    if not grey:
                        self.success = success
                        failure_count += 1

                    # 4.0.415 — freeze watchdog: a stream that delivered no usable frame for
                    # its stall window is frozen, however its reads fail (each blocking up to
                    # the read timeout, or grey) — reconnect now instead of after max_failures
                    # reads. 4.0.452 — USB cameras too (USB_STALL_SECONDS).
                    _silent = time.monotonic() - _last_live
                    _stall = IP_STALL_SECONDS if self.is_ip_camera else USB_STALL_SECONDS
                    if failure_count < max_failures and _silent > _stall:
                        self.success = False
                        self.frozen_reconnects += 1
                        logger.warning(f"{'IP' if self.is_ip_camera else 'USB'} camera {safe_source(self.source)}: "
                                       f"no usable frame for {_silent:.0f}s - frozen, reconnecting "
                                       f"(freeze #{self.frozen_reconnects})")
                        failure_count = max_failures

                    # Auto-reconnect after consecutive failures
                    if failure_count >= max_failures:
                        logger.warning(f"Camera connection lost after {failure_count} failures. Attempting reconnect...")
                        try:
                            self.camera.release()
                            # 4.0.412 - back off BEFORE re-opening (see buffer() top).
                            consecutive_reconnects += 1
                            if consecutive_reconnects == 1:
                                _backoff = 1  # first loss: original brief pause
                            else:
                                _backoff = min(
                                    RECONNECT_BACKOFF_BASE * (2 ** min(consecutive_reconnects - 2, 20)),
                                    RECONNECT_BACKOFF_MAX,
                                )
                                _lbl = safe_source(self.source)
                                logger.info(f"Reconnect backoff: waiting {_backoff}s before re-opening {_lbl} (attempt {consecutive_reconnects})")
                            _slept = 0.0
                            _waiting_port = (not self.is_ip_camera and self._config_bypath
                                             and not os.path.exists(self._config_bypath))
                            while (_slept < _backoff and not self.stop
                                   and getattr(self, "_buffer_gen", 0) == _my_gen
                                   and not getattr(self, "_restart_requested", False)   # 4.0.431 — restart = retry now
                                   # 4.0.466 — a camera waiting on its empty port opens the moment it appears
                                   and not (_waiting_port and os.path.exists(self._config_bypath))):
                                _nap = min(0.5, _backoff - _slept)
                                time.sleep(_nap)
                                _slept += _nap
                            if self.stop or getattr(self, "_buffer_gen", 0) != _my_gen:
                                break

                            # 4.0.54 — self-heal stale /dev/videoN. If reopening
                            # the same USB path hasn't helped after
                            # STALE_CYCLES_BEFORE_HEAL rounds, probe unclaimed
                            # video nodes for one that actually delivers frames
                            # and switch self.source. Scoped to USB — RTSP/HTTP
                            # keeps the old blind-retry behaviour.
                            if not self.is_ip_camera:
                                # 4.0.367 — a camera bound to a USB port re-opens on whatever
                                # /dev/videoN that port has right now (4.0.466: in
                                # _open_usb_capture below — and NOTHING while the port is empty).
                                # Secondary: memo/fuzzy self-heal after N blind cycles.
                                # 4.0.452 — NOT for a camera with a config by-path: its USB port
                                # IS its identity. Unplugged → it stays down; the hunt took over
                                # ANOTHER camera's unclaimed node (its ROI / rules ran on the
                                # wrong images) and the next save made the swap permanent.
                                stale_reconnect_cycles += 1
                                if stale_reconnect_cycles >= STALE_CYCLES_BEFORE_HEAL and not self._config_bypath:
                                    replacement = _find_replacement_v4l_path(self.source)
                                    if replacement:
                                        logger.warning(
                                            f"Stale V4L2 path detected — swapping {self.source} → {replacement} "
                                            f"(after {stale_reconnect_cycles} blind reconnect cycles)"
                                        )
                                        _unregister_v4l_binding(self.source)
                                        self.source = replacement
                                        _register_v4l_binding(self.source)
                                        stale_reconnect_cycles = 0

                            # Reinitialize camera
                            self._restart_requested = False   # 4.0.431 — this re-open serves a pending restart too
                            if self.is_ip_camera:
                                self.camera = open_ip_capture(self.source)
                                logger.info(f"Reconnecting IP camera: {safe_source(self.source)}")
                            else:
                                self.camera = self._open_usb_capture()   # 4.0.466 — own port only
                                if self._capture_open():
                                    logger.info(f"Reconnecting USB camera: {self.source}")
                                else:
                                    logger.info(f"USB camera on port {usb_port_label(self._config_bypath)}: "
                                                f"port empty — nothing opened, retrying")

                            # Re-apply saved camera properties (USB: only when its own port opened)
                            self._apply_saved_props()

                            # Reset failure counter after reconnect attempt
                            failure_count = 0
                            _last_live = time.monotonic()   # 4.0.415 — the new session gets a full freeze window
                            logger.info("Camera reconnection attempted")
                        except Exception as e:
                            logger.error(f"Camera reconnection failed: {e}")
                            time.sleep(5)  # Wait longer before next attempt

                time.sleep(0.0001)
            except Exception as e:
                logger.error(f"Camera buffer error: {e}")
                time.sleep(0.1)
        # 4.0.466 — stopped for good by shutdown() (not a restart's thread hand-over): free
        # the device, so the camera that owns this port can open it
        if getattr(self, "_release_on_stop", False) and getattr(self, "_buffer_gen", 0) == _my_gen:
            try:
                self.camera.release()
            except Exception:
                pass

    def shutdown(self):
        """4.0.466 — stop this camera for good and free its device (the reader thread
        releases it on its way out, never this thread: see restart_camera)."""
        self._release_on_stop = True
        self.stop = True

    def read(self):
        frame = self.frame
        if frame is not None and self.roi_enabled:
            frame = frame[self.roi_ymin:self.roi_ymax, self.roi_xmin:self.roi_xmax]
        return frame

    def _reopen_owned(self, why):
        """Release + re-open the capture. 4.0.431 — ONLY from the buffer thread (or when
        no buffer thread is alive): cv2 drops the GIL in grab() and release(), so freeing
        the capture from another thread while grab() runs inside it is a use-after-free."""
        try:
            self.camera.release()
        except Exception:
            pass
        if self.is_ip_camera:
            self.camera = open_ip_capture(self.source)
        else:
            self.camera = self._open_usb_capture()   # 4.0.466 — own port only (nothing if empty)
        self._apply_saved_props()
        if self.is_ip_camera or self._capture_open():
            logger.info(f"Camera {safe_source(self.source)} re-opened ({why})")
        else:
            logger.info(f"Camera on USB port {usb_port_label(self._config_bypath)}: port empty, nothing opened ({why})")

    def restart_camera(self):
        """Operator restart (/api/camera/{id}/restart).

        4.0.431 — it used to release the capture from the CALLER's thread while the
        buffer thread could be inside grab() on it: a use-after-free that killed MVE with
        exit 139 (nafis-pardis 2026-10-31, the 12-camera site). Now: if the buffer thread
        is running, it is asked to re-open the camera itself between reads (within one
        read; immediately if it is waiting out a reconnect backoff). Only a camera with
        no live buffer thread is re-opened here, after that thread is confirmed gone."""
        t = getattr(self, "_buffer_thread", None)
        if t is not None and t.is_alive() and not self.stop:
            self._restart_requested = True
            return True
        if t is not None and t.is_alive():
            # stop is set: that thread is on its way out — wait for it; releasing while it
            # may still be inside grab() is exactly the crash
            t.join(timeout=5)
            if t.is_alive():
                raise RuntimeError("camera is still stopping (blocked in a read) - try again shortly")
        # 4.0.412 - retire any other (parked) buffer thread for sure
        self._buffer_gen = getattr(self, "_buffer_gen", 0) + 1
        self.stop = True
        self._reopen_owned("operator restart, no running reader")
        success, frame = self.camera.retrieve(0)
        self.success = success
        self.frame = frame
        self.stop = False
        self._restart_requested = False
        self._buffer_thread = threading.Thread(target=self.buffer)
        self._buffer_thread.start()
        return True

