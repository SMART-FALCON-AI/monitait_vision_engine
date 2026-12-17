"""Notifications. 4.0.495 — two kinds, nothing hard-coded:

  * a RULE (procedure, Process tab) notifies: procedure["notify"] = {on, channels, images,
    image_cams, after, cooldown_min, on_end, text, quiet_from, quiet_to}
  * the LANGUAGE of every message is the one of the selector on top of the page (4.0.497):
    service_config["notify"]["lang"], written when the operator changes the selector
  * a REPORT (Advanced tab) in service_config["notify"]["items"]: shift_end, every_hours, daily

service_config["notify"]["channels"]: {id, name, kind, base_url, bot_token, chat_id, enabled};
the old Notifications channel is the built-in channel "default". A rule EVENT starts with the
first match and ends when the rule has not matched for a while; events are stored, so nothing
is repeated or lost over a restart."""
from __future__ import annotations

import json
import logging
import re
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from services import line_reports as lr
from services.report_text import raw as _raw, tx, trend

logger = logging.getLogger(__name__)

WHEN = ("shift_end", "every_hours", "daily")
MAX_ITEMS, MAX_CHANNELS = 100, 20
MAX_IMAGES = 20                     # the most the "most pictures" setting can be

# 4.0.501 — the operator's report settings (Advanced tab), service_config["notify"]["settings"].
# key: (default, lowest, highest). The time zone lives with the shift times (watcher_reset).
SETTINGS = {
    "stop_min": (10, 1, 240),       # a gap this long (minutes) is a stop, in every report and template
    "silent_min": (15, 1, 1440),    # a watcher not heard this long is "no data", not "stopped"
    "event_end_min": (5, 1, 240),   # a camera rule not matched this long is over ("ended" message)
    "max_per_hour": (30, 1, 1000),  # messages one channel may get in an hour
    "report_drop_h": (3, 1, 72),    # a report that could not be sent this long is dropped
    "report_wait_min": (3, 0, 60),  # an every-few-hours report waits this long for late watcher data
    "late_event_min": (30, 1, 1440),  # a rule event noticed this late (after a restart) is not announced
    "max_pictures": (6, 0, MAX_IMAGES),  # the most pictures in one message
    "max_list": (12, 1, 100),       # the most rules / stops listed in a report
}
KEEP_DAYS = 60
_ready = False


def _x(sql, params=(), fetch=None):
    from services.watcher_metrics import _exec
    return _exec(sql, params, fetch)


def _schema() -> None:
    global _ready
    if _ready:
        return
    lr._schema()
    _x("""CREATE TABLE IF NOT EXISTS rule_events (
            id BIGSERIAL PRIMARY KEY, pid TEXT NOT NULL, name TEXT, reason TEXT,
            started TIMESTAMPTZ NOT NULL, last TIMESTAMPTZ NOT NULL, ended TIMESTAMPTZ,
            matches INTEGER NOT NULL DEFAULT 1, score DOUBLE PRECISION, images JSONB);""")
    _x("CREATE INDEX IF NOT EXISTS ix_rule_events_pid ON rule_events(pid, started DESC);")
    # 4.0.532 — when the thing itself began: "stopped > 10 min" first matches 10 min after the stop began
    _x("ALTER TABLE rule_events ADD COLUMN IF NOT EXISTS since TIMESTAMPTZ;")
    _x("CREATE TABLE IF NOT EXISTS notify_sent (item TEXT NOT NULL, key TEXT NOT NULL, ts TIMESTAMPTZ NOT NULL, "
       "PRIMARY KEY (item, key));")
    _ready = True


# ---------------------------------------------------------------- configuration
def pid_of(p: Dict[str, Any]) -> str:
    from services.line_metrics import stable_id
    return stable_id(p)


def _svc() -> Dict[str, Any]:
    import config as _cfg
    return _cfg.load_service_config() or {}


def _legacy_channel(svc) -> Dict[str, Any]:
    ch = ((svc.get("notifications") or {}).get("channels") or {}).get("telegram") or {}
    return {"id": "default", "name": "Default", "kind": "bale" if "bale" in str(ch.get("base_url") or "") else "telegram",
            "base_url": ch.get("base_url") or "", "bot_token": ch.get("bot_token") or "",
            "chat_id": str(ch.get("default_chat_id") or ""), "enabled": bool(ch.get("enabled")), "builtin": True}


def site_lang(cfg: Optional[Dict[str, Any]] = None) -> str:
    """The page language (selector on top); messages exist in Persian and English only."""
    if cfg is None:
        svc = _svc()
        cfg = svc.get("notify") if isinstance(svc.get("notify"), dict) else {}
    return "fa" if cfg.get("lang") == "fa" else "en"


def set_lang(lang: Any) -> str:
    import config as _cfg
    v = "fa" if str(lang or "") == "fa" else "en"

    def _fn(svc):
        n = svc.get("notify") if isinstance(svc.get("notify"), dict) else {}
        svc["notify"] = dict(n, lang=v)
    _cfg.mutate_service_config(_fn)
    return v


def settings() -> Dict[str, int]:
    """The report settings, each with its default when not set."""
    try:
        n = _svc().get("notify")
        raw = n.get("settings") if isinstance(n, dict) and isinstance(n.get("settings"), dict) else {}
    except Exception:
        raw = {}
    return {k: _int(raw.get(k), lo, hi, d) for k, (d, lo, hi) in SETTINGS.items()}


def save_settings(data: Dict[str, Any]) -> Dict[str, Any]:
    """Save the report settings (a missing key keeps its value); tz_offset_minutes = the time zone."""
    import config as _cfg
    if not isinstance(data, dict):
        raise ValueError("bad request")
    cur = settings()
    for k, (d, lo, hi) in SETTINGS.items():
        if k in data and data[k] not in (None, ""):
            try:
                v = int(float(data[k]))
            except (TypeError, ValueError):
                raise ValueError(f"{k}: not a number")
            if not lo <= v <= hi:
                raise ValueError(f"{k}: between {lo} and {hi}")
            cur[k] = v

    def _fn(svc):
        n = svc.get("notify") if isinstance(svc.get("notify"), dict) else {}
        svc["notify"] = dict(n, settings=cur)
    _cfg.mutate_service_config(_fn)
    if data.get("tz_offset_minutes") not in (None, ""):
        from services import watcher_metrics as wm
        wm.set_shift_config(wm.get_shift_config()["shift_times"], data["tz_offset_minutes"])
    return public_settings()


def public_settings() -> Dict[str, Any]:
    from services.watcher_metrics import get_shift_config, _DEFAULT_TZ_OFFSET_MIN
    return {"settings": settings(), "defaults": {k: v[0] for k, v in SETTINGS.items()},
            "limits": {k: [v[1], v[2]] for k, v in SETTINGS.items()},
            "tz_offset_minutes": get_shift_config()["tz_offset_minutes"], "tz_default": _DEFAULT_TZ_OFFSET_MIN}


def get_config() -> Dict[str, Any]:
    svc = _svc()
    cfg = svc.get("notify") if isinstance(svc.get("notify"), dict) else {}
    lang = site_lang(cfg)
    return {"lang": lang, "items": [dict(i, lang=lang) for i in cfg.get("items") or [] if isinstance(i, dict) and i.get("when") in WHEN],
            "channels": [_legacy_channel(svc)] + [c for c in cfg.get("channels") or [] if isinstance(c, dict)]}


def token_of(ch: Dict[str, Any], default: Dict[str, Any]) -> str:
    """4.0.493 — one bot for all channels: a channel with no token of its own uses the default
    bot, but only at the same address (the token never goes to another host)."""
    if ch.get("bot_token"):
        return ch["bot_token"]
    same = str(ch.get("base_url") or "").rstrip("/") == str(default.get("base_url") or "").rstrip("/")
    return (default.get("bot_token") or "") if same else ""


def public_config() -> Dict[str, Any]:
    c = get_config()
    d = c["channels"][0]
    c["channels"] = [dict({k: v for k, v in ch.items() if k != "bot_token"}, has_token=bool(token_of(ch, d)),
                          own_token=bool(ch.get("bot_token"))) for ch in c["channels"]]
    return c


def _int(v, lo, hi, d):
    try:
        return max(lo, min(hi, int(float(v))))
    except (TypeError, ValueError, OverflowError):
        return d


def _flt(v, lo, hi, d):
    try:
        f = float(v)
        return max(lo, min(hi, f)) if f == f else d
    except (TypeError, ValueError):
        return d


def _hm(v, what) -> str:
    from services.watcher_metrics import _parse_hhmm
    s = str(v or "").strip()
    if not s:
        return ""
    t = _parse_hhmm(s)
    if not t:
        raise ValueError(f"{what}: not a time (HH:MM)")
    return t


def clean_item(i: Any, channel_ids) -> Dict[str, Any]:
    if not isinstance(i, dict):
        raise ValueError("a notification must be an object")
    w, nm = i.get("when"), str(i.get("name") or "").strip()[:120]
    if not nm:
        raise ValueError("give the notification a name")
    if w not in WHEN:
        raise ValueError(f"{nm}: choose when to send it")

    def strs(k):
        return [str(x) for x in i[k] if str(x).strip()][:200] if isinstance(i.get(k), list) else []
    out = {"id": str(i.get("id") or "n_" + uuid.uuid4().hex[:10])[:40], "name": nm, "enabled": i.get("enabled") is True, "when": w,
           "channels": [c for c in strs("channels") if c in channel_ids], "lang": site_lang(),
           "text": str(i.get("text") or "")[:2000], "cooldown_min": _int(i.get("cooldown_min"), 0, 10080, 0),
           "quiet_from": _hm(i.get("quiet_from"), nm), "quiet_to": _hm(i.get("quiet_to"), nm)}
    if out["enabled"] and not out["channels"]:
        raise ValueError(f"{nm}: choose at least one channel")
    if bool(out["quiet_from"]) != bool(out["quiet_to"]):
        raise ValueError(f"{nm}: quiet hours need a start and an end")
    from services.report_templates import TEMPLATES
    out["template"] = i.get("template") if i.get("template") in TEMPLATES else "full"     # 4.0.498
    out["images"] = _int(i.get("images"), 0, settings()["max_pictures"], 1 if w == "shift_end" else 0)
    out["targets"] = strs("targets")
    if w == "every_hours":
        out["hours"] = _int(i.get("hours"), 1, 12, 2)
    if w == "daily":
        out["time"] = _hm(i.get("time"), nm) or "07:15"
    return out


def clean_notify(n: Any, where: str) -> Optional[Dict[str, Any]]:
    """The notification part of a procedure (ValueError = refuse the save)."""
    if n in (None, "", {}):
        return None
    if not isinstance(n, dict):
        raise ValueError(f"{where}: 'notify' must be an object")
    ids = {c["id"] for c in get_config()["channels"]}
    lst = lambda k: n[k] if isinstance(n.get(k), list) else []
    out = {"on": n.get("on") is True, "channels": [str(c) for c in lst("channels") if str(c) in ids],
           "images": _int(n.get("images"), 0, settings()["max_pictures"], 0), "image_cams": [int(c) for c in lst("image_cams") if str(c).isdigit()][:MAX_IMAGES],
           "after": _int(n.get("after"), 1, 1000, 1), "cooldown_min": _int(n.get("cooldown_min"), 0, 10080, 0),
           "on_end": n.get("on_end") is True, "lang": site_lang(), "text": str(n.get("text") or "")[:2000],
           "quiet_from": _hm(n.get("quiet_from"), where), "quiet_to": _hm(n.get("quiet_to"), where),
           # 4.0.519 — the objects a close-shipment rule's shipment report shows (empty = all but the Parent ones)
           "report_classes": [str(c)[:120] for c in lst("report_classes") if str(c).strip()][:200]}
    if out["on"] and not out["channels"]:
        raise ValueError(f"{where}: choose a channel for the notification")
    if bool(out["quiet_from"]) != bool(out["quiet_to"]):
        raise ValueError(f"{where}: quiet hours need a start and an end")
    return out


def rule_items(procedures) -> List[Dict[str, Any]]:
    """What the enabled rules want sent."""
    from services.line_metrics import with_ids
    out, lang = [], site_lang()
    for p in with_ids(procedures):
        n = p.get("notify")
        if not p.get("enabled") or not isinstance(n, dict) or not n.get("on"):
            continue
        if str(p.get("action") or "").strip().lower() == "shipment_close":
            continue                    # 4.0.517 — its message is the shipment report (services/shipment_report.py)
        base = dict(n, lang=lang, id="r:" + p["id"], name=str(p.get("name") or ""), procedures=[p["id"]], enabled=True)
        out.append(dict(base, when="rule"))
        if n.get("on_end"):
            out.append(dict(base, when="rule_end"))
    return out


def clean_channel(c: Any, old: Dict[str, Dict]) -> Dict[str, Any]:
    if not isinstance(c, dict):
        raise ValueError("a channel must be an object")
    cid, nm = str(c.get("id") or "c_" + uuid.uuid4().hex[:10])[:40], str(c.get("name") or "").strip()[:80]
    if not nm:
        raise ValueError("give the channel a name")
    kind = "telegram" if c.get("kind") == "telegram" else "bale"
    url = str(c.get("base_url") or "").strip() or ("https://tapi.bale.ai" if kind == "bale" else "https://api.telegram.org")
    if not re.match(r"^https?://", url):
        raise ValueError(f"{nm}: the address must start with http:// or https://")
    prev, tok = old.get(cid) or {}, str(c.get("bot_token") or "").strip()
    if not tok and prev.get("base_url") == url:     # a new host must not inherit the token
        tok = prev.get("bot_token") or ""
    return {"id": cid, "name": nm, "kind": kind, "base_url": url, "bot_token": tok,
            "chat_id": str(c.get("chat_id") or "").strip()[:80], "enabled": c.get("enabled") is not False}


def _default_update(c: Dict[str, Any], old: Dict[str, Any]) -> Dict[str, Any]:
    """4.0.504 — the Default channel, edited in the Channels table; stored where it always was
    (service_config["notifications"]["channels"]["telegram"]) so nothing else changes."""
    kind = "telegram" if c.get("kind") == "telegram" else "bale"
    url = str(c.get("base_url") or "").strip() or ("https://tapi.bale.ai" if kind == "bale" else "https://api.telegram.org")
    if not re.match(r"^https?://", url):
        raise ValueError("Default: the address must start with http:// or https://")
    tok = str(c.get("bot_token") or "").strip()
    if not tok and str(old.get("base_url") or "").strip() == url:   # a new host must not inherit the token
        tok = old.get("bot_token") or ""
    return {"base_url": url, "bot_token": tok, "default_chat_id": str(c.get("chat_id") or "").strip()[:80],
            "enabled": c.get("enabled") is not False}


def save_config(data: Dict[str, Any]) -> Dict[str, Any]:
    import config as _cfg
    if not isinstance(data, dict):
        raise ValueError("bad request")
    cur = get_config()
    old = {c["id"]: c for c in cur["channels"]}
    dflt = None
    if isinstance(data.get("channels"), list):
        d = [c for c in data["channels"] if isinstance(c, dict) and c.get("id") == "default"]
        if d:
            dflt = _default_update(d[0], old.get("default") or {})
    chans = [c for c in cur["channels"] if not c.get("builtin")]
    if "channels" in data:
        if not isinstance(data["channels"], list) or len(data["channels"]) > MAX_CHANNELS:
            raise ValueError(f"at most {MAX_CHANNELS} channels")
        chans = [clean_channel(c, old) for c in data["channels"] if isinstance(c, dict) and c.get("id") != "default"]
    ids = {"default"} | {c["id"] for c in chans}
    raw = data["items"] if "items" in data else cur["items"]
    if not isinstance(raw, list) or len(raw) > MAX_ITEMS:
        raise ValueError(f"at most {MAX_ITEMS} notifications")
    items = [clean_item(i, ids) for i in raw]
    if len({i["id"] for i in items}) != len(items):
        raise ValueError("two notifications have the same id")

    def _fn(svc):
        if dflt is not None:
            nt = dict(svc.get("notifications") or {})
            chs = dict(nt.get("channels") or {})
            chs["telegram"] = dict(chs.get("telegram") or {}, **dflt)
            nt["channels"] = chs
            svc["notifications"] = nt
        old = svc.get("notify") if isinstance(svc.get("notify"), dict) else {}
        svc["notify"] = dict(old, items=[{k: v for k, v in i.items() if k != "lang"} for i in items],
                             channels=chans, lang=cur["lang"])
    _cfg.mutate_service_config(_fn)
    return public_config()


# ---------------------------------------------------------------- rule events
def record_match(p: Dict[str, Any], t: datetime, reason: str, score: float, images: List[str],
                 gap_s: Optional[float] = None, last: Optional[datetime] = None, n: int = 1,
                 since: Optional[datetime] = None) -> None:
    """A run of `n` matches from t to last: continue the rule's open event or start a new one."""
    _schema()
    gap_s = settings()["event_end_min"] * 60 if gap_s is None else gap_s
    last = last or t
    pid = pid_of(p)
    r = _x("SELECT id, last, score, images FROM rule_events WHERE pid=%s AND ended IS NULL ORDER BY started DESC LIMIT 1", (pid,), "one")
    if r and (t - r[1]).total_seconds() <= gap_s:
        have, better = r[3] or [], score > float(r[2] or 0)
        imgs = (images + [x for x in have if x not in images]) if better else (have + [x for x in images if x not in have])
        _x("UPDATE rule_events SET last=GREATEST(last,%s), matches=matches+%s, score=%s, images=%s, "
           "reason=CASE WHEN %s THEN %s ELSE reason END WHERE id=%s",
           (last, n, max(score, float(r[2] or 0)), json.dumps(imgs[:12]), better, reason[:1500], r[0]))
        return
    if r:
        _x("UPDATE rule_events SET ended=last WHERE id=%s", (r[0],))
    _x("INSERT INTO rule_events (pid, name, reason, started, last, score, images, matches, since) "
       "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
       (pid, str(p.get("name") or ""), reason[:1500], t, last, score, json.dumps(images[:12]), n, since))


_SPAN = ("stop_min", "silent_min", "off_min")


def _since(rules, now: datetime) -> Optional[datetime]:
    """A rule on "minutes stopped / silent / off" holds only after that many minutes: the stop began earlier."""
    from services import line_metrics as lm
    m = [lm.current(r) for r in rules if r.get("metric") in _SPAN and r.get("op") == "greater"]
    m = [v for v in m if v is not None and 0 < v < 2880]
    return now - timedelta(minutes=max(m)) if m else None


def close_events(now: datetime, seen_until: Optional[datetime]) -> None:
    """Camera rules end when the frames looked at have gone past the gap."""
    _schema()
    if seen_until is not None:
        _x("UPDATE rule_events SET ended=last WHERE ended IS NULL AND left(pid, 2) <> 'm:' AND last < %s",
           (seen_until - timedelta(minutes=settings()["event_end_min"]),))
    _x("DELETE FROM rule_events WHERE started < %s", (now - timedelta(days=KEEP_DAYS),))
    _x("DELETE FROM notify_sent WHERE ts < %s", (now - timedelta(days=KEEP_DAYS),))


_BOOT = time.time()


def _warming(rules) -> bool:
    """4.0.537 — after a restart "minutes off / stopped / silent" count again from 0, so a rule on
    them is false for its first N minutes although nothing came back: do not end its event then
    (the 09:00-12:28 "camera off is over" at shoga was only an MVE restart)."""
    lim = [float(r.get("value") or 0) for r in rules if r.get("metric") in _SPAN and r.get("op") == "greater"]
    return bool(lim) and time.time() - _BOOT < (max(lim) + 3) * 60


def _targets(reason: str) -> List[str]:
    """The names in a line / watcher / camera rule's reason: «cam A: Off 11 min > 10 min, cam B: …»."""
    return [n.strip() for n in re.findall(r"(?:^|, )([^:,]+): ", reason or "") if n.strip()]


def metric_pass(procedures, now: datetime) -> None:
    """Rules made of line / watcher values only: there is no frame to wait for."""
    from services import line_metrics as lm
    from services.detection import evaluate_eject_from_detections
    _schema()
    live, unknown = set(), set()
    for p in procedures or []:
        rules = p.get("rules") or []
        if not p.get("enabled") or not rules or not all(lm.is_metric(r) for r in rules):
            continue
        pid = "m:" + pid_of(p)
        hit, why = evaluate_eject_from_detections([{"name": "", "confidence": 0}], [dict(p, cameras=[])], include_notify=True)
        if not hit:
            if any(lm.current(r) is None for r in rules) or _warming(rules):
                unknown.add(pid)
            continue
        live.add(pid)
        reason = why[0].split(": ", 1)[-1] if why else ""
        # 4.0.537 — score = how many targets matched, so the event keeps the longest list (which cameras)
        record_match({"id": pid, "name": p.get("name")}, now, reason, float(len(_targets(reason)) or 1), [], 1e9,
                     since=_since(rules, now))
    for eid, pid in _x("SELECT id, pid FROM rule_events WHERE ended IS NULL AND left(pid, 2) = 'm:'", fetch="all") or []:
        if pid not in live and pid not in unknown:
            _x("UPDATE rule_events SET ended=%s WHERE id=%s", (now, eid))


# ---------------------------------------------------------------- sending
def _local(t: datetime) -> datetime:
    from services.watcher_metrics import get_shift_config
    return t.astimezone(timezone.utc) + timedelta(minutes=get_shift_config()["tz_offset_minutes"])


def is_quiet(item: Dict[str, Any], now: datetime) -> bool:
    a, b = item.get("quiet_from"), item.get("quiet_to")
    if not a or not b or a == b:
        return False
    h = _local(now).strftime("%H:%M")
    return a <= h < b if a < b else (h >= a or h < b)


def fill(text: str, vals: Dict[str, Any]) -> str:
    """{name} → value; an unknown {word} stays as typed (never an exception)."""
    return re.sub(r"\{(\w+)\}", lambda m: str(vals.get(m.group(1), m.group(0))), text)


def _to_channel(ch: Dict[str, Any], text: str, photos: List[Tuple[bytes, str, str]]) -> Tuple[bool, Optional[str]]:
    from services.messaging import log_notification, send_photo, send_text
    to = dict(token=ch.get("bot_token") or "", chat_id=str(ch.get("chat_id") or ""), base_url=ch.get("base_url") or "")
    pm = "HTML" if "<pre>" in text else None
    rest = list(photos)
    if rest and not rest[0][2] and len(text) <= 900:
        ok, info = send_photo(photo=rest[0][0], filename=rest[0][1], caption=text, parse_mode=pm, **to)
        if not ok:
            # 4.0.520 — say why (it was silent), and try the picture once more before giving it up
            logger.warning("notification picture refused (%s), trying again: %s", ch.get("name"), info.get("error"))
            time.sleep(3)
            ok, info = send_photo(photo=rest[0][0], filename=rest[0][1], caption=text, parse_mode=pm, **to)
        rest = rest[1:]
        if not ok:                                         # a picture must never cost the message
            logger.warning("notification picture refused again, sending the text only: %s", info.get("error"))
            ok, info = send_text(text=text, parse_mode=pm, **to)
    else:
        ok, info = send_text(text=text, parse_mode=pm, **to)
    err = None if ok else str(info.get("error"))[:300]
    if ok:
        for b, fn, cap in rest:
            good, i2 = send_photo(photo=b, filename=fn, caption=cap, **to)
            if not good:
                logger.warning("notification picture not sent: %s", i2.get("error"))
    log_notification(channel=ch.get("kind") or "telegram", chat_id=to["chat_id"], kind="notify", caption=text[:200],
                     status="ok" if ok else "error", error=err, schedule_name=str(ch.get("name") or ""))
    return ok, err


def deliver(item: Dict[str, Any], text: str, photos=None, now: Optional[datetime] = None, limit: bool = True,
            force: bool = False) -> Tuple[bool, str]:
    """Send to every channel of the item. True when at least one took it."""
    now = now or datetime.now(timezone.utc)
    chans = {c["id"]: c for c in get_config()["channels"]}
    got, err = False, "no channel is on and complete (token + chat id)"
    for cid in item.get("channels") or []:
        ch = chans.get(cid)
        if not ch or not (ch.get("enabled") or force):
            continue
        ch = dict(ch, bot_token=token_of(ch, chans["default"]))
        if not ch["bot_token"] or not ch.get("chat_id"):
            continue
        h: List[float] = []
        if limit:
            h = [t for t in (lr._get("rate:" + cid) or {}).get("t") or [] if t > now.timestamp() - 3600]
            if len(h) >= settings()["max_per_hour"]:
                err = "too many messages this hour"
                continue
        ok, e = _to_channel(ch, text, photos or [])
        if ok and limit:
            lr._set("rate:" + cid, {"t": h + [now.timestamp()]})
        got = got or ok
        if not ok:
            err = e or "not sent"
    return got, "" if got else err


def _once(item_id: str, key: str) -> bool:
    return _x("SELECT 1 FROM notify_sent WHERE item=%s AND key=%s", (item_id, key), "one") is not None


def _mark(item_id: str, key: str, now: datetime) -> None:
    _x("INSERT INTO notify_sent (item, key, ts) VALUES (%s,%s,%s) ON CONFLICT DO NOTHING", (item_id, key, now))


def _cooling(item: Dict[str, Any], what: str, now: datetime) -> bool:
    cd = int(item.get("cooldown_min") or 0)
    return cd > 0 and now.timestamp() - (lr._get(f"cd:{item['id']}:{what}") or {}).get("t", 0) < cd * 60


def _cooled(item: Dict[str, Any], what: str, now: datetime) -> None:
    lr._set(f"cd:{item['id']}:{what}", {"t": now.timestamp()})


def _photos(paths: List[str], n: int) -> List[Tuple[bytes, str, str]]:
    from services import shift_report as sr
    out: List[Tuple[bytes, str, str]] = []
    for p in paths:
        if len(out) >= n:
            break
        b = sr.photo_bytes(p)
        if b:
            out.append((b, "frame.jpg", ""))
    return out


def _cam_of(path: str) -> int:
    m = re.search(r"_(\d+)\.jpg$", path or "")
    return int(m.group(1)) if m else -1


def latest_frames(cams: List[int], t: datetime) -> List[str]:
    """The stored frame of each camera nearest to t (line rules have no picture of their own)."""
    out = []
    for c in cams[:settings()["max_pictures"]]:
        r = _x("SELECT image_path FROM inference_results WHERE time BETWEEN %s AND %s AND image_path LIKE %s "
               "ORDER BY time DESC LIMIT 1", (t - timedelta(minutes=10), t + timedelta(minutes=2), f"%\\_{int(c)}.jpg"), "one")
        if r and r[0]:
            out.append(r[0])
    return out


def rule_images(item: Dict[str, Any], imgs: List[str], t: datetime) -> List[Tuple[bytes, str, str]]:
    n = int(item.get("images") or 0)
    if n <= 0:
        return []
    cams, paths = item.get("image_cams") or [], list(imgs or [])
    if cams:
        mine = [p for p in paths if _cam_of(p) in cams]
        have = {_cam_of(p) for p in mine}
        paths = mine + latest_frames([c for c in cams if c not in have], t)
    return _photos(paths, n)


def rule_text(item: Dict[str, Any], ev: Dict[str, Any]) -> str:
    fa = item.get("lang") != "en"
    end = ev.get("ended") or ev["last"]
    from services.report_text import fa_reason, _rtl_lines
    reason = ev["reason"] or ""
    # 4.0.532 — "over" counts from when the stop began, not from when the alert fired
    began = ev["started"] if item["when"] == "rule" else (ev.get("since") or ev["started"])
    vals = {"name": lr.ltr(ev["name"]), "reason": fa_reason(reason) if fa else lr.ltr(reason),
            "time": f"{_local(began):%H:%M}",
            "end": f"{_local(end):%H:%M}", "count": ev.get("matches", 1),
            "minutes": f"{max(0, (end - began).total_seconds() / 60):.0f}",
            # 4.0.537 — which cameras / watchers, for the "over" message of a line or camera rule
            "targets": ("، " if fa else ", ").join(lr.ltr(n) for n in _targets(reason)) or "—"}
    if item.get("text"):
        s = fill(item["text"], vals)
    elif item["when"] == "rule":
        s = fill(_raw("rule_msg", fa), vals)
    elif str(ev.get("pid") or "").startswith("m:"):
        s = fill(_raw("rule_end_span", fa), vals)        # line / watcher rule: "3 times" was just 3 checks
    else:
        s = fill(_raw("rule_end", fa), vals)
    # 4.0.523 — the alert started with a Latin name, so Bale laid the whole message out left to right
    return _rtl_lines(s) if fa else s


_EV = "id, pid, name, reason, started, last, ended, matches, images, since"


def _event(r) -> Dict[str, Any]:
    return dict(zip([c.strip() for c in _EV.split(",")], r))


def _pids(item) -> List[str]:
    return list(item["procedures"]) + ["m:" + p for p in item["procedures"]]


def do_rule(item: Dict[str, Any], now: datetime) -> None:
    start = item["when"] == "rule"
    col = "last" if start else "ended"
    for r in _x(f"SELECT {_EV} FROM rule_events WHERE pid = ANY(%s) AND {col} IS NOT NULL AND {col} > %s "
                "AND (matches >= %s OR left(pid, 2) = 'm:') ORDER BY started",
                (_pids(item), now - timedelta(minutes=settings()["late_event_min"]), int(item.get("after") or 1)), "all") or []:
        ev = _event(r)
        key = f"{item['when']}:{ev['id']}"
        if _once(item["id"], key):
            continue
        if not start:                                   # "over" only for what was announced
            if _once(item["id"], f"rule:{ev['id']}") and not _once(item["id"], f"skip:{ev['id']}") and \
                    deliver(item, rule_text(item, ev), None, now)[0]:
                _mark(item["id"], key, now)
            continue
        if _cooling(item, ev["pid"], now):              # a rule that keeps coming and going
            _mark(item["id"], key, now)
            _mark(item["id"], f"skip:{ev['id']}", now)
            continue
        if deliver(item, rule_text(item, ev), rule_images(item, ev["images"] or [], ev["last"]), now)[0]:
            _mark(item["id"], key, now)
            _cooled(item, ev["pid"], now)


def _bounds(hours: int, now: datetime) -> Tuple[datetime, datetime]:
    """The last whole period of `hours` hours, counted from local midnight."""
    loc = _local(now)
    off = loc.replace(tzinfo=None) - now.astimezone(timezone.utc).replace(tzinfo=None)
    end = loc.replace(minute=0, second=0, microsecond=0, tzinfo=None) - timedelta(hours=loc.hour % hours)
    e = (end - off).replace(tzinfo=timezone.utc)
    return e - timedelta(hours=hours), e


def _pct(curr: float, prev: float, color: bool) -> Optional[str]:
    """Change against the previous period; a change that rounds to 0 % is green (steady is good)."""
    if prev <= 0:
        return None
    d = (curr - prev) / prev * 100
    if round(abs(d)) == 0:
        return "🟢 0%" if color else "0%"
    return f"{trend(d > 0)} {abs(d):.0f}%" if color else f"{'▲' if d > 0 else '▼'}{abs(d):.0f}%"


def _cam_classify(name: str):
    """(line_str, type_key) where type_key ∈ {is, wave_n, wave_s, park_n, park_s}."""
    m = re.search(r'-(\d+)$', name)
    line = m.group(1) if m else None
    if not line:
        return None, None
    if re.search(r'آی', name):
        return line, 'is'
    if re.search(r'شمالی', name) and re.search(r'لهر', name):
        return line, 'wave_n'
    if re.search(r'جنوبی', name) and re.search(r'لهر', name):
        return line, 'wave_s'
    if re.search(r'شمالی', name) and re.search(r'پارکینگ', name):
        return line, 'park_n'
    if re.search(r'جنوبی', name) and re.search(r'پارکینگ', name):
        return line, 'park_s'
    return line, None


def _camera_count_lines(a: datetime, b: datetime, fa: bool) -> List[str]:
    """4.0.531 — one line per production line: each camera type with its change vs the last period."""
    try:
        rows = lr.camera_counts(a, b)
    except Exception as e:
        logger.warning("report: camera counts skipped: %s", e)
        return []
    keys = ['is', 'wave_n', 'wave_s', 'park_n', 'park_s']
    label = dict(zip(keys, ("آی‌اس", "لهر شمال", "لهر جنوب", "پارکینگ شمال", "پارکینگ جنوب") if fa else
                     ("IS", "Wave N", "Wave S", "Park N", "Park S")))
    matrix: dict = {}
    for _cid, name, curr, prev in rows or []:
        line, t = _cam_classify(name)
        if line and t:
            matrix.setdefault(line, {})[t] = (curr, prev)
    out = []
    for line in sorted(matrix):
        cells = [f"{label[t]} {_pct(*matrix[line][t], color=False) or ('جدید' if fa else 'new')}" for t in keys if t in matrix[line]]
        out.append(tx("cam_row", fa, name=lr.ltr(f"خط-{line}" if fa else f"Line {line}"), cells=" | ".join(cells)))
    return [tx("cam_counts_head", fa)] + out + [""] if out else []


def _num(s: str) -> tuple:
    """Natural order: «خط-2» before «خط-11»."""
    return tuple(int(x) if x.isdigit() else x for x in re.split(r"(\d+)", s or ""))


def _by_line(ws: List[tuple]) -> List[tuple]:
    """4.0.535 — stations by line, and inside a line in flow order (the one that feeds first)."""
    from services import watcher_metrics as wm
    try:
        _name, nxt, _f, groups, txt = wm._line_graph()
    except Exception as e:
        logger.warning("report: station order skipped: %s", e)
        return list(ws)
    line_of = {}
    for term, mem in groups.items():
        ln = wm._line_name_of(term, mem, txt) or term
        for r in mem:
            line_of[r] = ln

    def to_end(r: str) -> int:
        n, seen = 0, set()
        while r in nxt and r not in seen:
            seen.add(r)
            r, n = nxt[r], n + 1
        return n
    return sorted(ws, key=lambda w: (line_of.get(w[0]) is None, _num(line_of.get(w[0]) or ""), -to_end(w[0]), _num(w[1])))


def _offline_lines(a: datetime, b: datetime, fa: bool, watchers: List[str]) -> List[str]:
    """4.0.539 — «تجهیزات بدون اتصال»: watchers still silent at the end, then cameras without pictures."""
    try:
        rows = lr.camera_lost(a, b)
    except Exception as e:
        logger.warning("report: camera connection check skipped: %s", e)
        rows = []
    out = watchers + [tx("cam_lost_line", fa, name=lr.ltr(nm), minutes=f"{m:.0f}") for _c, nm, m in rows]
    return [tx("cam_lost_head", fa)] + out + [""] if out else []


def period_text(a: datetime, b: datetime, lang: str, title: Tuple[str, str], targets: Optional[List[str]] = None,
                with_rules: bool = False) -> Optional[str]:
    from services.watcher_metrics import _jalali
    fa = lang != "en"
    la, lb = _local(a), _local(b)
    day = _jalali(la.year, la.month, la.day) if fa else f"{la:%Y-%m-%d}"
    out = [title[0] if fa else title[1], tx("date_line", fa, day=day, **{"from": f"{la:%H:%M}", "to": f"{lb:%H:%M}"}), ""]
    st_lines, lost_lines, some = [], [], False
    seen = {r[0] for r in _x("SELECT DISTINCT register_id FROM watcher_metrics WHERE ts >= %s AND ts < %s",
                             (b - timedelta(hours=24), b), "all") or []}
    for reg, nm in _by_line(lr.watchers()):
        if (targets and reg not in targets) or reg not in seen:
            continue
        ok, ng = lr.totals(reg, a, b)
        st = lr.stops(reg, a, b)
        if ok + ng <= 0 and not st:
            st_lines.append(tx("stn_none", fa, name=lr.ltr(nm)))
            continue
        some = some or ok + ng > 0
        p_ok, _n = lr.totals(reg, a - (b - a), a)
        # 4.0.535 — a stop (heard, counting 0) costs units; a lost connection (nothing heard) is
        # shown on its own and costs nothing: it says nothing about the line
        m = sum((t - f).total_seconds() for f, t, z in st if z) / 60
        g = sum((t - f).total_seconds() for f, t, z in st if not z) / 60
        # 4.0.537 — a watcher keeps its counts while offline and sends them when it is back, so a
        # gap that ended is not reported; only a connection still lost at the end of the period is
        g_now = sum((t - f).total_seconds() for f, t, z in st if not z and t >= b) / 60
        # 4.0.536 — speed back on the station line (lost in the 4.0.529 table): units a minute while
        # it ran, the same speed the loss below is counted with
        run = (b - a).total_seconds() / 60 - m - g
        speed = (ok + ng) / run if run >= 1 else 0.0
        st_lines.append(tx("stn_line", fa, name=lr.ltr(nm), good=f"{ok:,.0f}", bad=f"{ng:,.0f}",
                           waste=lr.waste(ok, ng), speed=f"{speed:,.0f}",
                           change=_pct(ok, p_ok, color=True) or "—"))
        if m >= 1:
            # 4.0.534 — loss at the station's running speed (the period's average counted the stop itself)
            sp = lr.run_speed(reg, a, b, m + g)
            st_lines.append(tx("stn_stop", fa, minutes=f"{m:.0f}", loss=f"{m * sp:,.0f}" if sp else "?"))
        if g_now >= 1:                                  # 4.0.539 — listed under «تجهیزات بدون اتصال»
            lost_lines.append(tx("ev_lost", fa, name=lr.ltr(nm), minutes=f"{g_now:.0f}"))
    if st_lines:
        out += [tx("stn_head", fa)] + st_lines + [""]
    out += line_oee_lines(a, b, fa)
    out += _camera_count_lines(a, b, fa)
    out += _offline_lines(a, b, fa, lost_lines)
    rows = rule_counts(a, b) if with_rules else []
    if rows:                                                # 4.0.539 — the alert rules only
        out.append(tx("events", fa))
        out += rule_lines(rows, fa)
    return "\n".join(out).strip() if some else None


def line_oee_lines(a: datetime, b: datetime, fa: bool) -> List[str]:
    """4.0.531 — one line per production line (two or more chained stations). OEE is shown only
    when target speed and stop time exist; without them it would just repeat the quality."""
    from services import watcher_metrics as wm
    try:
        res = wm.compute_lines(int(a.timestamp() * 1000), int(b.timestamp() * 1000))
    except Exception as e:
        logger.warning("report: line OEE skipped: %s", e)
        return []
    out = []
    for ln in res.get("lines") or []:
        # 4.0.533 — a stopped line is listed with zeros, not dropped
        if len(ln.get("stations") or []) < 2:
            continue
        q, o = ln.get("quality"), ln.get("oee")
        s = tx("line_row", fa, name=lr.ltr(ln.get("name") or ""), input=f"{float(ln.get('input') or 0):,.0f}",
               output=f"{float(ln.get('output') or 0):,.0f}", quality=f"{q * 100:.0f}%" if q is not None else "—")
        if o is not None and not ln.get("missing"):
            s += tx("line_row_oee", fa, oee=f"{o * 100:.0f}%")
        out.append(s)
    return [tx("line_oee_head", fa)] + out + [""] if out else []


def rule_counts(a: datetime, b: datetime) -> List[tuple]:
    """(rule, how many events, total minutes) that started in the period."""
    _schema()
    return [(r[0], int(r[1]), float(r[2] or 0) / 60) for r in
            _x("SELECT name, COUNT(*), SUM(EXTRACT(epoch FROM COALESCE(ended, last) - COALESCE(since, started))) FROM rule_events "
               "WHERE started >= %s AND started < %s GROUP BY name ORDER BY 2 DESC", (a, b), "all") or []]


def rule_lines(rows: List[tuple], fa: bool, top: Optional[int] = None) -> List[str]:
    top = settings()["max_list"] if top is None else top
    return [tx("event_line", fa, name=lr.ltr(n), count=f"{c:,}") + (tx("event_minutes", fa, minutes=f"{m:.0f}") if m >= 1 else "")
            for n, c, m in rows[:top]]


def do_every(item: Dict[str, Any], now: datetime) -> None:
    h = int(item.get("hours") or 2)
    a, b = _bounds(h, now)
    key = b.strftime("%Y%m%d%H")
    st = settings()                                       # 4.0.503 — wait for late records; give up after the drop time
    if not st["report_wait_min"] * 60 <= (now - b).total_seconds() <= st["report_drop_h"] * 3600 or _once(item["id"], key):
        return
    from services.report_templates import render
    t, pics = render(item, a, b, (tx("title_hours", True, hours=h), tx("title_hours", False, hours=h)))
    if t is None or deliver(item, t, pics, now, limit=False)[0]:
        _mark(item["id"], key, now)


def do_daily(item: Dict[str, Any], now: datetime) -> None:
    loc = _local(now)
    hh, mm = map(int, (item.get("time") or "07:15").split(":"))
    at = loc.replace(hour=hh, minute=mm, second=0, microsecond=0)
    key = loc.strftime("%Y%m%d")
    if not 0 <= (loc - at).total_seconds() <= settings()["report_drop_h"] * 3600 or _once(item["id"], key):
        return
    from services.report_templates import render
    t, pics = render(item, now - timedelta(hours=24), now, (tx("title_daily", True), tx("title_daily", False)))
    if t is None or deliver(item, t, pics, now, limit=False)[0]:
        _mark(item["id"], key, now)


def do_shift(item: Dict[str, Any], now: datetime) -> None:
    from services import watcher_metrics as wm
    wm._ensure_oee_schema()
    for s0, e0 in _x("SELECT DISTINCT shift_start, shift_end FROM watcher_oee_history WHERE final AND shift_end > %s ORDER BY 1",
                     (now - timedelta(hours=settings()["report_drop_h"]),), "all") or []:
        key = s0.strftime("%Y%m%d%H%M")
        if _once(item["id"], key):
            continue
        from services.report_templates import render
        text, pics = render(item, s0, e0, (tx("title_shift", True), tx("title_shift", False)), shift=True)
        if text is None or deliver(item, text, pics, now, limit=False)[0]:
            _mark(item["id"], key, now)


def shift_pictures(start: datetime, end: datetime, n: int, lang: str) -> List[Tuple[bytes, str, str]]:
    from services import shift_report as sr
    from services import watcher_metrics as wm
    fa, out = lang != "en", []
    try:
        png = wm.shift_table(start, end)
        if png:
            out.append((png, "oee.png", tx("oee_table", fa)))
    except Exception as e:
        logger.warning("shift table failed: %s", e)
    try:
        for im in sr.top_images(start, end, n) if n > 0 else []:
            b = sr.photo_bytes(im["path"])
            if b:
                out.append((b, "frame.jpg", picture_caption(im, fa)))
    except Exception as e:
        logger.warning("shift pictures failed: %s", e)
    return out


_DO = {"rule": do_rule, "rule_end": do_rule, "shift_end": do_shift, "every_hours": do_every, "daily": do_daily}


_LIVE_PICS: Dict[str, Any] = {"pids": set()}


def live_picture_rules() -> set:
    """4.0.522 — ids of the rules whose own alert sends a picture the moment they happen;
    the reports do not send those pictures a second time."""
    return set(_LIVE_PICS["pids"])


def picture_caption(im: Dict[str, Any], fa: bool) -> str:
    """4.0.522 — a report picture says when it happened: start – end (or one time)."""
    a, b = _local(im.get("started") or im["ts"]), _local(im["ts"])
    when = f"{a:%H:%M}" if f"{a:%H:%M}" == f"{b:%H:%M}" else (f"{a:%H:%M} تا {b:%H:%M}" if fa else f"{a:%H:%M} – {b:%H:%M}")
    return tx("picture_caption", fa, name=lr.ltr(im["name"]), reason=lr.ltr(im["reason"]), time=when)


def run_once(now: Optional[datetime] = None, procedures=None) -> None:
    _schema()
    now = now or datetime.now(timezone.utc)
    rules = rule_items(procedures)
    _LIVE_PICS["pids"] = {i["procedures"][0] for i in rules
                          if i["when"] == "rule" and i.get("channels") and int(i.get("images") or 0) > 0}
    for item in get_config()["items"] + rules:
        if not item.get("enabled") or not item.get("channels") or item.get("when") not in _DO:
            continue
        if is_quiet(item, now):
            continue
        try:
            _DO[item["when"]](item, now)
        except Exception as e:
            logger.warning("notification '%s' failed: %s", item.get("name"), e)


def preview(item: Dict[str, Any], now: Optional[datetime] = None) -> Tuple[str, List[Tuple[bytes, str, str]]]:
    """What the message would look like now, from real data where there is any."""
    _schema()
    now = now or datetime.now(timezone.utc)
    w, fa = item["when"], item["lang"] != "en"
    nothing = "بدون داده" if fa else "No data"
    if w in ("rule", "rule_end"):
        r = _x(f"SELECT {_EV} FROM rule_events WHERE pid = ANY(%s) ORDER BY started DESC LIMIT 1", (_pids(item),), "one")
        ev = _event(r) if r else {"name": item["name"], "reason": "…", "started": now, "last": now,
                                  "ended": now, "matches": 1, "images": []}
        return rule_text(item, ev), rule_images(item, ev.get("images") or [], ev["last"])
    from services.report_templates import render
    if w == "every_hours":
        h = int(item.get("hours") or 2)
        a, b = _bounds(h, now)
        t, pics = render(item, a, b, (tx("title_hours", True, hours=h), tx("title_hours", False, hours=h)))
        return t or nothing, pics
    if w == "daily":
        t, pics = render(item, now - timedelta(hours=24), now, (tx("title_daily", True), tx("title_daily", False)))
        return t or nothing, pics
    if w == "shift_end":
        from services import watcher_metrics as wm
        wm._ensure_oee_schema()
        r = _x("SELECT shift_start, shift_end FROM watcher_oee_history WHERE final ORDER BY shift_end DESC LIMIT 1", fetch="one")
        if not r:
            return ("هنوز شیفتی تمام نشده است" if fa else "No finished shift yet"), []
        t, pics = render(item, r[0], r[1], (tx("title_shift", True), tx("title_shift", False)), shift=True)
        return t or nothing, pics
    return nothing, []


def frames_pass(procedures, now: datetime) -> None:
    """Check the new stored frames, only while an enabled notification needs them."""
    if not rule_items(procedures) and not any(i.get("enabled") and i.get("when") in ("shift_end", "daily") for i in get_config()["items"]):
        return
    from services import shift_report as sr
    # never used before, or off for long: start near now instead of reading days of frames
    begin = now - (timedelta(hours=14) if sr.collected_until() else timedelta(minutes=20))
    for _ in range(4):                                      # catch up at most 1 h per pass
        u = sr.collected_until()
        if u is not None and (now - u).total_seconds() < sr.LAG_S + 20:
            break
        sr.collect(procedures, begin, now)
        time.sleep(0.5)
    close_events(now, sr.collected_until())


_started = False


def start(app) -> None:
    global _started
    if _started:
        return
    _started = True

    def _loop():
        time.sleep(120)
        while True:
            try:
                procs = (getattr(app.state, "timeline_config", None) or {}).get("procedures") or []
                now = datetime.now(timezone.utc)
                for fn in (lambda: metric_pass(procs, now), lambda: frames_pass(procs, now), lambda: run_once(now, procs)):
                    try:
                        fn()
                    except Exception as e:
                        logger.warning("notifications pass failed: %s", e)
            except Exception as e:
                logger.warning("notifications pass failed: %s", e)
            time.sleep(60)
    threading.Thread(target=_loop, name="notifications", daemon=True).start()
