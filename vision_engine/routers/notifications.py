"""Notifications + AI-usage admin endpoints (3.24.0).

Config shape (lives at service_config.notifications):
{
  "channels": {
    "telegram": {"enabled": false, "bot_token": "", "default_chat_id": "", "base_url": ""}
  },
  "schedules": [
    {
      "name": "End of morning shift",
      "cron": "0 8 * * *",
      "channels": ["telegram"],
      "chat_ids": ["123456789"],        // overrides default if non-empty
      "include_why": true,
      "shipment_filter": "",            // empty = current/most-recent shipment
      "enabled": true,
      "last_run": null,                 // ISO timestamp, populated by scheduler
      "last_status": null               // "ok" | "error" | null
    },
    ...
  ]
}
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from config import load_service_config, mutate_service_config


logger = logging.getLogger(__name__)
router = APIRouter()


def _default_channels() -> Dict[str, Any]:
    # 3.24.4 — single "telegram" channel. The base_url is configurable so the
    # operator can point at any Telegram-compatible bot host without code
    # changes (self-hosted gateway, custom relay, etc.). Default empty
    # base_url means "use the standard Telegram API host".
    return {
        "telegram": {
            "enabled": False, "bot_token": "", "default_chat_id": "",
            "base_url": "",
        },
    }


def _get_config() -> Dict[str, Any]:
    svc = load_service_config() or {}
    cfg = (svc.get("notifications") or {})
    if "channels" not in cfg:
        cfg["channels"] = _default_channels()
    if "schedules" not in cfg or not isinstance(cfg["schedules"], list):
        cfg["schedules"] = []
    return cfg


def _normalized(n) -> Dict[str, Any]:
    cfg = n if isinstance(n, dict) else {}
    if "channels" not in cfg or not isinstance(cfg["channels"], dict):
        cfg["channels"] = _default_channels()
    if "schedules" not in cfg or not isinstance(cfg["schedules"], list):
        cfg["schedules"] = []
    return cfg


def _mask_token(t: Optional[str]) -> str:
    if not t:
        return ""
    if len(t) <= 8:
        return "***"
    return t[:4] + "…" + t[-4:]


@router.get("/api/notifications/config")
def get_notifications_config():
    """Return the notification config with bot tokens MASKED.
    The full token is only visible to scheduled jobs and test-send (server-side)."""
    cfg = _get_config()
    # Drop any unsupported legacy channel keys that may linger from older configs.
    for _legacy in list((cfg.get("channels") or {}).keys()):
        if _legacy != "telegram":
            cfg["channels"].pop(_legacy, None)
    safe = {"channels": {}, "schedules": cfg.get("schedules", [])}
    for ch, val in (cfg.get("channels") or {}).items():
        safe["channels"][ch] = {
            "enabled": bool(val.get("enabled", False)),
            "bot_token_masked": _mask_token(val.get("bot_token", "")),
            "default_chat_id": val.get("default_chat_id", ""),
            "base_url": val.get("base_url", ""),
        }
    return JSONResponse(content=safe)


@router.post("/api/notifications/config")
def post_notifications_config(payload: Dict[str, Any]):
    """Update notification config.

    Payload accepts:
      - {channel: 'telegram', bot_token?, default_chat_id?, base_url?, enabled?}
        — partial update of the channel
      - {schedules: [...]}  — replace the schedule list wholesale
    """
    if "channel" in payload and str(payload["channel"]).lower() != "telegram":
        return JSONResponse(content={"error": "only 'telegram' channel is supported"}, status_code=400)
    out = {"token_cleared": False}

    # 4.0.445 — atomic (mutate_service_config): the read → edit → whole-blob save let the
    # scheduler's tick and this save revert each other.
    def _fn(svc):
        cfg = _normalized(svc.get("notifications"))
        _apply(cfg)
        svc["notifications"] = cfg

    def _apply(cfg):
        if "channel" in payload:
            ch = "telegram"
            entry = cfg["channels"].setdefault(ch, {"enabled": False, "bot_token": "", "default_chat_id": "", "base_url": ""})
            if "bot_token" in payload and payload["bot_token"]:  # only overwrite if non-empty
                entry["bot_token"] = str(payload["bot_token"])
            if "default_chat_id" in payload:
                entry["default_chat_id"] = str(payload["default_chat_id"] or "")
            if "base_url" in payload:
                nb = str(payload["base_url"] or "").strip()
                # 4.0.445 — the bot token is sent to base_url on every message: a new host
                # must not inherit it (anyone able to save settings could point it at a host
                # of theirs and collect the token). Kept only if this save supplies it again.
                if nb != str(entry.get("base_url") or "").strip() and not payload.get("bot_token"):
                    if entry.get("bot_token"):
                        out["token_cleared"] = True
                    entry["bot_token"] = ""
                entry["base_url"] = nb
            if "enabled" in payload:
                entry["enabled"] = bool(payload["enabled"])
        # Strip any unsupported channel keys whenever we save.
        for _legacy in list(cfg["channels"].keys()):
            if _legacy != "telegram":
                cfg["channels"].pop(_legacy, None)
        _apply_schedules(cfg)

    def _apply_schedules(cfg):
        if not ("schedules" in payload and isinstance(payload["schedules"], list)):
            return
        clean = []
        for s in payload["schedules"]:
            if not isinstance(s, dict):
                continue
            # 3.24.4 — schedules don't pick channels anymore (only telegram exists).
            # Strip any incoming legacy values and write the canonical single-channel form.
            tt = str(s.get("trigger_type") or "cron").lower()
            if tt not in ("cron", "shipment_change"):
                tt = "cron"
            clean.append({
                "name": str(s.get("name") or ""),
                "trigger_type": tt,                                # 3.24.6
                "cron": str(s.get("cron") or ""),
                "channels": ["telegram"],
                "chat_ids": [str(x) for x in (s.get("chat_ids") or []) if str(x).strip()],
                "include_why": bool(s.get("include_why", True)),
                "shipment_filter": str(s.get("shipment_filter") or ""),  # glob: "" / "*" / "shoga-*" / exact
                "enabled": bool(s.get("enabled", True)),
                "last_run": s.get("last_run"),
                "last_status": s.get("last_status"),
            })
        cfg["schedules"] = clean

    mutate_service_config(_fn)
    return JSONResponse(content={"success": True, "token_cleared": out["token_cleared"]})


@router.post("/api/notifications/test_send")
def test_send(payload: Dict[str, Any]):
    """Send a tiny test message to the configured chat to validate token+chat_id."""
    cfg = _get_config()
    channel = "telegram"  # 3.24.4 — only one supported channel
    entry = (cfg.get("channels") or {}).get(channel, {})
    token = entry.get("bot_token") or ""
    chat_id = str(payload.get("chat_id") or entry.get("default_chat_id") or "")
    base_url = entry.get("base_url") or ""
    if not token or not chat_id:
        return JSONResponse(content={"error": "bot_token and chat_id are required (save the channel config first)"},
                            status_code=400)

    from services.messaging import send_text, log_notification
    import time as _t
    _t0 = _t.time()
    ok, info = send_text(
        token=token, chat_id=chat_id, base_url=base_url,
        text="[MVE test] ✓ This channel is wired up correctly.",
    )
    log_notification(
        channel=channel, chat_id=chat_id, kind="test",
        caption="[MVE test]", status=("ok" if ok else "error"),
        error=(None if ok else str(info.get("error"))),
        latency_ms=int((_t.time() - _t0) * 1000),
    )
    if ok:
        return JSONResponse(content={"success": True, "info": info})
    return JSONResponse(content={"success": False, "info": info}, status_code=502)


@router.post("/api/notifications/send_now")
async def send_now(payload: Dict[str, Any], request: Request):
    """Manually trigger a shift-report send (skips the cron). Used by the
    'Send now' button in the Notifications panel."""
    import asyncio as _aio
    from services.scheduler import run_one_schedule, _cron_target, _read_current_shipment
    schedule = payload.get("schedule")  # an inline schedule object OR null = a one-shot
    cfg = await _aio.to_thread(_get_config)        # 4.0.454 — DB read off the event loop
    if not schedule:
        # Build a one-shot from the top-level config (telegram is the only channel)
        ch = (cfg.get("channels") or {}).get("telegram", {})
        schedule = {
            "name": "manual",
            "cron": "",
            "channels": ["telegram"],
            "chat_ids": [str(payload.get("chat_id") or ch.get("default_chat_id") or "")],
            "include_why": bool(payload.get("include_why", True)),
            "shipment_filter": str(payload.get("shipment_filter") or ""),
            "enabled": True,
        }
    # 4.0.454 — resolve the shipment like the scheduler does: a blank filter sent the report
    # for "no_shipment" (90 days of unassigned frames) instead of the running shipment.
    schedule = dict(schedule)
    _cur = await _aio.to_thread(_read_current_shipment)
    _target = _cron_target(schedule.get("shipment_filter"), _cur)
    if _target is None:
        return JSONResponse(content={"success": False, "info": {
            "error": f"the running shipment ({_cur or 'none'}) does not match {schedule.get('shipment_filter')!r}"}},
            status_code=400)
    schedule["shipment_filter"] = _target
    ok, info = await run_one_schedule(schedule, cfg, request.app, source="manual")
    return JSONResponse(content={"success": ok, "info": info})


@router.get("/api/notifications/log")
def notifications_log(limit: int = 50):
    """Recent notification audit rows. Powers the log table on the
    Advanced → Notifications panel."""
    from services.messaging import recent_log
    return JSONResponse(content={"items": recent_log(limit)})


# ---------- AI usage admin ----------

@router.get("/api/notifications/items")
def notify_items(request: Request):
    """4.0.492 — the notifications and channels (no tokens), and what they can be built from."""
    from services import line_metrics, notify
    out = notify.public_config()
    try:
        out["watchers"] = line_metrics.targets()["watchers"]
    except Exception:
        out["watchers"] = []
    return out


@router.post("/api/notifications/items")
def notify_items_save(payload: Dict[str, Any]):
    """4.0.492 — {items?: [...], channels?: [...]} replaces that list. A missing / empty bot
    token keeps the saved one (unless the address changed)."""
    from services import notify
    try:
        return notify.save_config(payload)
    except ValueError as e:
        return JSONResponse(content={"error": str(e)}, status_code=400)


@router.get("/api/notifications/settings")
def notify_settings():
    """4.0.501 — the report settings, their defaults and limits, and the time zone."""
    from services import notify
    return notify.public_settings()


@router.post("/api/notifications/settings")
def notify_settings_save(payload: Dict[str, Any]):
    from services import notify
    try:
        return notify.save_settings(payload)
    except ValueError as e:
        return JSONResponse(content={"error": str(e)}, status_code=400)


@router.get("/api/notifications/texts")
def notify_texts():
    """4.0.506 — every fixed text of the reports: its defaults and the operator's own."""
    from services import report_text
    return report_text.public()


@router.post("/api/notifications/texts")
def notify_texts_save(payload: Dict[str, Any]):
    from services import report_text
    try:
        return report_text.save(payload)
    except ValueError as e:
        return JSONResponse(content={"error": str(e)}, status_code=400)


@router.post("/api/notifications/language")
def notify_language(payload: Dict[str, Any]):
    """4.0.497 — the language selector on top of the page: the language of every message."""
    from services import notify
    return {"lang": notify.set_lang(payload.get("lang"))}


@router.post("/api/notifications/items/preview")
def notify_preview(payload: Dict[str, Any]):
    """4.0.492 — {item, send?: bool}: the text (and number of pictures) now; send = to its channels."""
    from services import notify
    try:
        ids = {c["id"] for c in notify.get_config()["channels"]}
        if payload.get("procedure") and str(payload["procedure"].get("action") or "").strip().lower() == "shipment_close":
            # 4.0.517 — a close-shipment rule sends the shipment report: the last finished shipment
            from services import shipment_report
            pr = payload["procedure"]
            n = notify.clean_notify(dict(pr.get("notify") or {}, on=False, channels=(pr.get("notify") or {}).get("channels") or []), "rule") or {}
            fa = notify.site_lang() != "en"
            text, pics = shipment_report.preview(pr, fa)        # 4.0.518 — with the shipment chart
            out = {"text": text, "pictures": len(pics)}
            if payload.get("send") is True:
                if not n.get("channels"):
                    raise ValueError("choose at least one channel")
                out["sent"], out["error"] = notify.deliver(n, ("🧪 نمونه\n" if fa else "🧪 Sample\n") + text, pics, limit=False, force=True)
            return out
        if payload.get("procedure"):                          # 4.0.495 — the notification of a rule
            pr = payload["procedure"]
            n = notify.clean_notify(dict(pr.get("notify") or {}, on=False, channels=(pr.get("notify") or {}).get("channels") or []), "rule") or {}
            item = dict(n, id="preview", name=str(pr.get("name") or ""), when="rule", procedures=[notify.pid_of(pr)])
        else:
            item = notify.clean_item(dict(payload.get("item") or {}, enabled=False), ids)
        text, pics = notify.preview(item)
        out = {"text": text, "pictures": len(pics)}
        if payload.get("send") is True:
            if not item["channels"]:
                raise ValueError("choose at least one channel")
            mark = "🧪 نمونه\n" if item["lang"] != "en" else "🧪 Sample\n"
            out["sent"], out["error"] = notify.deliver(item, mark + text, pics, limit=False, force=True)
        return out
    except ValueError as e:
        return JSONResponse(content={"error": str(e)}, status_code=400)
    except Exception as e:
        logger.warning("notification preview failed: %s", e)
        return JSONResponse(content={"error": str(e)}, status_code=500)


@router.post("/api/notifications/channels/test")
def notify_channel_test(payload: Dict[str, Any]):
    """4.0.492 — send a test line to one saved channel."""
    from services import notify
    ok, err = notify.deliver({"channels": [str(payload.get("id") or "")]}, "[MVE] ✓", None, limit=False, force=True)
    return JSONResponse(content={"success": ok, "error": err or None}, status_code=200 if ok else 502)


@router.get("/api/ai_usage/summary")
def ai_usage_summary(window: str = "30d"):
    """Roll-up of AI usage for the billing dashboard."""
    from services.ai_usage import summary as _sum
    return JSONResponse(content=_sum(window))
