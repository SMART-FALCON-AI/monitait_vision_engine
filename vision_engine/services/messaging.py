"""Telegram bot delivery for shift reports (3.24.0).

The channel is always called "telegram" but accepts a configurable
`base_url` so any Telegram-compatible bot service (self-hosted gateway,
custom relay, …) plugs in by pointing at a different host.
Default `base_url` is `https://api.telegram.org/bot{token}/`.

Usage:
    from services.messaging import send_document

    ok, info = send_document(
        token="...",
        chat_id="123456789",
        file_bytes=pdf_bytes,
        filename="shift_morning_2026-06-11.pdf",
        caption="Morning shift · Score 92.4 / 100 · RELEASE\\nReason: ...",
        base_url="https://api.telegram.org/bot{token}/",  # optional override
    )
    if not ok:
        logger.error(f"send failed: {info.get('error')}")
"""

from __future__ import annotations

import json
import logging
import time
from typing import Optional, Tuple, Dict, Any

import requests

logger = logging.getLogger(__name__)


DEFAULT_BASE_URL = "https://api.telegram.org/bot{token}/"


def _base(token: str, base_url: Optional[str] = None) -> str:
    template = (base_url or "").strip() or DEFAULT_BASE_URL
    if "{token}" not in template:
        # Operator entered a host without the token placeholder — append it.
        sep = "" if template.endswith("/") else "/"
        template = template + sep + "bot{token}/"
    # 4.0.448 — a plain replace: .format() raised KeyError/IndexError on any other brace in
    # an operator-typed base URL (outside every try → 500 on Test, no notification_log row)
    return template.replace("{token}", token or "")


def _scrub_obj(obj, token: str):
    """4.0.448 — an error page that echoes the request path (`/bot<TOKEN>/…`, e.g. a
    self-hosted gateway's 404) went back to the browser in `body` unscrubbed."""
    if not token:
        return obj
    try:
        return json.loads(json.dumps(obj).replace(token, "***"))
    except Exception:
        return {"raw": "(error body withheld)"}


def _scrub(err: Exception, token: str) -> str:
    """4.0.423 — a requests connection error's text contains the URL, i.e.
    `…/bot<TOKEN>/sendMessage`; that text went to the browser (Test button) and into
    the notification log. Never let the bot token out."""
    msg = str(err)
    return msg.replace(token, "***") if token else msg


def send_document(
    *,
    token: str,
    chat_id: str,
    file_bytes: bytes,
    filename: str = "report.pdf",
    caption: Optional[str] = None,
    base_url: Optional[str] = None,
    timeout: int = 60,
    channel: Optional[str] = None,   # back-compat: ignored, kept so old callers don't crash
) -> Tuple[bool, Dict[str, Any]]:
    """Send a single PDF (or any bytes) to a Telegram chat.

    Returns (ok, info_dict). info_dict has either {message_id, chat_id}
    on success or {error, status_code, body} on failure.
    """
    if not token or not chat_id:
        return False, {"error": "token and chat_id are required"}
    url = _base(token, base_url) + "sendDocument"
    data = {"chat_id": str(chat_id)}
    if caption:
        # Telegram caps caption at ~1024 chars; truncate with an ellipsis
        # so we never lose the whole message just because the AI got verbose.
        if len(caption) > 1024:
            caption = caption[:1020] + "…"
        data["caption"] = caption
    files = {"document": (filename, file_bytes, "application/pdf")}
    try:
        r = requests.post(url, data=data, files=files, timeout=timeout)
    except requests.RequestException as e:
        return False, {"error": f"network error: {_scrub(e, token)}"}
    try:
        body = r.json()
    except Exception:
        body = {"raw": r.text[:400]}
    if r.status_code == 200 and isinstance(body, dict) and body.get("ok") is True:
        result = body.get("result") or {}
        return True, {
            "channel": "telegram",
            "message_id": result.get("message_id"),
            "chat_id": result.get("chat", {}).get("id") or chat_id,
            "sent_at": time.time(),
        }
    return False, {
        "channel": "telegram",
        "error": (body.get("description") if isinstance(body, dict) else None)
                 or f"HTTP {r.status_code}",
        "status_code": r.status_code,
        "body": _scrub_obj(body, token),
    }


def send_photo(*, token: str, chat_id: str, photo: bytes, filename: str = "photo.jpg",
               caption: Optional[str] = None, base_url: Optional[str] = None,
               timeout: int = 60) -> Tuple[bool, Dict[str, Any]]:
    """4.0.490 — send one picture."""
    if not token or not chat_id:
        return False, {"error": "token and chat_id are required"}
    data = {"chat_id": str(chat_id)}
    if caption:
        data["caption"] = caption[:1000]
    mime = "image/png" if filename.endswith(".png") else "image/jpeg"
    try:
        r = requests.post(_base(token, base_url) + "sendPhoto", data=data,
                          files={"photo": (filename, photo, mime)}, timeout=timeout)
        body = r.json()
    except requests.RequestException as e:
        return False, {"error": f"network error: {_scrub(e, token)}"}
    except Exception:
        return False, {"error": "unreadable answer"}
    if r.status_code == 200 and isinstance(body, dict) and body.get("ok") is True:
        return True, {"message_id": (body.get("result") or {}).get("message_id")}
    return False, {"error": (body.get("description") if isinstance(body, dict) else None) or f"HTTP {r.status_code}"}


def send_text(
    *,
    token: str,
    chat_id: str,
    text: str,
    base_url: Optional[str] = None,
    timeout: int = 30,
    channel: Optional[str] = None,  # back-compat: ignored
) -> Tuple[bool, Dict[str, Any]]:
    """Send a plain text message — used for quick health-check / test messages."""
    if not token or not chat_id:
        return False, {"error": "token and chat_id are required"}
    url = _base(token, base_url) + "sendMessage"
    # Telegram limits to 4096 chars — truncate to be safe.
    if len(text) > 4000:
        text = text[:3990] + "…"
    try:
        r = requests.post(url, data={"chat_id": str(chat_id), "text": text}, timeout=timeout)
    except requests.RequestException as e:
        return False, {"error": f"network error: {_scrub(e, token)}"}
    try:
        body = r.json()
    except Exception:
        body = {"raw": r.text[:400]}
    if r.status_code == 200 and isinstance(body, dict) and body.get("ok") is True:
        result = body.get("result") or {}
        return True, {
            "channel": "telegram",
            "message_id": result.get("message_id"),
            "chat_id": result.get("chat", {}).get("id") or chat_id,
            "sent_at": time.time(),
        }
    return False, {
        "channel": "telegram",
        "error": (body.get("description") if isinstance(body, dict) else None)
                 or f"HTTP {r.status_code}",
        "status_code": r.status_code,
        "body": _scrub_obj(body, token),
    }


# ---------- Notification log ----------

_schema_ready = False   # 4.0.433 — bootstrap once per process (see below)


def _ensure_log_schema(conn) -> bool:
    # 4.0.433 — CREATE TABLE/INDEX IF NOT EXISTS + COMMIT ran on EVERY notification_log write
    # and read (the churn 4.0.321 removed from config_db). Once per process now.
    global _schema_ready
    if _schema_ready:
        return True
    try:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS notification_log (
                time         TIMESTAMPTZ DEFAULT NOW(),
                channel      TEXT NOT NULL,         -- telegram
                chat_id      TEXT,
                kind         TEXT,                  -- shift_report / test / why_summary
                caption      TEXT,
                status       TEXT,                  -- ok / error
                error        TEXT,
                latency_ms   INTEGER DEFAULT 0,
                schedule_name TEXT,
                schedule_cron TEXT
            );
            CREATE INDEX IF NOT EXISTS notification_log_time_idx ON notification_log (time DESC);
            """
        )
        conn.commit()
        cur.close()
        _schema_ready = True
        return True
    except Exception as e:
        logger.warning(f"notification_log schema bootstrap failed: {e}")
        try:
            conn.rollback()
        except Exception:
            pass
        return False


def log_notification(
    *,
    channel: str,
    chat_id: Optional[str],
    kind: str,
    caption: Optional[str],
    status: str,
    error: Optional[str] = None,
    latency_ms: int = 0,
    schedule_name: Optional[str] = None,
    schedule_cron: Optional[str] = None,
) -> None:
    """Fire-and-forget notification audit. Never raises."""
    try:
        from services.db import get_db_connection, release_db_connection
        conn = get_db_connection()
        if conn is None:
            return
        try:
            if not _ensure_log_schema(conn):
                return
            cur = conn.cursor()
            cur.execute(
                """
                INSERT INTO notification_log
                  (channel, chat_id, kind, caption, status, error, latency_ms,
                   schedule_name, schedule_cron)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (channel, chat_id, kind,
                 (caption or "")[:1000],
                 status, error, latency_ms, schedule_name, schedule_cron),
            )
            conn.commit()
            cur.close()
        finally:
            try:
                release_db_connection(conn)
            except Exception:
                pass
    except Exception as e:
        logger.debug(f"notification log skipped: {e}")


def recent_log(limit: int = 50) -> list:
    """Most recent notification log rows for the Admin → Notifications view."""
    out = []
    try:
        from services.db import get_db_connection, release_db_connection
        conn = get_db_connection()
        if conn is None:
            return out
        try:
            if not _ensure_log_schema(conn):
                return out
            cur = conn.cursor()
            cur.execute(
                """
                SELECT time, channel, chat_id, kind, status, error, latency_ms,
                       schedule_name, schedule_cron, caption
                FROM notification_log
                ORDER BY time DESC LIMIT %s
                """,
                (int(limit),),
            )
            for row in cur.fetchall():
                out.append({
                    "time": row[0].isoformat() if row[0] else None,
                    "channel": row[1],
                    "chat_id": row[2],
                    "kind": row[3],
                    "status": row[4],
                    "error": row[5],
                    "latency_ms": int(row[6] or 0),
                    "schedule_name": row[7],
                    "schedule_cron": row[8],
                    "caption": (row[9] or "")[:200],
                })
            cur.close()
        finally:
            try:
                release_db_connection(conn)
            except Exception:
                pass
    except Exception:
        pass
    return out
