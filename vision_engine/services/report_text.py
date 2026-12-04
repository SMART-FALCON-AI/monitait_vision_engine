"""4.0.506 — every fixed text of the reports, editable in the page (Advanced tab -> Reports and
channels -> Report text). Each text has a Persian and an English default; the operator's own text
replaces it. {words} in braces are filled by MVE (numbers, names, times) and stay as typed when
unknown. Saved in service_config["notify"]["texts"] = {key: {"fa": ..., "en": ...}}.
"""
from __future__ import annotations

import re
import time
from typing import Any, Dict, List

# key: (group, English default, Persian default)
TEXTS: Dict[str, tuple] = {
    # ---- every report
    "title_shift": ("all", "📋 Shift report", "📋 گزارش پایان شیفت"),
    "title_hours": ("all", "🕑 {hours}-hour report", "🕑 گزارش {hours} ساعته"),
    "title_daily": ("all", "📅 Last 24 hours", "📅 خلاصه ۲۴ ساعت گذشته"),
    "date_line": ("all", "🗓 {day}  |  {from} – {to}", "🗓 {day}  |  {from} تا {to}"),
    "watcher": ("all", "🔹 {name}", "🔹 {name}"),
    "events": ("all", "🔔 Events:", "🔔 اتفاقات:"),
    "event_line": ("all", "  • {name}: {count} times", "  • {name}: {count} بار"),
    "event_minutes": ("all", " ({minutes} min)", " ({minutes} دقیقه)"),
    "stops_head": ("all", "⛔ Stops of {stop_min} min or more:", "⛔ توقف‌های {stop_min} دقیقه به بالا:"),
    "stop_line": ("all", "  • {name}: {from} – {to} ({minutes} min)", "  • {name}: {from} تا {to} ({minutes} دقیقه)"),
    "stop_no_data": ("all", " — no data", " — داده نرسید"),
    "no_data": ("all", "⚠️ No data: {names}", "⚠️ بدون داده: {names}"),
    "against_shift": ("all", "Good count against the shift before: {change}", "تعداد سالم نسبت به شیفت قبل: {change}"),
    "against_period": ("all", "Good count against the period before: {change}", "تعداد سالم نسبت به دوره قبل: {change}"),
    "picture_caption": ("all", "🔔 {name}\n{reason}\n{time}", "🔔 {name}\n{reason}\n{time}"),
    "oee_table": ("all", "📊 OEE and average detections", "📊 جدول OEE و میانگین تشخیص دوربین‌ها"),
    # ---- Full report, at shift end
    "sh_good": ("full_shift", "Good: {good}", "سالم: {good}"),
    "sh_bad": ("full_shift", "Bad: {bad} ({percent})", "ضایعات: {bad} ({percent})"),
    "sh_quality": ("full_shift", "Quality: {quality}", "کیفیت: {quality}"),
    "sh_oee": ("full_shift", "OEE: {oee}", "OEE: {oee}"),
    "sh_oee_missing": ("full_shift", "OEE: not calculated (no {missing})", "OEE: محاسبه نشد ({missing} ثبت نشده)"),
    "sh_target_speed": ("full_shift", "target speed", "سرعت هدف"),
    "sh_stop_time": ("full_shift", "stop time", "زمان توقف"),
    "sh_empty": ("full_shift", "No data in this shift.", "در این شیفت هیچ داده‌ای نرسید."),
    "sh_cam_avg": ("full_shift", "📷 Average detections per picture: {avg}", "📷 میانگین تشخیص در هر تصویر: {avg}"),
    "sh_silent": ("full_shift", "⚠️ No data in this shift: {names}", "⚠️ بدون داده در این شیفت: {names}"),
    # ---- Full report, every few hours / daily
    "p_counts": ("full_period", "Good: {good}  |  Bad: {bad} ({waste})", "سالم: {good}  |  ضایعات: {bad} ({waste})"),
    "p_speed": ("full_period", "Average speed: {speed} / min", "سرعت میانگین: {speed} در دقیقه"),
    "p_stops": ("full_period", "Stopped or no data, {stop_min} min or more: {count}, {minutes} min",
                "توقف یا بدون داده، {stop_min} دقیقه به بالا: {count} بار، {minutes} دقیقه"),
    # ---- Short summary
    "s_line": ("short", "{name}: waste {waste} · good {good} · idle {idle} min", "{name}: ضایعات {waste} · سالم {good} · توقف {idle} دقیقه"),
    "s_oee": ("short", "OEE: {list}", "OEE: {list}"),
    "s_events": ("short", "⚠ {count} events: {list}", "⚠ {count} اتفاق: {list}"),
    # ---- Problems only
    "pr_stop_line": ("problems", "  • {name}: {count} times, {minutes} min", "  • {name}: {count} بار، {minutes} دقیقه"),
    "pr_none": ("problems", "✅ No problems", "✅ مشکلی نبود"),
    # ---- Production
    "pd_counts": ("production", "Good: {good}  |  Bad: {bad}  |  Total: {total}", "سالم: {good}  |  ضایعات: {bad}  |  کل: {total}"),
    "pd_speed": ("production", "Speed: {speed} / min", "سرعت: {speed} در دقیقه"),
    # ---- Pictures
    "pc_head": ("pictures", "🖼 The worst picture of each event", "🖼 بدترین تصویر هر اتفاق"),
    # ---- Stops and downtime
    "st_none": ("stops", "✅ No stops of {stop_min} min or more", "✅ توقف {stop_min} دقیقه به بالا نبود"),
    "st_total": ("stops", "⏱ Idle in total:", "⏱ جمع توقف:"),
    "st_total_line": ("stops", "  • {name}: {minutes} min", "  • {name}: {minutes} دقیقه"),
    # ---- rule messages (a rule's own "Message text" still wins)
    "rule_msg": ("rule", "🔔 {name}\n{reason}\n{time}", "🔔 {name}\n{reason}\n{time}"),
    "rule_end": ("rule", "✅ {name} is over\n{time} – {end}  ({minutes} min, {count} matches)",
                 "✅ {name}\nاز {time} تا {end}  ({minutes} دقیقه، {count} بار)"),
}

GROUPS = ["all", "full_shift", "full_period", "short", "problems", "production", "pictures", "stops", "rule"]
MAX_LEN = 500
_cache: Dict[str, Any] = {"t": 0.0, "v": {}}


def _saved() -> Dict[str, Dict[str, str]]:
    if time.time() - _cache["t"] < 5:
        return _cache["v"]
    try:
        import config as _cfg
        n = (_cfg.load_service_config() or {}).get("notify") or {}
        v = n.get("texts") if isinstance(n.get("texts"), dict) else {}
    except Exception:
        v = {}
    _cache.update(t=time.time(), v=v)
    return v


def raw(key: str, fa: bool) -> str:
    """The text of `key` in the language, the operator's own if saved."""
    lang = "fa" if fa else "en"
    own = (_saved().get(key) or {}).get(lang)
    if isinstance(own, str) and own != "":
        return own
    d = TEXTS[key]
    return d[2] if fa else d[1]


def tx(key: str, fa: bool, **vals: Any) -> str:
    """The text of `key`, its {words} filled from vals (an unknown {word} stays as typed)."""
    return re.sub(r"\{(\w+)\}", lambda m: str(vals[m.group(1)]) if m.group(1) in vals else m.group(0), raw(key, fa))


def public() -> Dict[str, Any]:
    s = _saved()
    return {"groups": GROUPS,
            "texts": [{"key": k, "group": g, "default": {"en": en, "fa": fa},
                       "vars": sorted(set(re.findall(r"\{(\w+)\}", en + fa))),
                       "own": {l: (s.get(k) or {}).get(l) or "" for l in ("en", "fa")}}
                      for k, (g, en, fa) in TEXTS.items()]}


def save(data: Dict[str, Any]) -> Dict[str, Any]:
    """{"texts": {key: {"fa": "...", "en": "..."}}}; an empty text = back to the default."""
    import config as _cfg
    if not isinstance(data, dict) or not isinstance(data.get("texts"), dict):
        raise ValueError("bad request")
    cur = {k: dict(v) for k, v in _saved().items() if k in TEXTS and isinstance(v, dict)}
    for k, v in data["texts"].items():
        if k not in TEXTS or not isinstance(v, dict):
            raise ValueError(f"unknown text: {k}")
        for lang in ("fa", "en"):
            if lang in v:
                t = str(v[lang] or "")
                if len(t) > MAX_LEN:
                    raise ValueError(f"{k}: at most {MAX_LEN} characters")
                d = TEXTS[k][2 if lang == "fa" else 1]
                if t.strip() == "" or t == d:
                    cur.setdefault(k, {}).pop(lang, None)
                else:
                    cur.setdefault(k, {})[lang] = t
        if not cur.get(k):
            cur.pop(k, None)

    def _fn(svc):
        n = svc.get("notify") if isinstance(svc.get("notify"), dict) else {}
        svc["notify"] = dict(n, texts=cur)
    _cfg.mutate_service_config(_fn)
    _cache.update(t=0.0)
    return public()
