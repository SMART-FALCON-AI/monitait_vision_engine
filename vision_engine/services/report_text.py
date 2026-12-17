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
    "event_line": ("all", "  • {name}: happened {count} times", "  • {name}: {count} بار رخ داد"),
    "event_minutes": ("all", ", {minutes} min in total", "، در مجموع {minutes} دقیقه"),
    "stops_head": ("all", "⛔ Stops of {stop_min} min or more:", "⛔ توقف‌های {stop_min} دقیقه به بالا:"),
    "stop_line": ("all", "  • {name}: {from} – {to} ({minutes} min)", "  • {name}: {from} تا {to} ({minutes} دقیقه)"),
    "stop_no_data": ("all", " — no data", " — داده نرسید"),
    "no_data": ("all", "⚠️ No data: {names}", "⚠️ بدون داده: {names}"),
    "against_shift": ("all", "Good count against the shift before: {change}", "تعداد سالم نسبت به شیفت قبل: {change}"),
    "against_period": ("all", "Good count against the period before: {change}", "تعداد سالم نسبت به دوره قبل: {change}"),
    "picture_caption": ("all", "🔔 {name}\n{reason}\n🕑 {time}", "🔔 {name}\n{reason}\n🕑 ساعت {time}"),
    "oee_table": ("all", "📊 OEE and average detections", "📊 جدول OEE و میانگین تشخیص دوربین‌ها"),
    # 4.0.521 — line OEE in the every-few-hours and daily reports (lines of two or more stations)
    "line_oee_head": ("all", "🏭 Lines:", "🏭 خطوط:"),
    "line_row": ("all", "  • {name}: in {input} | out {output} | quality {quality}",
                 "  • {name}: ورودی {input} | خروجی {output} | کیفیت {quality}"),
    "line_row_oee": ("all", " | OEE {oee}", " | OEE {oee}"),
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
    "stn_head": ("full_period", "🏷 Stations:", "🏷 ایستگاه‌ها:"),
    # 4.0.538 — the change sits next to the good count it is about; speed is units a minute
    "stn_line": ("full_period", "  • {name}: good {good} ({change}) | bad {bad} ({waste}) | speed {speed}",
                "  • {name}: سالم {good} ({change}) | معیوب {bad} ({waste}) | سرعت {speed}"),
    "stn_none": ("full_period", "  • {name}: no production", "  • {name}: بدون تولید"),
    "stn_stop": ("full_period", "     ⏸ stopped {minutes} min (about {loss} units)",
                "     ⏸ توقف {minutes} دقیقه (معادل ~{loss} عدد)"),
    "cam_counts_head": ("full_period", "📷 Cameras (vs last period):", "📷 دوربین‌ها (نسبت به دوره قبل):"),
    "cam_row": ("full_period", "  • {name}: {cells}", "  • {name}: {cells}"),
    # 4.0.535 — a lost connection is not a stop: no loss is counted for it
    # 4.0.538 — a watcher still silent at the end of the period, under «اتفاقات»
    "ev_lost": ("full_period", "  • 🔌 {name}: watcher connection lost, {minutes} min (still no data)",
                "  • 🔌 قطع ارتباط واچر {name}: {minutes} دقیقه (هنوز داده نمی‌رسد)"),
    "cam_lost_head": ("full_period", "🔌 Cameras without pictures:", "🔌 دوربین‌های قطع‌شده:"),
    "cam_lost_line": ("full_period", "  • {name}: {minutes} min", "  • {name}: {minutes} دقیقه"),
    # ---- Short summary
    "s_line": ("short", "{name}: waste {waste} · good {good} · idle {idle} min", "{name}: ضایعات {waste} · سالم {good} · توقف {idle} دقیقه"),
    "s_oee": ("short", "OEE: {list}", "OEE: {list}"),
    "s_events": ("short", "⚠ {count} events: {list}", "⚠ {count} اتفاق: {list}"),
    # ---- Problems only
    "pr_stop_line": ("problems", "  • {name}: stopped {count} times, {minutes} min in total", "  • {name}: {count} بار توقف، در مجموع {minutes} دقیقه"),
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
    # ---- 4.0.517 shipment closed (a rule with action "Close shipment" and Notify on)
    "shp_title": ("shipment", "📦 Shipment closed: {shipment}", "📦 محموله بسته شد: {shipment}"),
    "shp_time": ("shipment", "🕑 {from} – {to}  ({minutes} min)", "🕑 {from} تا {to}  ({minutes} دقیقه)"),
    "shp_length": ("shipment", "📏 Length: {length} {unit}", "📏 طول: {length} {unit}"),
    "shp_pulses": ("shipment", "pulses", "پالس"),
    # 4.0.536 — length / time of the shipment
    "shp_speed": ("shipment", "🚀 Average speed: {speed} {unit} / min", "🚀 سرعت میانگین: {speed} {unit} در دقیقه"),
    "shp_score": ("shipment", "⭐ Quality score: {score} of 100", "⭐ امتیاز کیفیت: {score} از 100"),
    "shp_against": ("shipment", "Score against the shipment before: {change}", "امتیاز نسبت به محموله قبل: {change}"),
    "shp_status": ("shipment", "Status: {status}", "وضعیت: {status}"),
    "shp_release": ("shipment", "✅ Release", "✅ قابل ارسال"),
    "shp_reinspect": ("shipment", "⚠️ Re-inspect", "⚠️ نیاز به بازبینی"),
    "shp_hold": ("shipment", "⛔ Hold", "⛔ نگه داشته شود"),
    "shp_pending": ("shipment", "⏳ Not enough data for a result", "⏳ داده برای نتیجه کافی نیست"),
    "shp_detections": ("shipment", "🔍 Detections: {count}", "🔍 تعداد تشخیص‌ها: {count}"),
    "shp_defects_head": ("shipment", "Found most:", "بیشترین موارد:"),
    "shp_defect_line": ("shipment", "  • {name}: {count}", "  • {name}: {count}"),
    "shp_rule": ("shipment", "Closed by the rule: {rule}", "بسته شده با قانون: {rule}"),
    # ---- rule messages (a rule's own "Message text" still wins)
    "rule_msg": ("rule", "🔔 {name}\n{reason}\n🕑 {time}", "🔔 {name}\n{reason}\n🕑 ساعت {time}"),
    # 4.0.523 — red, not a green tick: "Line 11 idle" with ✅ read as "idle is good"
    "rule_end": ("rule", "🔴 {name} is over\n{time} – {end}  ({minutes} min, {count} matches)",
                 "🔴 پایان {name}\nاز {time} تا {end}  ({minutes} دقیقه، {count} بار)"),
    # 4.0.532 — a line / watcher rule (stop, no data): one span, no count of checks
    "rule_end_span": ("rule", "🔴 {name} is over\n{targets}\n{time} – {end}  ({minutes} min)",
                      "🔴 پایان {name}\n{targets}\nاز {time} تا {end}  ({minutes} دقیقه)"),
}

GROUPS = ["all", "full_shift", "full_period", "short", "problems", "production", "pictures", "stops", "rule", "shipment"]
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


RLM = "‏"


def _rtl_lines(s: str) -> str:
    """4.0.515 — a Persian line whose first letter is Latin (or the invisible LTR mark around a
    name like 12-Park-high) was laid out left to right in Bale / Telegram, so «بار» and
    «دقیقه» came out in the wrong place. Such a line now starts with an invisible RTL mark."""
    out = []
    for line in s.split("\n"):
        for c in line:
            if c == RLM or "؀" <= c <= "ۿ" or "ﭐ" <= c <= "﻿":
                break                                   # already starts right to left
            if c == "‎" or c.isalpha():
                line = RLM + line
                break
        out.append(line)
    # 4.0.523 — an RLM right after every wrapped Latin name: else the number that follows
    # («‎21-Lehr-low-warn‎: 1 بار») joined the name and was shown on its other side
    return re.sub("(\u200e[^\u200e\n]*\u200e)(?!\u200f)", "\\1\u200f", "\n".join(out))


_FA_METRIC = {"Good count": "تعداد سالم", "Bad count": "تعداد معیوب", "Total count": "تعداد کل",
              "Waste": "ضایعات", "Quality": "کیفیت", "OEE": "OEE", "Speed": "سرعت",
              "Idle time": "توقف", "No data": "بدون داده", "Off": "خاموش"}
_FA_UNIT = {"min": " دقیقه", "/min": " در دقیقه", "%": "%", "": ""}
_FA_OP = {">": "بیشتر از", "<": "کمتر از", "=": "برابر"}
_N = r"[\d.,]+"


def trend(up: bool) -> str:
    """4.0.524 — green up / red down: a plain ▲ ▼ said nothing at a glance."""
    return "🟢▲" if up else "🔴▼"


def fa_reason(reason: str) -> str:
    """4.0.523 — the reason of a rule in Persian (it is stored in English: «Multi-11: Idle time
    10.5 min > 10 min» was the whole alert for a Persian reader). Unknown forms stay as they are."""
    def count(m):
        return f"تعداد ‎{m.group(1)}‎: {m.group(2)} ({_FA_OP[m.group(3)]} {m.group(4)})"

    def metric(m):
        u = _FA_UNIT.get(m.group(4), m.group(4))
        return f"{m.group(1)[:len(m.group(1)) - len(m.group(1).lstrip())]}‎{m.group(1).strip()}‎: {_FA_METRIC[m.group(2)]} {m.group(3)}{u} ({_FA_OP[m.group(5)]} {m.group(6)}{u})"
    s = re.sub(rf"'([^']+)' count ({_N}) ([<>=]) ({_N})", count, reason or "")
    labels = "|".join(re.escape(k) for k in _FA_METRIC)
    return re.sub(rf"([^:,]+): ({labels}) ({_N}|\?) ?(min|/min|%|) ([<>=]) ({_N}|\?) ?(?:min|/min|%|)", metric, s)


def tx(key: str, fa: bool, **vals: Any) -> str:
    """The text of `key`, its {words} filled from vals (an unknown {word} stays as typed)."""
    s = re.sub(r"\{(\w+)\}", lambda m: str(vals[m.group(1)]) if m.group(1) in vals else m.group(0), raw(key, fa))
    return _rtl_lines(s) if fa else s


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
