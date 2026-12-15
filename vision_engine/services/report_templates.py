"""4.0.498 — report TEMPLATES. A report (Advanced tab -> Reports and channels) picks one of these;
the same six work for shift end, every few hours and daily. Nothing per factory: every number comes
from the watchers, the rule events and the stored OEE of the site.

  full        what the shift report always had: OEE, rules, camera average, stops, pictures
  short       one line per watcher + the rules in one line
  problems    only what went wrong (rules, stops, watchers with no data); else one "no problems" line
  production  counts only: good, bad, total, speed, against the period before
  pictures    the worst picture of each rule that matched, no table
  stops       every stop (the operator's stop length or more), and the idle total per watcher
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from services import line_reports as lr
from services.report_text import tx, trend

logger = logging.getLogger(__name__)

TEMPLATES = ("full", "short", "problems", "production", "pictures", "stops")
Pics = List[Tuple[bytes, str, str]]


def _local(t: datetime) -> datetime:
    from services.notify import _local as loc
    return loc(t)


def _head(title: str, a: datetime, b: datetime, fa: bool) -> List[str]:
    from services.watcher_metrics import _jalali
    la, lb = _local(a), _local(b)
    day = _jalali(la.year, la.month, la.day) if fa else f"{la:%Y-%m-%d}"
    return [title, tx("date_line", fa, day=day, **{"from": f"{la:%H:%M}", "to": f"{lb:%H:%M}"}), ""]


def _watchers(targets: Optional[List[str]]) -> List[tuple]:
    return [(r, n) for r, n in lr.watchers() if not targets or r in targets]


def _idle(reg: str, a: datetime, b: datetime, minutes: int) -> Tuple[list, float]:
    st = lr.stops(reg, a, b, minutes)
    # 4.0.535 — idle minutes are real stops only; "no data" spans stay in the list, marked
    return st, sum((t - f).total_seconds() for f, t, z in st if z) / 60


def _silent(targets, a: datetime, b: datetime) -> List[str]:
    out = []
    for reg, nm in _watchers(targets):
        ok, ng = lr.totals(reg, a, b)
        if ok + ng <= 0:
            out.append(nm)
    return out


def _rules(a: datetime, b: datetime) -> List[tuple]:
    from services.notify import rule_counts
    try:
        return rule_counts(a, b)
    except Exception as e:
        logger.warning("report: rules skipped: %s", e)
        return []


def _top_pictures(a: datetime, b: datetime, n: int, fa: bool = True, skip_live: bool = True) -> Pics:
    from services.notify import settings, picture_caption
    n = min(n, settings()["max_pictures"])
    from services import shift_report as sr
    out: Pics = []
    try:
        for im in sr.top_images(a, b, n, skip_live) if n > 0 else []:
            data = sr.photo_bytes(im["path"])
            if data:
                out.append((data, "frame.jpg", picture_caption(im, fa)))
    except Exception as e:
        logger.warning("report pictures failed: %s", e)
    return out


def _line_oee(a: datetime, b: datetime) -> Dict[str, Optional[float]]:
    """Stored whole-shift OEE of the lines (only a finished shift has it)."""
    from services import watcher_metrics as wm
    try:
        wm._ensure_oee_schema()
        rows = wm._exec("SELECT name, oee, missing FROM watcher_oee_history WHERE final AND kind='line' "
                        "AND shift_start=%s AND shift_end=%s ORDER BY name", (a, b), fetch="all") or []
        # no target speed or stop time = the stored OEE is only the quality: not an OEE
        lack = lambda m: isinstance(m, list) and any(k in m for k in ("ideal_rate", "downtime_percent"))
        return {str(r[0]): (None if r[1] is None or lack(r[2]) else float(r[1])) for r in rows}
    except Exception as e:
        logger.warning("report: OEE skipped: %s", e)
        return {}


# ------------------------------------------------------------------ templates
def t_full(a, b, fa, title, targets, n, shift) -> Tuple[Optional[str], Pics]:
    from services import notify as nt
    if shift:
        from services import watcher_metrics as wm
        text, pics = wm.build_shift_report(a, b, "fa" if fa else "en"), []
        try:
            png = wm.shift_table(a, b)
            if png:
                pics.append((png, "oee.png", tx("oee_table", fa)))
        except Exception as e:
            logger.warning("shift table failed: %s", e)
        return text, pics + _top_pictures(a, b, n, fa)
    return nt.period_text(a, b, "fa" if fa else "en", (title, title), targets, True), _top_pictures(a, b, n, fa)


def t_short(a, b, fa, title, targets, n, shift) -> Tuple[Optional[str], Pics]:
    out, some = _head(title, a, b, fa), False
    for reg, nm in _watchers(targets):
        ok, ng = lr.totals(reg, a, b)
        if ok + ng <= 0:
            continue
        some = True
        _st, idle = _idle(reg, a, b, lr.stop_min())
        out.append(tx("s_line", fa, name=lr.ltr(nm), waste=lr.waste(ok, ng), good=f"{ok:,.0f}", idle=f"{idle:.0f}"))
    oee = {k: v for k, v in _line_oee(a, b).items() if v is not None} if shift else {}
    if oee:
        out.append(tx("s_oee", fa, list=("، " if fa else ", ").join(f"{lr.ltr(k)} {v * 100:.0f}%" for k, v in oee.items())))
    rows = _rules(a, b)
    if rows:
        top = ("، " if fa else ", ").join(f"{lr.ltr(r[0])} ×{r[1]}" for r in rows[:3]) + (" …" if len(rows) > 3 else "")
        out += ["", tx("s_events", fa, count=len(rows), list=top)]
    return ("\n".join(out).strip() if some or rows else None), []


def t_problems(a, b, fa, title, targets, n, shift) -> Tuple[Optional[str], Pics]:
    from services.notify import rule_lines
    STOP_MIN = lr.stop_min()
    out = _head(title, a, b, fa)
    found = False
    rows = _rules(a, b)
    if rows:
        found = True
        out.append(tx("events", fa))
        out += rule_lines(rows, fa) + [""]
    st = []
    for reg, nm in _watchers(targets):
        s, idle = _idle(reg, a, b, STOP_MIN)
        if idle >= 1:
            st.append(tx("pr_stop_line", fa, name=lr.ltr(nm), count=sum(1 for x in s if x[2]), minutes=f"{idle:.0f}"))
    if st:
        found = True
        out += [tx("stops_head", fa, stop_min=STOP_MIN)] + st + [""]
    silent = _silent(targets, a, b)
    if silent:
        found = True
        out.append(tx("no_data", fa, names=("، " if fa else ", ").join(lr.ltr(s) for s in silent)))
    if not found:
        out.append(tx("pr_none", fa))
    return "\n".join(out).strip(), []


def t_production(a, b, fa, title, targets, n, shift) -> Tuple[Optional[str], Pics]:
    out, some = _head(title, a, b, fa), False
    mins = max(1.0, (b - a).total_seconds() / 60)
    for reg, nm in _watchers(targets):
        ok, ng = lr.totals(reg, a, b)
        if ok + ng <= 0:
            continue
        some = True
        p_ok, _p = lr.totals(reg, a - (b - a), a)
        out.append(tx("watcher", fa, name=lr.ltr(nm)))
        out.append(tx("pd_counts", fa, good=f"{ok:,.0f}", bad=f"{ng:,.0f}", total=f"{ok + ng:,.0f}"))
        out.append(tx("pd_speed", fa, speed=f"{(ok + ng) / mins:.0f}"))
        if p_ok > 0:
            ch = f"{trend(ok >= p_ok)} {abs(ok - p_ok) / p_ok * 100:.0f}%"
            out.append(tx("against_shift" if shift else "against_period", fa, change=ch))
        out.append("")
    return ("\n".join(out).strip() if some else None), []


def t_pictures(a, b, fa, title, targets, n, shift) -> Tuple[Optional[str], Pics]:
    pics = _top_pictures(a, b, max(1, n), fa, skip_live=False)   # the Pictures report: every event
    if not pics:
        return None, []
    return "\n".join(_head(title, a, b, fa)[:2] + [tx("pc_head", fa)]), pics


def t_stops(a, b, fa, title, targets, n, shift) -> Tuple[Optional[str], Pics]:
    from services.notify import settings
    STOP_MIN, top = lr.stop_min(), settings()["max_list"]
    out = _head(title, a, b, fa)
    off = lambda t: _local(t)
    items, tot = [], []
    for reg, nm in _watchers(targets):
        s, idle = _idle(reg, a, b, STOP_MIN)
        if idle > 0:
            tot.append(tx("st_total_line", fa, name=lr.ltr(nm), minutes=f"{idle:.0f}"))
        items += [(f, t, z, nm) for f, t, z in s]
    if not items:
        out.append(tx("st_none", fa, stop_min=STOP_MIN))
    else:
        out.append(tx("stops_head", fa, stop_min=STOP_MIN))
        for f, t, z, nm in sorted(items, key=lambda q: q[0])[:top]:
            out.append(tx("stop_line", fa, name=lr.ltr(nm), minutes=f"{(t - f).total_seconds() / 60:.0f}",
                          **{"from": f"{off(f):%H:%M}", "to": f"{off(t):%H:%M}"}) + ("" if z else tx("stop_no_data", fa)))
        out += ["", tx("st_total", fa)] + tot
    silent = _silent(targets, a, b)
    if silent:
        out += ["", tx("no_data", fa, names=("، " if fa else ", ").join(lr.ltr(s) for s in silent))]
    return "\n".join(out).strip(), []


_T = {"full": t_full, "short": t_short, "problems": t_problems, "production": t_production,
      "pictures": t_pictures, "stops": t_stops}


def render(item: Dict[str, Any], a: datetime, b: datetime, title: Tuple[str, str], shift: bool = False) -> Tuple[Optional[str], Pics]:
    """(text or None when there is nothing to say, pictures) of one report for the period a..b."""
    fa = item.get("lang") != "en"
    fn = _T.get(item.get("template") or "full", t_full)
    text, pics = fn(a, b, fa, title[0] if fa else title[1], item.get("targets") or None,
                    int(item.get("images") or 0), shift)
    if text is not None and item.get("text"):
        text = item["text"] + "\n" + text
    return text, pics
