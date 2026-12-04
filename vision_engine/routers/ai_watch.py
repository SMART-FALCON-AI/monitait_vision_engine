"""4.0.477 — AI Watch notifications API (dashboard notification box). See services/ai_watch.py."""
from __future__ import annotations

import asyncio
import json
from typing import Any, Dict

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from services import ai_watch as aw

router = APIRouter()

# 4.0.478 — review queue decisions. A reviewed frame gets one verdict plus optional
# one-tap reasons (fixed keys, so they can be counted and learned from later).
VERDICTS = ("ok", "grade_b", "reject")
REASONS = ("near_edge", "too_big", "too_many", "strict_customer", "not_defect", "wrong_box")
# 4.0.482 — a decision that says the model got the frame wrong asks the operator to fix the
# boxes: always for "wrong_box"; for "not_defect" only when the frame still has other boxes
# (otherwise there is nothing left to send to the trainer). Same rule as _aiNeedsFix in app-core.js.
NEEDS_FIX_SQL = ("(kind = 'review_detection' AND verdict IS NOT NULL AND boxes_fixed_at IS NULL"
                 " AND (reasons ? 'wrong_box' OR (reasons ? 'not_defect'"
                 " AND jsonb_array_length(COALESCE(meta->'frame_detections', '[]'::jsonb)) > 1)))")


def _row(r) -> Dict[str, Any]:
    (id_, t, kind, sev, src, title, body, img, meta, read, vote, note, verdict, reasons, fixed) = r
    return {"id": id_, "time": t.isoformat() if t else None, "kind": kind, "severity": sev,
            "source": src, "title": title, "body": body, "image_path": img, "meta": meta or {},
            "read": bool(read), "vote": int(vote or 0), "note": note or "",
            "verdict": verdict or None, "reasons": reasons if isinstance(reasons, list) else [],
            "boxes_fixed_at": fixed.isoformat() if fixed else None}


@router.get("/api/ai_watch/notifications")
def list_notifications(limit: int = 30):
    if not aw.ensure_table():
        return JSONResponse(content={"items": [], "unread": 0, "error": "database not ready"})
    limit = max(1, min(200, int(limit)))
    rows = aw._q("""SELECT id, time, kind, severity, source, title, body, image_path, meta, read, vote, note,
                           verdict, reasons, boxes_fixed_at
                      FROM ai_notifications ORDER BY time DESC LIMIT %s""", (limit,)) or []
    counts = aw._q("""SELECT COUNT(*) FILTER (WHERE NOT read),
                             COUNT(*) FILTER (WHERE kind = 'review_detection' AND verdict IS NULL AND vote = 0
                                              AND time > NOW() - INTERVAL '7 days'),
                             COUNT(*) FILTER (WHERE verdict IS NOT NULL AND voted_at >= date_trunc('day', NOW())),
                             COUNT(*) FILTER (WHERE """ + NEEDS_FIX_SQL + """ AND time > NOW() - INTERVAL '7 days')
                        FROM ai_notifications""") or [(0, 0, 0, 0)]
    unread, pending, reviewed_today, to_fix = [int(x or 0) for x in counts[0]]
    return JSONResponse(content={"items": [_row(r) for r in rows], "unread": unread,
                                 "pending": pending, "reviewed_today": reviewed_today, "to_fix": to_fix,
                                 "last_run": aw.last_run(), "config": aw.get_config()})


@router.post("/api/ai_watch/notifications/{nid}/feedback")
def feedback(nid: int, payload: Dict[str, Any]):
    try:
        vote = int(payload.get("vote", 0))
    except Exception:
        vote = 0
    vote = max(-1, min(1, vote))
    note = str(payload.get("note") or "")[:500]
    rows = aw._q("""UPDATE ai_notifications
                       SET vote = %s, note = CASE WHEN %s <> '' THEN %s ELSE note END,
                           voted_at = NOW(), read = TRUE
                     WHERE id = %s RETURNING id""", (vote, note, note, nid))
    if not rows:
        return JSONResponse(content={"success": False, "error": "not found"}, status_code=404)
    return JSONResponse(content={"success": True})


@router.post("/api/ai_watch/notifications/{nid}/decision")
def decision(nid: int, payload: Dict[str, Any]):
    """4.0.478 — the operator's decision on a review-queue frame.
    verdict: ok | grade_b | reject ("" clears it); reasons: subset of REASONS; note: free text.
    The vote that drives the AI watch's learning follows from it: a decision = the card was
    useful (+1), unless the operator says the detection is not a real defect (-1 → the frame
    is a relabelling candidate for the AI Trainer)."""
    if not aw.ensure_table():
        return JSONResponse(content={"success": False, "error": "database not ready"}, status_code=503)
    verdict = str((payload or {}).get("verdict") or "").strip().lower()
    if verdict and verdict not in VERDICTS:
        return JSONResponse(content={"success": False, "error": "verdict must be ok, grade_b or reject"},
                            status_code=400)
    raw = (payload or {}).get("reasons") or []
    if not isinstance(raw, list):
        raw = []
    reasons = [r for r in REASONS if r in {str(x) for x in raw}]
    note = str((payload or {}).get("note") or "")[:500]
    vote = 0 if not verdict else (-1 if "not_defect" in reasons else 1)
    rows = aw._q("""UPDATE ai_notifications
                       SET verdict = %s, reasons = %s::jsonb, vote = %s,
                           note = CASE WHEN %s <> '' THEN %s ELSE note END,
                           voted_at = CASE WHEN %s IS NULL THEN NULL ELSE NOW() END, read = TRUE
                     WHERE id = %s RETURNING id""",
                 (verdict or None, json.dumps(reasons), vote, note, note, verdict or None, nid))
    if not rows:
        return JSONResponse(content={"success": False, "error": "not found"}, status_code=404)
    return JSONResponse(content={"success": True, "verdict": verdict or None, "reasons": reasons, "vote": vote})


@router.post("/api/ai_watch/notifications/{nid}/boxes_fixed")
def boxes_fixed(nid: int):
    """4.0.482 — the operator fixed this frame's boxes in the annotation editor and they were
    sent to the AI Trainer. Clears the item's "fix the boxes" ask."""
    if not aw.ensure_table():
        return JSONResponse(content={"success": False, "error": "database not ready"}, status_code=503)
    rows = aw._q("""UPDATE ai_notifications SET boxes_fixed_at = NOW(), read = TRUE
                     WHERE id = %s RETURNING boxes_fixed_at""", (nid,))
    if not rows:
        return JSONResponse(content={"success": False, "error": "not found"}, status_code=404)
    t = rows[0][0]
    return JSONResponse(content={"success": True, "boxes_fixed_at": t.isoformat() if t else None})


@router.post("/api/ai_watch/notifications/read_all")
def read_all():
    aw._q("UPDATE ai_notifications SET read = TRUE WHERE NOT read", fetch=False)
    return JSONResponse(content={"success": True})


@router.post("/api/ai_watch/run")
async def run_now(request: Request, payload: Dict[str, Any] = None):
    force_llm = bool((payload or {}).get("ai_review"))
    res = await asyncio.to_thread(aw.run_once, request.app, force_llm)
    return JSONResponse(content=res)


@router.get("/api/ai_watch/learning")
def learning():
    if not aw.ensure_table():
        return JSONResponse(content={"kinds": {}})
    return JSONResponse(content={"kinds": aw.learning_stats(), "config": aw.get_config()})


@router.get("/api/ai_watch/config")
def get_cfg():
    return JSONResponse(content=aw.get_config())


@router.post("/api/ai_watch/config")
def set_cfg(payload: Dict[str, Any]):
    return JSONResponse(content=aw.save_config(payload or {}))
