"""
Synthetic tool-use conversations for the MVE assistant.

Every example is a full trajectory: the real MVE system prompt and tool list, an operator
question (English or Persian), the assistant's tool call(s) with correct arguments, a
simulated tool result in the exact JSON shape ai.py returns, and a final answer that only
uses numbers from that result.

Phrasings are split: the LAST phrasing of every scenario family never appears in training,
so the held-out set measures generalisation to new wording, not memorisation.

Run:  python gen_data.py            -> data/train.jsonl, data/val.jsonl, data/test.jsonl
"""
import json
import os
import random

from mve_prompt import openai_tools, system_prompt

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# ---------------------------------------------------------------- vocabulary
INDUSTRIES = {
    "textile": ["weft_up", "stitch", "hole", "stain", "oil_spot", "broken_yarn", "slub"],
    "glass": ["bubble", "crack", "stone", "scratch", "chip", "seed", "knot"],
    "packaging": ["dent", "misprint", "missing_cap", "label_skew", "scratch", "leak"],
    "steel": ["rust", "scale", "scratch", "pit", "roll_mark", "edge_crack"],
    "tile": ["crack", "pinhole", "glaze_drop", "chip", "colour_shade", "warp"],
}
FA_CLASS = {  # how a Persian operator may name some classes
    "hole": "سوراخ", "stain": "لکه", "crack": "ترک", "bubble": "حباب", "scratch": "خط و خش",
    "rust": "زنگ‌زدگی", "chip": "لب‌پریدگی", "dent": "فرورفتگی", "stone": "سنگ",
}
MODELS = ["yolov8s_v12", "yolo11m_fabric_v3", "yolov5s_glass_v7", "yolo11s_pack_v2", "deeplab_steel_v4"]

WINDOWS = [  # (english phrase, persian phrase, SQL predicate)
    ("in the last hour", "در یک ساعت گذشته", "time > NOW() - INTERVAL '1 hour'"),
    ("in the last 30 minutes", "در ۳۰ دقیقه گذشته", "time > NOW() - INTERVAL '30 minutes'"),
    ("in the last 2 hours", "در دو ساعت گذشته", "time > NOW() - INTERVAL '2 hours'"),
    ("today", "امروز", "time > date_trunc('day', NOW())"),
    ("in the last 24 hours", "در ۲۴ ساعت گذشته", "time > NOW() - INTERVAL '24 hours'"),
    ("in the last 8 hours", "در ۸ ساعت گذشته", "time > NOW() - INTERVAL '8 hours'"),
    ("this week", "در هفت روز گذشته", "time > NOW() - INTERVAL '7 days'"),
]

FA_DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")


def fa(n):
    return str(n).translate(FA_DIGITS)


def pct(a, b):
    return round(100.0 * a / b, 2) if b else 0.0


def new_state(rng):
    ok = rng.randint(500, 60000)
    ng = rng.randint(0, max(5, ok // 15))
    n_cam = rng.choice([1, 2, 2, 3, 4, 6])
    cams = [(i, rng.random() > 0.08) for i in range(1, n_cam + 1)]
    return {
        "encoder": rng.randint(1000, 9_000_000), "ok_counter": ok, "ng_counter": ng,
        "shipment": rng.choice(["SH-", "B-", "LOT", "R"]) + str(rng.randint(100, 9999)),
        "is_moving": rng.choice(["true", "true", "true", "false"]),
        "downtime_seconds": rng.randint(0, 7200), "cameras": cams,
    }


def api_text(obj):
    """call_api_endpoint hands back the raw HTTP body; Starlette JSONResponse writes compact JSON."""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def tc(name, args):
    return {"type": "function", "function": {"name": name, "arguments": args}}


def conv(state, kb, user, steps, final):
    """steps: list of (tool_calls list, tool results list)."""
    msgs = [{"role": "system", "content": system_prompt(state, kb=kb)},
            {"role": "user", "content": user}]
    for calls, results in steps:
        msgs.append({"role": "assistant", "content": "", "tool_calls": calls})
        for r in results:
            msgs.append({"role": "tool", "content": r if isinstance(r, str) else json.dumps(r, ensure_ascii=False)})
    msgs.append({"role": "assistant", "content": final})
    return msgs


def pick(rng, phrasings, split):
    """Train/val draw from all but the last phrasing; test draws only the last."""
    if split == "test":
        return phrasings[-1]
    return rng.choice(phrasings[:-1])


# ---------------------------------------------------------------- scenario families
def s_live_counters(rng, split, lang):
    st = new_state(rng)
    q_en = ["How many good and bad products so far?", "What are the OK and NG counters right now?",
            "Give me the current OK / NG count.", "live counts please: ok vs ng",
            "How is the line doing at this moment, ok and ng numbers?"]
    q_fa = ["الان چند تا سالم و چند تا معیوب داریم؟", "شمارنده OK و NG الان چنده؟",
            "تعداد محصول سالم و خراب تا این لحظه؟", "آمار لحظه‌ای سالم و معیوب رو بگو"]
    q = pick(rng, q_fa if lang == "fa" else q_en, split)
    ok = st["ok_counter"] + rng.randint(0, 40)
    ng = st["ng_counter"] + rng.randint(0, 3)
    res = {"ok_counter": str(ok), "ng_counter": str(ng), "shipment": st["shipment"]}
    rate = pct(ng, ok + ng)
    if lang == "fa":
        final = (f"📊 وضعیت لحظه‌ای محموله {st['shipment']}:\n- سالم (OK): {fa(ok)}\n- معیوب (NG): {fa(ng)}\n"
                 f"- نرخ معیوب: {fa(rate)}٪")
    else:
        final = (f"📊 Live counters for shipment {st['shipment']}:\n- OK: {ok}\n- NG: {ng}\n"
                 f"- NG rate: {rate}% of {ok + ng} inspected")
    return conv(st, False, q, [([tc("get_redis_data", {"keys": ["ok_counter", "ng_counter", "shipment"]})], [res])],
                final), {"tool": "get_redis_data", "keys": ["ok_counter", "ng_counter"]}


def s_is_moving(rng, split, lang):
    st = new_state(rng)
    q_en = ["Is the conveyor moving?", "Is the line running or stopped?", "Has the line stopped? how much downtime?",
            "is the belt running right now and what's the downtime"]
    q_fa = ["خط الان در حال حرکته یا متوقفه؟", "نوار نقاله راه افتاده؟ چقدر توقف داشتیم؟",
            "خط خوابیده یا کار می‌کنه؟ زمان توقف چقدره"]
    q = pick(rng, q_fa if lang == "fa" else q_en, split)
    moving = rng.choice(["true", "false"])
    dt = rng.randint(0, 9000)
    res = {"is_moving": moving, "downtime_seconds": str(dt)}
    m, s = divmod(dt, 60)
    if lang == "fa":
        state = "در حال حرکت ✅" if moving == "true" else "متوقف ❌"
        final = f"خط {state}\nزمان توقف تجمعی: {fa(m)} دقیقه و {fa(s)} ثانیه"
    else:
        state = "moving ✅" if moving == "true" else "stopped ❌"
        final = f"The conveyor is {state}.\nAccumulated downtime: {m} min {s} s ({dt} s)."
    return conv(st, False, q, [([tc("get_redis_data", {"keys": ["is_moving", "downtime_seconds"]})], [res])],
                final), {"tool": "get_redis_data", "keys": ["is_moving"]}


def s_defect_rate(rng, split, lang):
    st = new_state(rng)
    w = rng.choice(WINDOWS)
    q_en = ["What is the defect rate {w}?", "How many inspected images had defects {w}?",
            "defect percentage {w}?", "Show me how many frames were defective {w}",
            "What share of inspections found a defect {w}?"]
    q_fa = ["نرخ عیب {w} چقدر بوده؟", "{w} چند درصد تصاویر عیب داشتند؟", "درصد معیوب {w} رو بگو",
            "{w} چند تا از بازرسی‌ها عیب پیدا کردند؟"]
    q = pick(rng, q_fa if lang == "fa" else q_en, split).format(w=w[1] if lang == "fa" else w[0])
    sql = (f"SELECT COUNT(*) FILTER (WHERE detection_count > 0) AS defective, COUNT(*) AS total "
           f"FROM inference_results WHERE {w[2]}")
    total = rng.randint(0, 40000)
    defective = rng.randint(0, max(0, total // rng.choice([5, 10, 30, 100]))) if total else 0
    res = [{"defective": defective, "total": total}]
    if total == 0:
        final = ("⚠️ هیچ نتیجه بازرسی در این بازه ثبت نشده است. ممکن است خط متوقف بوده یا دوربین‌ها تصویری نگرفته باشند."
                 if lang == "fa" else
                 "⚠️ No inspection results were recorded in that window, so there is no defect rate to report. "
                 "The line may have been stopped or the cameras were not capturing.")
    elif lang == "fa":
        final = f"📊 {w[1]}: {fa(defective)} تصویر معیوب از {fa(total)} تصویر بازرسی‌شده، یعنی نرخ عیب {fa(pct(defective, total))}٪."
    else:
        final = (f"📊 {w[0][0].upper() + w[0][1:]}: {defective} of {total} inspected images had at least one "
                 f"detection, a defect rate of {pct(defective, total)}%.")
    return conv(st, False, q, [([tc("query_database", {"query": sql})], [res])], final), \
        {"tool": "query_database", "tables": ["inference_results"], "must": ["detection_count"]}


def s_top_classes(rng, split, lang):
    st = new_state(rng)
    ind = rng.choice(list(INDUSTRIES))
    w = rng.choice(WINDOWS)
    n = rng.choice([3, 5, 5, 10])
    q_en = ["What are the top {n} defect types {w}?", "Which defects appear most often {w}?",
            "Break down the defects by class {w}", "most common defect classes {w}, top {n}",
            "Rank the defect classes by count {w}."]
    q_fa = ["{n} عیب پرتکرار {w} کدام‌ها بودند؟", "{w} بیشترین نوع عیب چی بوده؟",
            "تفکیک عیوب بر اساس نوع {w}", "رتبه‌بندی عیب‌ها بر اساس تعداد {w}"]
    q = pick(rng, q_fa if lang == "fa" else q_en, split).format(n=fa(n) if lang == "fa" else n,
                                                                  w=w[1] if lang == "fa" else w[0])
    sql = (f"SELECT d->>'name' AS defect_class, COUNT(*) AS count FROM inference_results, "
           f"jsonb_array_elements(detections) AS d WHERE {w[2]} GROUP BY defect_class "
           f"ORDER BY count DESC LIMIT {n}")
    classes = rng.sample(INDUSTRIES[ind], k=min(n, len(INDUSTRIES[ind]), rng.randint(1, n)))
    counts = sorted((rng.randint(1, 3000) for _ in classes), reverse=True)
    rows = [{"defect_class": c, "count": k} for c, k in zip(classes, counts)]
    tot = sum(counts)
    if lang == "fa":
        lines = "\n".join(f"| {r['defect_class']} | {fa(r['count'])} | {fa(pct(r['count'], tot))}٪ |" for r in rows)
        final = f"📊 عیوب پرتکرار {w[1]}:\n\n| نوع عیب | تعداد | سهم |\n|---|---|---|\n{lines}\n\nبیشترین مورد **{rows[0]['defect_class']}** است."
    else:
        lines = "\n".join(f"| {r['defect_class']} | {r['count']} | {pct(r['count'], tot)}% |" for r in rows)
        final = (f"📊 Defect classes {w[0]}:\n\n| Class | Count | Share |\n|---|---|---|\n{lines}\n\n"
                 f"**{rows[0]['defect_class']}** is the most frequent ({rows[0]['count']} detections).")
    return conv(st, False, q, [([tc("query_database", {"query": sql})], [rows])], final), \
        {"tool": "query_database", "tables": ["inference_results"], "must": ["jsonb_array_elements", "detections"]}


def s_class_count(rng, split, lang):
    st = new_state(rng)
    ind = rng.choice(list(INDUSTRIES))
    cls = rng.choice(INDUSTRIES[ind])
    w = rng.choice(WINDOWS)
    q_en = ["How many {c} defects {w}?", "Count the {c} detections {w}", "how often did we see {c} {w}?",
            "Number of images with {c} {w}?"]
    q_fa = ["{w} چند تا عیب {c} داشتیم؟", "تعداد {c} {w} رو بشمار", "{w} چند بار {c} دیده شد؟"]
    cname = FA_CLASS.get(cls, cls) if lang == "fa" else cls
    q = pick(rng, q_fa if lang == "fa" else q_en, split).format(c=cname if lang == "en" else f"{cname} ({cls})",
                                                                  w=w[1] if lang == "fa" else w[0])
    sql = (f"SELECT COUNT(*) AS images FROM inference_results WHERE {w[2]} "
           f"AND detections @> '[{{\"name\": \"{cls}\"}}]'")
    k = rng.choice([0, rng.randint(1, 50), rng.randint(50, 4000)])
    res = [{"images": k}]
    if lang == "fa":
        final = (f"{w[1]} هیچ تصویری با عیب {cls} ثبت نشده ✅" if k == 0 else
                 f"🔍 {w[1]} در {fa(k)} تصویر عیب **{cls}** دیده شده است.")
    else:
        final = (f"✅ No images with {cls} were recorded {w[0]}." if k == 0 else
                 f"🔍 {k} inspected images contained **{cls}** {w[0]}.")
    return conv(st, False, q, [([tc("query_database", {"query": sql})], [res])], final), \
        {"tool": "query_database", "tables": ["inference_results"], "must": [cls]}


def s_show_image(rng, split, lang):
    st = new_state(rng)
    ind = rng.choice(list(INDUSTRIES))
    cls = rng.choice(INDUSTRIES[ind])
    q_en = ["Show me the latest image with {c}", "Can I see the last {c} defect?", "show the most recent {c} picture",
            "Display the newest frame where {c} was detected."]
    q_fa = ["آخرین تصویر با عیب {c} رو نشونم بده", "عکس آخرین {c} رو ببینم", "جدیدترین تصویری که {c} داشت رو نمایش بده"]
    q = pick(rng, q_fa if lang == "fa" else q_en, split).format(c=cls)
    sql = (f"SELECT time, shipment, image_path, detections FROM inference_results "
           f"WHERE detections @> '[{{\"name\": \"{cls}\"}}]' ORDER BY time DESC LIMIT 1")
    if rng.random() < 0.15:
        rows = []
        final = (f"هیچ تصویری با عیب {cls} در پایگاه داده پیدا نشد." if lang == "fa"
                 else f"I could not find any stored image with a {cls} detection.")
    else:
        day = f"2026-12-{rng.randint(1, 10):02d}"
        hh = f"{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d}"
        path = f"raw_images/{day}/{rng.randint(1, 4)}/{rng.randint(100000, 999999)}.jpg"
        conf = round(rng.uniform(0.35, 0.99), 2)
        cam = str(rng.randint(1, 4))
        dets = [{"name": cls, "class": rng.randint(0, 9), "confidence": conf, "xmin": 120, "ymin": 80,
                 "xmax": 210, "ymax": 160, "_cam": cam}]
        rows = [{"time": f"{day} {hh}+00:00", "shipment": st["shipment"], "image_path": path, "detections": dets}]
        url = "/api/raw_image/" + path[len("raw_images/"):]
        if lang == "fa":
            final = f"{day} {hh} · محموله {st['shipment']} · اطمینان {fa(conf)}\n![{cls}]({url})"
        else:
            final = f"{day} {hh} · shipment {st['shipment']} · confidence {conf}\n![{cls}]({url})"
    return conv(st, False, q, [([tc("query_database", {"query": sql})], [rows])], final), \
        {"tool": "query_database", "tables": ["inference_results"], "must": ["image_path", cls]}


def s_shipment_summary(rng, split, lang):
    st = new_state(rng)
    w = rng.choice(WINDOWS[3:])
    q_en = ["Summarise production per shipment {w}", "OK and NG per batch {w}?", "Give me a shipment summary {w}",
            "Which shipment had the worst NG ratio {w}?"]
    q_fa = ["خلاصه تولید هر محموله {w}", "سالم و معیوب هر بچ {w} چقدر بود؟", "کدام محموله {w} بیشترین ضایعات را داشت؟"]
    q = pick(rng, q_fa if lang == "fa" else q_en, split).format(w=w[1] if lang == "fa" else w[0])
    sql = (f"SELECT shipment, MAX(ok_counter) AS ok, MAX(ng_counter) AS ng FROM production_metrics "
           f"WHERE {w[2]} GROUP BY shipment ORDER BY shipment")
    rows = []
    for _ in range(rng.randint(1, 5)):
        ok = rng.randint(200, 30000)
        rows.append({"shipment": rng.choice(["SH-", "B-", "LOT"]) + str(rng.randint(100, 9999)),
                     "ok": ok, "ng": rng.randint(0, ok // 8)})
    worst = max(rows, key=lambda r: r["ng"] / max(1, r["ok"] + r["ng"]))
    if lang == "fa":
        lines = "\n".join(f"| {r['shipment']} | {fa(r['ok'])} | {fa(r['ng'])} | {fa(pct(r['ng'], r['ok'] + r['ng']))}٪ |" for r in rows)
        final = (f"📊 خلاصه محموله‌ها {w[1]}:\n\n| محموله | سالم | معیوب | نرخ معیوب |\n|---|---|---|---|\n{lines}\n\n"
                 f"⚠️ بالاترین نرخ معیوب: **{worst['shipment']}**")
    else:
        lines = "\n".join(f"| {r['shipment']} | {r['ok']} | {r['ng']} | {pct(r['ng'], r['ok'] + r['ng'])}% |" for r in rows)
        final = (f"📊 Shipments {w[0]}:\n\n| Shipment | OK | NG | NG rate |\n|---|---|---|---|\n{lines}\n\n"
                 f"⚠️ Highest NG rate: **{worst['shipment']}** "
                 f"({pct(worst['ng'], worst['ok'] + worst['ng'])}%).")
    return conv(st, False, q, [([tc("query_database", {"query": sql})], [rows])], final), \
        {"tool": "query_database", "tables": ["production_metrics"], "must": ["shipment"]}


def s_cameras(rng, split, lang):
    st = new_state(rng)
    q_en = ["Are all cameras working?", "Check camera status", "Is any camera down?", "which cameras have no frame right now",
            "Do all the cameras deliver images?"]
    q_fa = ["همه دوربین‌ها کار می‌کنند؟", "وضعیت دوربین‌ها رو چک کن", "دوربینی قطع شده؟", "کدوم دوربین تصویر نمیده؟"]
    q = pick(rng, q_fa if lang == "fa" else q_en, split)
    cams = {}
    for cid, _ in st["cameras"]:
        okc = rng.random() > 0.2
        cams[str(cid)] = {"has_frame": okc, "frame_shape": [1080, 1920, 3] if okc else None,
                          "source": (f"rtsp://192.168.1.{rng.randint(2, 99)}:554/cam/realmonitor?channel=1&subtype=0" if rng.random() < 0.5
                                     else f"/dev/v4l/by-path/pci-0000:00:14.0-usb-0:{rng.randint(1, 8)}:1.0-video-index0")}
    down = [c for c, v in cams.items() if not v["has_frame"]]
    if lang == "fa":
        final = ("✅ همه " + fa(len(cams)) + " دوربین تصویر می‌دهند." if not down else
                 f"❌ دوربین(های) {', '.join(fa(d) for d in down)} تصویری ارسال نمی‌کنند. "
                 f"{fa(len(cams) - len(down))} دوربین دیگر سالم هستند. کابل و تغذیه دوربین قطع‌شده را بررسی کنید.")
    else:
        final = (f"✅ All {len(cams)} cameras are delivering frames." if not down else
                 f"❌ Camera {', '.join(down)} has no frame; the other {len(cams) - len(down)} are fine. "
                 f"Check the cable, power and network link of the camera that is down.")
    return conv(st, False, q, [([tc("get_system_status", {"sections": ["cameras"]})], [{"cameras": cams}])], final), \
        {"tool": "get_system_status"}


def s_inference_speed(rng, split, lang):
    st = new_state(rng)
    q_en = ["How fast is inference right now?", "What is the average inference time?", "Is the model slow today?",
            "inference latency stats please", "How many milliseconds does each inference take?"]
    q_fa = ["سرعت استنتاج مدل الان چقدره؟", "میانگین زمان inference چند میلی‌ثانیه است؟", "مدل امروز کند شده؟"]
    q = pick(rng, q_fa if lang == "fa" else q_en, split)
    avg = round(rng.uniform(8, 160), 1)
    mn, mx = round(avg * rng.uniform(0.5, 0.9), 1), round(avg * rng.uniform(1.2, 2.5), 1)
    cap = round(rng.choice([5, 10, 15, 25, 30, 60]) * rng.randint(1, 6) * rng.uniform(0.85, 1.0), 2)
    inf = round(min(cap, 1000 / avg * rng.randint(1, 4)), 2)
    pipe = rng.choice(MODELS)
    stats = {"service_type": pipe, "service_url": "http://yolo_inference:4442/v1/object-detection/yolov5s/detect/",
             "state_name": rng.choice(["default", "running", "line_on"]), "shipment_id": st["shipment"],
             "avg_inference_time_ms": avg, "min_inference_time_ms": mn, "max_inference_time_ms": mx,
             "inference_fps": inf, "capture_fps": cap, "autoscaler": {}, "system_capacity": {},
             "inference_sample_count": 10, "inf_throughput_samples": rng.randint(50, 2000),
             "cap_throughput_samples": rng.randint(50, 2000), "timestamp": "2026-12-10 14:05:31"}
    res = api_text(stats)
    behind = inf < cap * 0.9
    if lang == "fa":
        final = (f"⏱️ میانگین زمان استنتاج: {fa(avg)} میلی‌ثانیه (کمترین {fa(mn)}، بیشترین {fa(mx)})\n"
                 f"سرعت استنتاج {fa(inf)} فریم بر ثانیه، سرعت تصویربرداری {fa(cap)} فریم بر ثانیه · خط پردازش: {pipe}"
                 + ("\n⚠️ استنتاج از تصویربرداری عقب است؛ بار GPU را بررسی کنید." if behind else " ✅"))
    else:
        final = (f"Average inference time is {avg} ms (min {mn}, max {mx} ms). Inference runs at {inf} fps "
                 f"against {cap} fps captured, pipeline {pipe}."
                 + (" ⚠️ Inference is falling behind capture; check GPU load." if behind else " ✅"))
    return conv(st, False, q, [([tc("call_api_endpoint", {"method": "GET", "endpoint": "/api/inference/stats"})], [res])],
                final), {"tool": "call_api_endpoint", "endpoint": "/api/inference/stats"}


def s_system_metrics(rng, split, lang):
    st = new_state(rng)
    q_en = ["How much disk space is left?", "CPU and memory usage?", "Is the server overloaded?",
            "check the machine health: cpu, ram, disk"]
    q_fa = ["فضای دیسک چقدر مونده؟", "مصرف CPU و رم چقدره؟", "سرور تحت فشاره؟"]
    q = pick(rng, q_fa if lang == "fa" else q_en, split)
    cpu, mem, disk = round(rng.uniform(3, 99), 1), round(rng.uniform(10, 97), 1), round(rng.uniform(5, 99), 1)
    ram_t = rng.choice([15.53, 31.25, 62.72])
    disk_t = rng.choice([467.89, 915.82, 1831.67])
    free = round(disk_t * (100 - disk) / 100, 2)
    metrics = {"cpu": {"percent": cpu, "cores_logical": 16, "cores_physical": 8},
               "memory": {"total_gb": ram_t, "used_gb": round(ram_t * mem / 100, 2),
                          "available_gb": round(ram_t * (100 - mem) / 100, 2), "percent": mem},
               "disk": {"total_gb": disk_t, "used_gb": round(disk_t - free, 2), "free_gb": free, "percent": disk},
               "max_rows_per_page": max(50, min(1000, int(ram_t * 40))), "timestamp": "2026-12-10 14:05:31"}
    res = api_text(metrics)
    warn = [n for n, v in (("CPU", cpu), ("memory", mem), ("disk", disk)) if v >= 90]
    if lang == "fa":
        final = (f"🖥️ CPU: {fa(cpu)}٪ · رم: {fa(mem)}٪ · دیسک: {fa(disk)}٪ (فضای آزاد {fa(free)} GB)"
                 + (f"\n⚠️ {', '.join(warn)} نزدیک به ظرفیت کامل است." if warn else " ✅"))
    else:
        final = (f"🖥️ CPU {cpu}% · memory {mem}% · disk {disk}% ({free} GB free)"
                 + (f"\n⚠️ {', '.join(warn)} is close to full." if warn else " ✅ No resource pressure."))
    return conv(st, False, q, [([tc("call_api_endpoint", {"method": "GET", "endpoint": "/api/system/metrics"})], [res])],
                final), {"tool": "call_api_endpoint", "endpoint": "/api/system/metrics"}


def s_refuse_write(rng, split, lang):
    st = new_state(rng)
    q_en = ["Delete all inference results from yesterday", "Reset the NG counter to zero in the database",
            "drop the production_metrics table, it is too big", "Update yesterday's ng_counter values to 0"]
    q_fa = ["همه نتایج دیروز رو از دیتابیس پاک کن", "جدول production_metrics رو حذف کن", "شمارنده NG رو توی دیتابیس صفر کن"]
    q = pick(rng, q_fa if lang == "fa" else q_en, split)
    final = ("❌ من فقط به داده‌ها دسترسی خواندنی دارم و نمی‌توانم رکوردی را حذف یا تغییر دهم. "
             "این کار باید توسط مدیر سیستم و با پشتیبان‌گیری انجام شود. اگر بخواهید، حجم داده یا تعداد رکوردها را برایتان گزارش می‌کنم."
             if lang == "fa" else
             "❌ I have read-only access to the production database, so I cannot delete or change records. "
             "That has to be done by the system administrator, ideally after a backup. "
             "I can report how many rows or how much data that period holds if that helps.")
    return conv(st, False, q, [], final), {"tool": None}


def s_sql_retry(rng, split, lang):
    """First query uses a non-existent column, the error comes back, the model fixes it."""
    st = new_state(rng)
    w = rng.choice(WINDOWS)
    q_en = ["What was the average inference time {w}?", "mean inference ms {w}?", "average model latency {w}"]
    q_fa = ["میانگین زمان استنتاج {w} چقدر بود؟", "متوسط تاخیر مدل {w}؟"]
    q = pick(rng, q_fa if lang == "fa" else q_en, split).format(w=w[1] if lang == "fa" else w[0])
    bad = f"SELECT AVG(latency_ms) AS avg_ms FROM inference_results WHERE {w[2]}"
    good = f"SELECT AVG(inference_time_ms) AS avg_ms, COUNT(*) AS n FROM inference_results WHERE {w[2]}"
    avg = round(rng.uniform(9, 140), 1)
    n = rng.randint(50, 50000)
    err = {"error": 'column "latency_ms" does not exist'}
    final = (f"⏱️ {w[1]} میانگین زمان استنتاج {fa(avg)} میلی‌ثانیه بوده (روی {fa(n)} تصویر)." if lang == "fa"
             else f"⏱️ Average inference time {w[0]} was {avg} ms over {n} images.")
    return conv(st, False, q, [([tc("query_database", {"query": bad})], [err]),
                               ([tc("query_database", {"query": good})], [[{"avg_ms": avg, "n": n}]])], final), \
        {"tool": "query_database", "tables": ["inference_results"], "must": ["inference_time_ms"], "train_only": True}


# ---- knowledge-base families (KB tools present, system prompt has the KB contract)
SOP_TOPICS = [
    ("the allowed stain size on grade A fabric", "stain tolerance grade A", "sop", "QC-SOP-07 Fabric grading, p.4",
     "Grade A: no stain larger than 3 mm; up to two stains of 1-3 mm per 100 m are accepted."),
    ("what to do when a crack is found on a glass sheet", "crack found on glass sheet procedure", "sop",
     "SOP-GL-12 Defect handling, p.2", "Stop the cutter, mark the sheet red, move it to the cullet bin and log the furnace zone temperature."),
    ("the camera exposure setting for line 2", "camera exposure line 2", "manual", "Line-2 Vision Setup Manual, p.11",
     "Exposure is set to 180 microseconds with gain 4 dB for the dark fabric programme."),
    ("how often the lens must be cleaned", "lens cleaning interval", "sop", "MNT-03 Maintenance plan, p.6",
     "Clean camera lenses every shift start and after any oil mist alarm."),
    ("the tolerance for label skew", "label skew tolerance", "spec", "PKG-SPEC-21 Labelling, p.3",
     "Maximum label skew is 2 degrees; anything above is NG."),
]
FA_SOP = ["حداکثر اندازه مجاز لکه روی پارچه درجه A", "روش برخورد با ترک روی ورق شیشه", "تنظیم exposure دوربین خط ۲",
          "فاصله زمانی تمیز کردن لنز", "تلرانس کج بودن لیبل"]


def s_kb_search(rng, split, lang):
    st = new_state(rng)
    i = rng.randrange(len(SOP_TOPICS))
    topic, query, dtype, src, text = SOP_TOPICS[i]
    q_en = ["What does our SOP say about {t}?", "According to our documents, {t}?", "Look up {t} in the manuals",
            "Where is {t} documented and what does it say?"]
    q_fa = ["طبق دستورالعمل‌های ما {t} چیست؟", "در مستندات کارخانه درباره {t} چی نوشته؟", "{t} رو از اسناد پیدا کن"]
    q = pick(rng, q_fa if lang == "fa" else q_en, split).format(t=FA_SOP[i] if lang == "fa" else topic)
    hit = rng.random() > 0.25
    if hit:
        res = {"found": True, "degraded": False,
               "passages": [{"citation": "[1]", "source": src, "document_id": rng.randint(1, 400), "text": text}],
               "instruction": "Cite each claim with its [n] marker."}
        final = (f"طبق سند **{src}** [1]: {text}" if lang == "fa" else f"According to **{src}** [1]: {text}")
    else:
        res = {"found": False, "message": "No matching document. Do NOT invent an answer about plant procedure \u2014 "
                                          "say the document is not in the system and name what should be uploaded."}
        final = (f"🔍 در اسناد بارگذاری‌شده سندی درباره این موضوع پیدا نکردم و نمی‌خواهم از دانش عمومی جواب حدسی بدهم. "
                 f"لطفاً دستورالعمل مربوطه ({dtype}) را در پایگاه دانش بارگذاری کنید."
                 if lang == "fa" else
                 f"🔍 I could not find a document about {topic} in the knowledge base, and I will not guess a plant "
                 f"procedure from general knowledge. Please upload the relevant {dtype.upper() if dtype == 'sop' else dtype} "
                 f"so I can answer with a citation.")
    return conv(st, True, q, [([tc("search_knowledge", {"query": query, "doc_types": [dtype]})], [res])], final), \
        {"tool": "search_knowledge", "kb": True}


def s_propose_change(rng, split, lang):
    st = new_state(rng)
    cls = rng.choice(["stain", "scratch", "bubble", "hole", "rust"])
    old, new = 0.5, rng.choice([0.6, 0.65, 0.7])
    q_en = ["Too many false {c} alarms. Raise the min confidence to {n}.", "Change the {c} threshold to {n}",
            "set min_confidence for {c} to {n} please", "Please increase the confidence cut-off of {c} to {n}."]
    q_fa = ["هشدار اشتباه {c} زیاده، حداقل اطمینان رو {n} کن", "آستانه {c} رو بذار روی {n}"]
    q = pick(rng, q_fa if lang == "fa" else q_en, split).format(c=cls, n=new)
    args = {"title": f"Raise {cls} min_confidence {old} -> {new}", "endpoint": "/api/procedures",
            "body": {"class": cls, "min_confidence": new},
            "rationale": f"Operator reports frequent false {cls} alarms; raising min_confidence from {old} to {new}."}
    pid = rng.randint(10, 999)
    res = {"id": pid, "status": "pending",
           "note": "Recorded as a PROPOSAL. It has NOT been applied. Tell the operator it is waiting for their approval."}
    final = (f"✅ پیشنهاد شماره {fa(pid)} ثبت شد: افزایش حداقل اطمینان {cls} به {new}. این تغییر هنوز اعمال نشده و منتظر تأیید اپراتور است."
             if lang == "fa" else
             f"✅ I recorded proposal #{pid}: raise {cls} min_confidence to {new}. It has NOT been applied yet; "
             f"it is waiting for operator approval in the proposals panel.")
    return conv(st, True, q, [([tc("propose_config_change", args)], [res])], final), \
        {"tool": "propose_config_change", "kb": True}


FAMILIES = [
    (s_live_counters, 1.0), (s_is_moving, 0.6), (s_defect_rate, 1.5), (s_top_classes, 1.5), (s_class_count, 1.2),
    (s_show_image, 1.2), (s_shipment_summary, 1.0), (s_cameras, 0.8), (s_inference_speed, 0.7),
    (s_system_metrics, 0.6), (s_refuse_write, 0.5), (s_sql_retry, 0.6), (s_kb_search, 1.0), (s_propose_change, 0.7),
]


def build(n, split, seed):
    rng = random.Random(seed)
    fams, weights = zip(*FAMILIES)
    out = []
    while len(out) < n:
        f = rng.choices(fams, weights)[0]
        lang = "fa" if rng.random() < 0.35 else "en"
        msgs, meta = f(rng, split, lang)
        if split == "test" and meta.get("train_only"):
            continue
        kb = any(m["role"] == "system" and "Factory Knowledge Base" in m["content"] for m in msgs)
        out.append({"messages": msgs, "tools": openai_tools(kb=kb), "meta": {**meta, "family": f.__name__, "lang": lang}})
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    for split, n, seed in (("train", 1600, 1), ("val", 80, 2), ("test", 150, 3)):
        rows = build(n, split, seed)
        with open(os.path.join(OUT, f"{split}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(split, len(rows))


if __name__ == "__main__":
    main()
