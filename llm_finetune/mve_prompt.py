"""
Pull the assistant's real system prompt and tool list out of vision_engine/routers/ai.py,
so the training data always matches what the model sees in production.

No MVE imports are executed: the two pieces are cut out of the source text and evaluated
with small stubs (Redis values, camera list, inference URL).
"""
import ast
import os
import re
from datetime import datetime

AI_PY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "vision_engine", "routers", "ai.py")


def _source():
    with open(AI_PY, encoding="utf-8") as f:
        return f.read()


def _fn_source(src, name):
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(src, node)
    raise KeyError(name)


def get_tools(kb=False):
    """The tool list exactly as get_ai_tools() builds it (core 4, plus the KB tools if kb)."""
    src = _source()
    ns = {"kb_available": (lambda: kb), "kb_federated_tools": (lambda: [])}
    exec(_fn_source(src, "get_ai_tools"), ns)
    return ns["get_ai_tools"]()


def openai_tools(kb=False):
    """Same tools in the OpenAI / HF chat-template shape (what the chatgpt branch sends)."""
    return [{"type": "function",
             "function": {"name": t["name"], "description": t["description"],
                          "parameters": t["input_schema"]}} for t in get_tools(kb)]


def knowledge_section():
    src = _source()
    m = re.search(r'KNOWLEDGE_PROMPT_SECTION = """(.*?)"""', src, re.S)
    return m.group(1)


class _Cfg:
    def __init__(self, url):
        self.YOLO_INFERENCE_URL = url


def system_prompt(state, kb=False, now=None):
    """Render query_ai()'s f-string system prompt with the given live state.

    state: dict with encoder, ok_counter, ng_counter, shipment, is_moving, downtime_seconds,
           cameras (list of (id, active_bool)), yolo_url
    """
    src = _source()
    body = re.search(r'system_prompt = f"""(You are a powerful AI assistant.*?)"""', src, re.S).group(1)
    now = now or datetime(2026, 12, 10, 14, 0, 0)

    class _DT:
        @staticmethod
        def now():
            return now

    def _r_get(key, default="N/A"):
        v = state.get(key)
        return default if v is None else str(v)

    cams = state.get("cameras") or []
    camera_info = "; ".join(f"Camera {cid}: {'active' if ok else 'no frame'}" for cid, ok in cams) or "No cameras"
    ns = {"datetime": _DT, "_r_get": _r_get, "camera_info": camera_info,
          "_cfg": _Cfg(state.get("yolo_url", "http://yolo_inference:4442/v1/object-detection/yolov5s/detect/"))}
    text = eval('f"""' + body + '"""', ns)
    if kb:
        text += knowledge_section()
    return text


if __name__ == "__main__":
    st = {"encoder": 152340, "ok_counter": 8121, "ng_counter": 143, "shipment": "SH-1142",
          "is_moving": "true", "downtime_seconds": 310, "cameras": [(1, True), (2, True)]}
    p = system_prompt(st, kb=True)
    print(p[:400], "...", len(p), "chars")
    print([t["name"] for t in get_tools(kb=True)])
