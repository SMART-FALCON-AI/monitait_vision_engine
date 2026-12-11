"""
LangGraph version of the MVE assistant (a separate module; production still uses the loop in
vision_engine/routers/ai.py).

Graph:
    START -> model -> (tool calls?) -> tools -> model -> ... -> END
              |                                   max 5 model calls, same cap as production
              +-- no tool calls -> END (final answer)

What LangGraph adds over the hand-written loop:
  * Memory: a checkpointer stores each conversation under a thread_id (one per operator), so
    "and yesterday?" after "how many scratches today?" keeps its context.
  * Human-in-the-loop: before propose_config_change runs, the graph calls interrupt(). The run
    pauses, the checkpoint is saved, and it only continues when someone resumes it with
    Command(resume={"approved": True|False}).

Tools: the schemas are MVE's own (get_ai_tools() in ai.py, cut out by mve_prompt.py) wrapped as
LangChain StructuredTools. What a tool call DOES is pluggable:
  * MVEExecutor    - calls routers.ai.execute_tool inside the MVE container (real DB, Redis, API).
  * ReplayExecutor - returns the recorded results of a test conversation, so different loops and
                     models can be compared on identical data without a live plant.

Model: any OpenAI-compatible endpoint through ChatOpenAI(base_url=...), e.g. Ollama at
http://localhost:11434/v1 serving the fine-tuned model or the base model.
"""
import json
import operator
from typing import Annotated, Callable, Optional, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt

import mve_prompt

MAX_MODEL_CALLS = 5                       # production: max_iterations = 5
APPROVAL_TOOLS = {"propose_config_change"}
MAX_ROUNDS_TEXT = "Maximum iterations reached. Please simplify your query."   # same text as ai.py


# ---------------------------------------------------------------- executors
class MVEExecutor:
    """Run tools exactly as production does. Only works inside the MVE container (/code on sys.path)."""

    def __init__(self, watcher_instance=None):
        from routers.ai import execute_tool   # noqa: imported lazily, needs the MVE runtime
        self._run = execute_tool
        self.watcher = watcher_instance

    def __call__(self, name, args):
        return self._run(name, args, watcher_instance=self.watcher)


class ReplayExecutor:
    """Answer tool calls from a recorded conversation (a row of data/test.jsonl).

    The k-th call of tool X gets the k-th recorded result of tool X. A call the recording has no
    answer for gets an error, the same way a wrong tool would fail to help in the plant.
    """

    def __init__(self, row):
        self.queue = []
        pending = []
        for m in row["messages"]:
            if m["role"] == "assistant" and m.get("tool_calls"):
                pending = [c["function"]["name"] for c in m["tool_calls"]]
            elif m["role"] == "tool" and pending:
                self.queue.append([pending.pop(0), m["content"]])
        self.calls = []

    def __call__(self, name, args):
        self.calls.append({"name": name, "args": args})
        for i, (n, content) in enumerate(self.queue):
            if n == name:
                self.queue.pop(i)
                return content
        return json.dumps({"error": f"no recorded result for {name} in this test case"})


# ---------------------------------------------------------------- tools
def make_tools(executor: Callable[[str, dict], str], kb: bool = False):
    """MVE's tool schemas as LangChain tools whose body is executor(name, args)."""
    tools = []
    for t in mve_prompt.get_tools(kb):
        name = t["name"]
        tools.append(StructuredTool.from_function(
            func=(lambda _n=name, **kw: executor(_n, kw)),
            name=name, description=t["description"], args_schema=t["input_schema"]))
    return tools


# ---------------------------------------------------------------- graph
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    system: str                                  # MVE system prompt with live plant state
    model_calls: Annotated[int, operator.add]


def build_graph(llm: ChatOpenAI, tools, checkpointer=None, approval_tools=APPROVAL_TOOLS):
    by_name = {t.name: t for t in tools}
    bound = llm.bind_tools(tools)

    def model(state: AgentState):
        reply = bound.invoke([SystemMessage(state["system"])] + state["messages"])
        return {"messages": [reply], "model_calls": 1}

    def route(state: AgentState):
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            if state["model_calls"] >= MAX_MODEL_CALLS:
                return "give_up"
            return "tools"
        return END

    def tools_node(state: AgentState):
        out = []
        for call in state["messages"][-1].tool_calls:
            name, args = call["name"], call.get("args") or {}
            if name not in by_name:
                result = json.dumps({"error": f"Unknown tool: {name}"})
            elif name in approval_tools:
                # Pause here. The caller sees the proposal in result["__interrupt__"] and resumes
                # with Command(resume={"approved": bool, "note": str}).
                decision = interrupt({"tool": name, "args": args})
                if decision and decision.get("approved"):
                    result = by_name[name].invoke(args)
                else:
                    result = json.dumps({"rejected": True,
                                         "note": (decision or {}).get("note") or
                                         "The operator did not approve this change. Nothing was recorded."})
            else:
                result = by_name[name].invoke(args)
            out.append(ToolMessage(content=str(result), tool_call_id=call["id"], name=name))
        return {"messages": out}

    def give_up(state: AgentState):
        return {"messages": [AIMessage(MAX_ROUNDS_TEXT)]}

    g = StateGraph(AgentState)
    g.add_node("model", model)
    g.add_node("tools", tools_node)
    g.add_node("give_up", give_up)
    g.add_edge(START, "model")
    g.add_conditional_edges("model", route, {"tools": "tools", "give_up": "give_up", END: END})
    g.add_edge("tools", "model")
    g.add_edge("give_up", END)
    return g.compile(checkpointer=checkpointer or MemorySaver())


def make_llm(base_url: str, model: str, api_key: str = "ollama", max_tokens: int = 1024):
    return ChatOpenAI(base_url=base_url, model=model, api_key=api_key, temperature=0,
                      max_tokens=max_tokens, timeout=180, max_retries=1)


# ---------------------------------------------------------------- convenience API
class Assistant:
    """ask() one question in an operator's thread; approve() / reject() a paused proposal."""

    def __init__(self, llm, executor, state: Optional[dict] = None, kb: bool = False, checkpointer=None):
        self.graph = build_graph(llm, make_tools(executor, kb), checkpointer)
        self.system = mve_prompt.system_prompt(state or {}, kb=kb)

    def _cfg(self, thread_id):
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": 4 * MAX_MODEL_CALLS + 4}

    def ask(self, thread_id: str, question: str):
        from langchain_core.messages import HumanMessage
        snap = self.graph.get_state(self._cfg(thread_id))
        # model_calls counts per question: reset it by adding minus the running total
        prev = (snap.values or {}).get("model_calls", 0) if snap else 0
        res = self.graph.invoke({"messages": [HumanMessage(question)], "system": self.system,
                                 "model_calls": -prev}, self._cfg(thread_id))
        return self._result(res, thread_id)

    def approve(self, thread_id: str, approved: bool = True, note: str = ""):
        res = self.graph.invoke(Command(resume={"approved": approved, "note": note}), self._cfg(thread_id))
        return self._result(res, thread_id)

    def _result(self, res, thread_id):
        # A paused run shows up as a pending task carrying the interrupt payload in the checkpoint
        # (newer LangGraph also returns it under res["__interrupt__"]).
        snap = self.graph.get_state(self._cfg(thread_id))
        for task in snap.tasks:
            if task.interrupts:
                return {"status": "needs_approval", "proposal": task.interrupts[0].value}
        return {"status": "done", "answer": res["messages"][-1].content}


if __name__ == "__main__":
    # Small interactive demo against a replayed or live endpoint:
    #   python langgraph_agent.py http://host.docker.internal:11434/v1 mve-assistant
    import sys
    base, name = sys.argv[1], sys.argv[2]
    bot = Assistant(make_llm(base, name), lambda n, a: json.dumps({"error": "demo mode: no plant attached"}))
    while True:
        q = input("operator> ").strip()
        if not q:
            break
        r = bot.ask("demo-operator", q)
        while r["status"] == "needs_approval":
            ok = input(f"approve {json.dumps(r['proposal'], ensure_ascii=False)}? [y/N] ").lower() == "y"
            r = bot.approve("demo-operator", ok)
        print(r["answer"])
