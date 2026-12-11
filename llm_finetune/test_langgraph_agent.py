"""Offline tests for langgraph_agent.py with a scripted fake model (no GPU, no Ollama).

Run: python -m pytest -q test_langgraph_agent.py   (or just: python test_langgraph_agent.py)
"""
import json

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

import langgraph_agent as A


class ScriptedModel(GenericFakeChatModel):
    """Returns the scripted replies in order and remembers what it was shown."""
    seen: list = []

    def bind_tools(self, tools, **kw):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kw):
        self.seen.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kw)


def call(name, args, cid="c1"):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": cid}])


def make(replies, executor):
    llm = ScriptedModel(messages=iter(replies))
    llm.seen = []
    bot = A.Assistant(llm, executor, state={}, kb=True)
    return bot, llm


def test_tool_round_trip_and_memory():
    log = []
    ex = lambda n, a: (log.append((n, a)), json.dumps({"ok_counter": "120", "ng_counter": "3"}))[1]
    bot, llm = make([call("get_redis_data", {"keys": ["ok_counter", "ng_counter"]}),
                     AIMessage("OK 120, NG 3"),
                     AIMessage("Same shipment, nothing new.")], ex)
    r = bot.ask("op1", "ok and ng now?")
    assert r == {"status": "done", "answer": "OK 120, NG 3"}
    assert log == [("get_redis_data", {"keys": ["ok_counter", "ng_counter"]})]
    r = bot.ask("op1", "and the shipment?")
    # second question in the same thread: the model saw the first exchange (memory)
    texts = [m.content for m in llm.seen[-1]]
    assert "ok and ng now?" in texts and "OK 120, NG 3" in texts and "and the shipment?" in texts


def test_threads_are_separate():
    bot, llm = make([AIMessage("a"), AIMessage("b")], lambda n, a: "{}")
    bot.ask("op1", "first operator")
    bot.ask("op2", "second operator")
    texts = [m.content for m in llm.seen[-1]]
    assert "first operator" not in texts


def test_approval_pause_then_approve():
    log = []
    ex = lambda n, a: (log.append(n), json.dumps({"id": 7, "status": "pending"}))[1]
    args = {"title": "Raise stain to 0.7", "endpoint": "/api/procedures", "body": {"min_confidence": 0.7},
            "rationale": "false alarms"}
    bot, _ = make([call("propose_config_change", args), AIMessage("Proposal 7 recorded.")], ex)
    r = bot.ask("op1", "raise stain to 0.7")
    assert r["status"] == "needs_approval" and r["proposal"]["args"] == args
    assert log == []                                   # nothing ran before approval
    r = bot.approve("op1", True)
    assert r == {"status": "done", "answer": "Proposal 7 recorded."} and log == ["propose_config_change"]


def test_approval_rejected_runs_nothing():
    log = []
    bot, llm = make([call("propose_config_change", {"title": "x", "endpoint": "/api/x", "body": {}, "rationale": "y"}),
                     AIMessage("Understood, nothing was changed.")], lambda n, a: log.append(n) or "{}")
    bot.ask("op1", "change it")
    r = bot.approve("op1", False)
    assert r["answer"] == "Understood, nothing was changed." and log == []
    assert "did not approve" in llm.seen[-1][-1].content


def test_max_model_calls():
    replies = [call("get_redis_data", {"keys": ["is_moving"]}, f"c{i}") for i in range(A.MAX_MODEL_CALLS + 2)]
    bot, llm = make(replies, lambda n, a: "{}")
    r = bot.ask("op1", "loop forever")
    assert r["answer"] == A.MAX_ROUNDS_TEXT and len(llm.seen) == A.MAX_MODEL_CALLS
    # the cap is per question, not per thread
    bot2, llm2 = make([AIMessage("one"), call("get_redis_data", {"keys": ["x"]}), AIMessage("two")], lambda n, a: "{}")
    bot2.ask("op1", "q1")
    assert bot2.ask("op1", "q2")["answer"] == "two"


def test_replay_executor():
    row = {"messages": [{"role": "system", "content": ""}, {"role": "user", "content": "q"},
                        {"role": "assistant", "content": "", "tool_calls": [
                            {"type": "function", "function": {"name": "query_database", "arguments": {}}}]},
                        {"role": "tool", "content": "[1]"},
                        {"role": "assistant", "content": "", "tool_calls": [
                            {"type": "function", "function": {"name": "query_database", "arguments": {}}}]},
                        {"role": "tool", "content": "[2]"},
                        {"role": "assistant", "content": "done"}]}
    ex = A.ReplayExecutor(row)
    assert ex("get_redis_data", {}).startswith('{"error"')
    assert ex("query_database", {}) == "[1]" and ex("query_database", {}) == "[2]"
    assert "error" in ex("query_database", {})


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
