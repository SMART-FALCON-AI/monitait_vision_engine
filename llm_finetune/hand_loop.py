"""
The production tool loop (the OpenAI-compatible "chatgpt" branch of call_ai_model in
vision_engine/routers/ai.py), copied without the FastAPI/async parts so it can be benchmarked
against the LangGraph agent on the same model, tools and recorded data.

Kept identical on purpose: 5 model calls max, tool_choice "auto", tool results appended as
role=tool messages, same give-up text. If ai.py changes, change this to match.
"""
import json

import openai

import mve_prompt
from langgraph_agent import MAX_MODEL_CALLS, MAX_ROUNDS_TEXT


def run(base_url, model_id, system_prompt, user_query, executor, kb=False, max_tokens=1024, api_key="ollama"):
    client = openai.OpenAI(api_key=api_key, base_url=base_url, timeout=180.0, max_retries=1)
    tools_param = mve_prompt.openai_tools(kb)
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_query}]
    for _ in range(MAX_MODEL_CALLS):
        response = client.chat.completions.create(model=model_id, messages=messages, max_tokens=max_tokens,
                                                  tools=tools_param, tool_choice="auto", temperature=0)
        message = response.choices[0].message
        tool_calls = list(message.tool_calls or [])
        if not tool_calls:
            out = message.content or ""
            if response.choices[0].finish_reason == "length":
                out += "\n\n[answer cut at the length limit]"
            return out
        messages.append({"role": "assistant", "content": message.content or None,
                         "tool_calls": [{"id": tc.id or f"call_{i}", "type": "function",
                                         "function": {"name": tc.function.name,
                                                      "arguments": tc.function.arguments}}
                                        for i, tc in enumerate(tool_calls)]})
        for i, tc in enumerate(tool_calls):
            try:
                args = json.loads(tc.function.arguments or "{}")
            except Exception:
                args = {}
            messages.append({"role": "tool", "tool_call_id": tc.id or f"call_{i}",
                             "content": executor(tc.function.name, args)})
    return MAX_ROUNDS_TEXT
