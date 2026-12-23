"""Read MiniCPM5's tool calls ourselves instead of through llama-server.

MiniCPM5 writes list arguments the Python way, ['Mia', 'Tom']. llama-server b13368 only lets it write JSON there, so the
model has to leave the text it prefers and sometimes sends an empty list. Here the model writes freely, and both
notations are accepted. Start llama-server with --special, which keeps the <function> and <param> marks in the text.
"""

import ast
import json
import re

CALL = re.compile(r'<function name="([^"]+)">(.*?)</function>', re.S)
PARAMETER = re.compile(r'<param name="([^"]+)">(.*?)</param>', re.S)


def read_value(text, kind):
    text = text.strip("\n")
    if text.startswith("<![CDATA[") and text.endswith("]]>"):
        text = text[len("<![CDATA["):-len("]]>")]
    if kind == "string":
        return text
    for read in (json.loads, ast.literal_eval):
        try:
            return read(text.strip())
        except (ValueError, SyntaxError):
            continue
    return text


def read_reply(text, tools):
    """Turn raw model text into an OpenAI-style assistant message."""
    thinking, mark, rest = text.partition("</think>")
    if not mark:
        thinking, rest = text, ""
    kinds = {tool["function"]["name"]: {key: value.get("type") for key, value in tool["function"]["parameters"]["properties"].items()} for tool in tools}
    calls = []
    for number, (name, inner) in enumerate(CALL.findall(rest)):
        arguments = {key: read_value(value, kinds.get(name, {}).get(key)) for key, value in PARAMETER.findall(inner)}
        calls.append({"id": f"call-{number}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}})
    content = CALL.sub("", rest).replace("<|im_end|>", "").strip()
    return {"role": "assistant", "content": content, "reasoning_content": thinking.strip(), "tool_calls": calls}


def complete(post, url, body):
    """Same input and output as llama-server's /v1/chat/completions, for the fields that agent_check.py uses."""
    tools = body.get("tools", [])
    prompt = post(f"{url}/apply-template", {"messages": body["messages"], **({"tools": tools} if tools else {})})["prompt"]
    sampling = {key: value for key, value in body.items() if key not in ("messages", "tools", "max_tokens")}
    reply = post(f"{url}/completion", {"prompt": prompt, "n_predict": body["max_tokens"], "cache_prompt": True, "stop": ["<|im_end|>"], **sampling})
    if reply is None:
        return None
    message = read_reply(reply["content"].removeprefix("<think>"), tools)
    return {"choices": [{"message": message, "finish_reason": "length" if reply["stop_type"] == "limit" else "stop"}], "timings": reply["timings"]}
