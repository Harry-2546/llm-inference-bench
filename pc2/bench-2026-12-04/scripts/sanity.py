import json, sys, time, urllib.request
B = sys.argv[1]
def post(body):
    r = urllib.request.Request(B + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time(); j = json.loads(urllib.request.urlopen(r, timeout=300).read()); return j, time.time() - t
j, s = post({"model": "vllm/qwen3.8-flash-next", "messages": [{"role": "user", "content": "What is 17*23? Answer with the number only."}], "max_tokens": 400})
m = j["choices"][0]["message"]; print("math:", repr((m.get("content") or "").strip()[-40:]), f"{s:.1f}s", j["usage"])
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Get weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
j, s = post({"model": "vllm/qwen3.8-flash-next", "messages": [{"role": "user", "content": "What's the weather in Boston? Use the tool."}], "tools": tools, "max_tokens": 600})
m = j["choices"][0]["message"]; print("tool:", j["choices"][0]["finish_reason"], [(c["function"]["name"], c["function"]["arguments"]) for c in (m.get("tool_calls") or [])], f"{s:.1f}s")
