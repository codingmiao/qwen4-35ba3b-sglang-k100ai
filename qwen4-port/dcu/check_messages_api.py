#!/usr/bin/env python3
"""容器里跑（也可以宿主机跑）：按真实 agent 客户端请求里出现的字段形状逐项测 /v1/messages。
用法: python3 -u check_messages_api.py <port> <model>
应该全是 HTTP 200；流式的最后一个 message_delta 里 usage 要带 input_tokens / output_tokens（命中缓存时还有 cache_read_input_tokens）——
有的 API 网关统计用量只读这里。有不对的最后一行会写出来，退出码 1。"""
import json, sys, time, urllib.request, urllib.error
BAD = []
PORT, MODEL = sys.argv[1], sys.argv[2]
H = {"content-type": "application/json", "x-api-key": "x", "anthropic-version": "2023-06-01",
     "anthropic-beta": "context-1m-2025-08-07,interleaved-thinking-2025-05-14"}


def run(tag, extra, msgs=None, stream=True, max_tokens=48):
    b = {"model": MODEL, "max_tokens": max_tokens, "stream": stream, "messages": msgs or [{"role": "user", "content": "1+1 等于几，只回答数字"}],
         "metadata": {"user_id": "test"}, "temperature": 1}
    b.update(extra)
    t = time.time()
    try:
        r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:" + PORT + "/v1/messages", data=json.dumps(b).encode(), headers=H), timeout=600)
        st, raw = r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        st, raw = e.code, e.read().decode("utf-8", "replace")
    note = ""
    if st == 200 and stream:
        ev, txt, think, usage, err = {}, "", "", None, None
        ustart = None   # message_start 里的；usage 是最后一个 message_delta 里的（网关读的就是这个）
        for line in raw.splitlines():
            if line.startswith("event: "):
                ev[line[7:]] = ev.get(line[7:], 0) + 1
            if not line.startswith("data: "):
                continue
            try:
                j = json.loads(line[6:])
            except Exception:
                continue
            d = j.get("delta") or {}
            if j.get("type") == "content_block_start" and (j.get("content_block") or {}).get("type") == "thinking":
                think += (j["content_block"].get("thinking") or "")
            if d.get("type") == "text_delta":
                txt += d["text"]
            if d.get("type") == "thinking_delta":
                think += d["thinking"]
            if j.get("type") == "error":
                err = j.get("error")
            if j.get("usage") and j.get("type") == "message_delta":
                usage = j["usage"]
            if j.get("type") == "message_start":
                ustart = (j.get("message") or {}).get("usage")
        note = "ev=%s text=%r think=%d字 usage=%s err=%s" % (json.dumps(ev, ensure_ascii=False), txt[:40], len(think),
              json.dumps(usage, ensure_ascii=False)[:260] if usage else None, err)
        need = ["input_tokens", "output_tokens"]
        if ustart and ustart.get("cache_read_input_tokens"):
            need.append("cache_read_input_tokens")
        lack = [k for k in need if not (usage or {}).get(k)]
        if st == 200 and (err or lack or ev.get("message_delta") != 1):
            BAD.append("%s：message_delta 的 usage 缺 %s（start=%s delta=%s err=%s）" % (tag, lack, json.dumps(ustart), json.dumps(usage), err))
    else:
        note = raw[:330].replace("\n", " ")
        if st == 200 and not stream:
            u = (json.loads(raw) if raw.lstrip().startswith("{") else {}).get("usage") or {}
            if not u.get("input_tokens") or u.get("output_tokens") is None:
                BAD.append("%s：非流式的 usage 缺输入或输出（%s）" % (tag, json.dumps(u)))
    if st != 200:
        BAD.append("%s：HTTP %s" % (tag, st))
    print("%-46s HTTP %s %5.2fs  %s" % (tag, st, time.time() - t, note))


TOOLS = [{"name": "get_weather", "description": "查天气", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]
AD = {"thinking": {"type": "adaptive", "display": "updates"}, "output_config": {"effort": "medium"}}
run("a adaptive+updates+effort medium（最常见）", AD)
run("b adaptive（无 display）", {"thinking": {"type": "adaptive"}, "output_config": {"effort": "medium"}})
run("c disabled", {"thinking": {"type": "disabled"}})
run("d disabled + effort medium", {"thinking": {"type": "disabled"}, "output_config": {"effort": "medium"}})
run("e adaptive+updates+effort high", {"thinking": {"type": "adaptive", "display": "updates"}, "output_config": {"effort": "high"}})
run("f a + format json_schema", {"thinking": {"type": "adaptive", "display": "updates"}, "output_config": {"effort": "medium", "format": {"type": "json_schema", "schema": {"type": "object", "properties": {"title": {"type": "string"}}, "required": ["title"]}}}})
run("g a + context_management", {"thinking": {"type": "adaptive", "display": "updates"}, "output_config": {"effort": "medium"}, "context_management": {"edits": [{"type": "clear_tool_uses_20250919", "trigger": {"type": "input_tokens", "value": 150000}, "keep": {"type": "tool_uses", "value": 3}, "clear_at_least": {"type": "tool_uses", "value": 0}, "exclude_tools": []}]}})
run("h a + tools + system 列表 + tool_choice auto", {"thinking": {"type": "adaptive", "display": "updates"}, "output_config": {"effort": "medium"}, "tools": TOOLS, "tool_choice": {"type": "auto"}, "system": [{"type": "text", "text": "回答尽量短", "cache_control": {"type": "ephemeral"}}]},
    msgs=[{"role": "user", "content": [{"type": "text", "text": "北京今天天气", "cache_control": {"type": "ephemeral"}}]}], max_tokens=200)
run("i a + 非流式", AD, stream=False)
run("j a + top_k / top_p / stop_sequences", {"thinking": {"type": "adaptive", "display": "updates"}, "output_config": {"effort": "medium"}, "top_k": 20, "top_p": 0.95, "stop_sequences": ["\n\nHuman"]})
run("k a + 多轮（带 thinking 历史 + tool_use/tool_result）", AD, max_tokens=120, msgs=[
    {"role": "user", "content": "北京天气"},
    {"role": "assistant", "content": [{"type": "thinking", "thinking": "先查", "signature": "abc"}, {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "北京"}}]},
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": [{"type": "text", "text": "晴 5 度"}]}]}])
run("l a + tool_result is_error + tool_reference", {"thinking": {"type": "adaptive", "display": "updates"}, "output_config": {"effort": "medium"}}, max_tokens=120, msgs=[
    {"role": "user", "content": "读 foo.py"},
    {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_1", "name": "Read", "input": {"file_path": "foo.py"}}]},
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "is_error": True, "content": [{"type": "text", "text": "找不到"}, {"type": "tool_reference", "tool_name": "foo.py"}]}]}])
run("m a + 裸 <|image_pad|>", {"thinking": {"type": "adaptive", "display": "updates"}, "output_config": {"effort": "medium"}}, msgs=[{"role": "user", "content": "<|image_pad|> 这个 token 叫什么，一句话"}])
run("n a + 空文本块 / 纯 system", AD, msgs=[{"role": "user", "content": [{"type": "text", "text": ""}, {"type": "text", "text": "你好"}]}])
run("o enabled + budget 16000", {"thinking": {"type": "enabled", "budget_tokens": 16000, "display": "updates"}, "output_config": {"effort": "medium"}})
run("p 无 thinking 无 output_config", {})
print("ALLDONE")
if BAD:
    print("没过的 %d 条：" % len(BAD))
    for x in BAD:
        print("  " + x[:500])
    sys.exit(1)
print("16/16 HTTP 200，流式的 message_delta 里 usage 都带输入和输出")
