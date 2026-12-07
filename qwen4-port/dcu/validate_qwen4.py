#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Qwen4-35B-A3B 起来之后的验收：确认"补丁生效 + 输出没坏"，不是跑分。

只依赖标准库，直接打 SGLang 的 OpenAI 兼容接口。验这些（前面失败后面照跑，最后统一汇总）:
  server_info   服务登记的 reasoning / tool-call 解析器是不是 qwen4
  chat          普通对话：<think>、<tool_call> 不该漏进 content
  chat_stream   流式对话同上
  thinking_on   开思考：reasoning_content 有内容，content 里没有 </think>
  thinking_off  关思考：没有 reasoning_content，直接答
  tool_call     非流式工具调用：函数名、参数对
  tool_stream   流式工具调用：拼起来的参数对
  determinism   temperature=0 问两遍答案一样（数值没坏的粗查）
  arith         20 道三位数乘法（开思考），正确率 ≥ 阈值；关思考的数只记录不判
  needle        长文本找针：长度超过 QSA 的 2048 token 预算，开头/中间/结尾各放一根
  concurrency   4 个请求同时发，各答一道加法，都要答对并正常结束
  speed         粗测端到端 tok/s（只记录，不判过/不过；真要测速用 benchmarks/ 下的脚本）

用法:
  python3 validate_qwen4.py                       # 全跑（默认 127.0.0.1:30400）
  python3 validate_qwen4.py --host 127.0.0.1 --port 30400 --quick     # 跳过长文本和并发
  python3 validate_qwen4.py --needle-lengths 8192,32768,65536 --save before.json
  python3 validate_qwen4.py --quick --save after.json --compare before.json
退出码: 0 = 该过的都过了；1 = 有没过的；2 = 用法/连接错误（连不上就直接停）。
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

MARK, THINK, TOOL = "<tool_call>", "<think>", "</think>"

WEATHER_TOOL = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "查询指定城市当前的天气",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "要查询的城市名"}},
            "required": ["city"],
        },
    },
}]

PLACES = ["临平", "萧山", "余杭", "富阳", "临安", "桐庐", "建德", "淳安", "柯桥", "诸暨"]
PEOPLE = ["陈", "林", "赵", "沈", "韩", "曹", "许", "傅", "袁", "蒋"]
# 每个深度一根不同的针，答错一眼能看出是拿错了
NEEDLES = ["8241-紫色风筝", "5906-青色石桥", "3172-白色灯塔"]
QSA_BUDGET = 2048  # QSA indexer 的预算（token）。针要放在比它长的文本里才有意义


class Fail(Exception):
    """这项检查没过。"""


class Unreachable(Fail):
    """服务连不上：后面的检查都没意义，直接停。"""


# ---------------------------------------------------------------- HTTP / SSE
class Client(object):
    def __init__(self, host, port, timeout, model=None):
        self.base = "http://%s:%d" % (host, port)
        self.timeout = timeout
        self.model = model
        self.stream_time = None  # 最近一次流式请求的首 token 延迟/总时长，给 speed 用

    def _open(self, path, body=None):
        req = urllib.request.Request(self.base + path, data=None if body is None else json.dumps(body).encode())
        req.add_header("Content-Type", "application/json")
        try:
            return urllib.request.urlopen(req, timeout=self.timeout)
        except urllib.error.HTTPError as e:
            raise Fail("HTTP %d: %s" % (e.code, e.read().decode("utf-8", "replace")[:300]))
        except urllib.error.URLError as e:
            raise Unreachable("连不上 %s%s: %s（服务没起来？还是 --host/--port 不对？）" % (self.base, path, e.reason))

    def get_json(self, path):
        with self._open(path) as r:
            return json.loads(r.read().decode("utf-8"))

    def chat(self, messages, stream=False, tools=None, thinking=None, max_tokens=128, temperature=0.0,
             extra=None):
        """发一轮对话。返回 {content, reasoning, tool_calls, finish, usage, seconds, ttft}。"""
        body = {"model": self.model or "default", "messages": messages, "max_tokens": max_tokens,
                "temperature": temperature, "stream": stream}
        if tools:
            body["tools"] = tools
        if thinking is not None:
            body["chat_template_kwargs"] = {"enable_thinking": thinking}
        if extra:
            body.update(extra)
        t0 = time.time()
        out = {"content": "", "reasoning": "", "tool_calls": [], "finish": None, "usage": None,
               "seconds": None, "ttft": None, "max_tokens": max_tokens}
        with self._open("/v1/chat/completions", body) as r:
            if not stream:
                d = json.loads(r.read().decode("utf-8"))
                out["seconds"] = time.time() - t0
                self._raise_if_error(d)
                ch = d["choices"][0]
                m = ch.get("message") or {}
                out["content"] = m.get("content") or ""
                out["reasoning"] = m.get("reasoning_content") or ""
                out["tool_calls"] = m.get("tool_calls") or []
                out["finish"] = ch.get("finish_reason")
                out["usage"] = d.get("usage")
                return out
            calls, self.stream_time = {}, {}
            for obj in self._sse(r):
                out["seconds"] = time.time() - t0
                self._raise_if_error(obj)
                if obj.get("usage"):
                    out["usage"] = obj["usage"]
                for ch in obj.get("choices") or []:
                    dl = ch.get("delta") or {}
                    piece = dl.get("content")
                    if piece:
                        if out["ttft"] is None:
                            out["ttft"] = out["seconds"]
                        out["content"] += piece
                    if dl.get("reasoning_content"):
                        out["reasoning"] += dl["reasoning_content"]
                    if ch.get("finish_reason"):
                        out["finish"] = ch["finish_reason"]
                    for tc in dl.get("tool_calls") or []:
                        c = calls.setdefault(tc.get("index", 0), {"id": None, "type": "function",
                                                                  "function": {"name": "", "arguments": ""}})
                        c["id"] = c["id"] or tc.get("id")
                        fn = tc.get("function") or {}
                        c["function"]["name"] += fn.get("name") or ""
                        c["function"]["arguments"] += fn.get("arguments") or ""
        out["tool_calls"] = [calls[k] for k in sorted(calls)]
        self.stream_time = {"ttft": out["ttft"], "seconds": out["seconds"]}
        return out

    @staticmethod
    def _sse(resp):
        """逐条产出 SSE 的 data（JSON 对象）。"""
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                yield json.loads(data)
            except ValueError:
                pass

    @staticmethod
    def _raise_if_error(obj):
        if isinstance(obj, dict) and obj.get("error"):
            raise Fail("服务端返回错误: %s" % json.dumps(obj["error"], ensure_ascii=False)[:300])


def tok_rate(res):
    """端到端输出 tok/s：completion_tokens ÷ 总耗时（不扣首 token 等待，故意保守）。"""
    u = res.get("usage") or {}
    if not u.get("completion_tokens") or not res.get("seconds"):
        return None
    return u["completion_tokens"] / res["seconds"]


# ---------------------------------------------------------------- 各项检查
def check_server_info(c, ctx):
    info = c.get_json("/get_server_info")
    ctx["server_info"] = info
    flat = json.dumps(info, ensure_ascii=False).lower()

    def find(o, key):
        if isinstance(o, dict):
            if key in o:
                return o[key]
            for v in o.values():
                r = find(v, key)
                if r is not None:
                    return r
        elif isinstance(o, list):
            for v in o:
                r = find(v, key)
                if r is not None:
                    return r
        return None

    parsers = {k: find(info, k) for k in ("reasoning_parser", "tool_call_parser")}
    ctx["context_length"] = find(info, "context_length")
    bad = [k for k, v in parsers.items() if v != "qwen4"]
    if bad:
        # 拿不到字段就退一步看全文里有没有 qwen4，但要说清楚是退而求其次
        if all(parsers[k] is None for k in bad) and "qwen4" in flat:
            return "字段里没找到解析器名，全文里有 qwen4（退一步的判断）"
        raise Fail("解析器不是 qwen4: %s" % ", ".join("%s=%r" % (k, parsers[k]) for k in bad))
    return "reasoning=%s tool_call=%s，context_length=%s" % (parsers["reasoning_parser"], parsers["tool_call_parser"],
                                                           ctx["context_length"])


def check_models(c, ctx):
    ids = [m.get("id") for m in c.get_json("/v1/models").get("data") or []]
    if not ids:
        raise Fail("/v1/models 是空的")
    if not c.model:
        c.model = ids[0]
    return "模型 %s" % c.model


def leaked(text):
    return [t for t in (THINK, "</think>", MARK) if t in text]


def check_chat(c):
    r = c.chat([{"role": "user", "content": "用一句话说明什么是显存。"}], thinking=False)
    if not r["content"].strip():
        raise Fail("content 是空的（finish=%s）" % r["finish"])
    if r["finish"] == "length":
        raise Fail("%d 个 token 没答完就截断了" % r["max_tokens"])
    if leaked(r["content"]):
        raise Fail("content 里漏了标记 %s" % leaked(r["content"]))
    return "%d 字，%.1fs" % (len(r["content"]), r["seconds"])


def check_chat_stream(c):
    r = c.chat([{"role": "user", "content": "从 1 数到 20，只输出数字。"}], stream=True, thinking=False, max_tokens=64)
    if not r["content"].strip():
        raise Fail("流式 content 是空的（finish=%s）" % r["finish"])
    if leaked(r["content"]):
        raise Fail("流式 content 里漏了标记 %s" % leaked(r["content"]))
    if r["finish"] is None:
        raise Fail("流没有 finish_reason（被截断了？）")
    if r["ttft"] is None:
        raise Fail("没记录到首 token 时间")
    return "首 token %.2fs，共 %.1fs" % (r["ttft"], r["seconds"])


Q = "9.11 和 9.9 哪个大？只回答大的那个数。"


def check_thinking_on(c):
    r = c.chat([{"role": "user", "content": Q}], thinking=True, max_tokens=2048)
    if not r["reasoning"].strip():
        raise Fail("开了思考但 reasoning_content 是空的（content=%r）" % r["content"][:80])
    if "</think>" in r["content"] or MARK in r["content"]:
        raise Fail("content 里漏了标记 %s" % leaked(r["content"]))
    if r["finish"] == "length":
        raise Fail("思考太长，%d token 没收住" % r["max_tokens"])
    if "9.9" not in r["content"]:
        raise Fail("答案不对: %r" % r["content"][:80])
    return "思考 %d 字，答: %r" % (len(r["reasoning"]), r["content"].strip()[:30])


def check_thinking_off(c):
    r = c.chat([{"role": "user", "content": Q}], thinking=False, max_tokens=32)
    if r["reasoning"].strip():
        raise Fail("关了思考还有 reasoning_content: %r" % r["reasoning"][:80])
    if leaked(r["content"]):
        raise Fail("content 里漏了标记 %s（关思考没生效）" % leaked(r["content"]))
    if "9.9" not in r["content"]:
        raise Fail("答案不对: %r" % r["content"][:80])
    return "答: %r" % r["content"].strip()[:30]


def _first_call(r):
    if not r["tool_calls"]:
        raise Fail("没有产生 tool_call（content=%r）" % r["content"][:120])
    tc = r["tool_calls"][0]
    try:
        args = json.loads(tc["function"]["arguments"] or "{}")
    except (KeyError, TypeError, ValueError) as e:
        raise Fail("tool_call 结构不对 %s: %s" % (json.dumps(tc, ensure_ascii=False)[:200], e))
    if tc["function"]["name"] != "get_weather":
        raise Fail("函数名是 %r" % tc["function"]["name"])
    if not re.search(r"杭州|Hangzhou", json.dumps(args, ensure_ascii=False), re.I):
        raise Fail("参数里没有杭州: %s" % json.dumps(args, ensure_ascii))
    return tc["function"]["name"], args


def check_tool_call(c, thinking):
    msg = [{"role": "user", "content": "杭州现在天气怎么样？请查一下。"}]
    r = c.chat(msg, tools=WEATHER_TOOL, thinking=thinking, max_tokens=512 if thinking else 128)
    name, args = _first_call(r)
    if MARK in r["content"]:
        raise Fail("content 里漏了 %s（工具调用没被解析出来）" % MARK)
    return "%s(%s)%s" % (name, json.dumps(args, ensure_ascii=False), "，思考 %d 字" % len(r["reasoning"]) if thinking else "")


def check_tool_stream(c):
    msg = [{"role": "user", "content": "杭州现在天气怎么样？请查一下。"}]
    r = c.chat(msg, stream=True, tools=WEATHER_TOOL, thinking=False, max_tokens=128)
    name, args = _first_call(r)
    if MARK in r["content"]:
        raise Fail("流式 content 里漏了 %s" % MARK)
    return "%s(%s)，首片 %.2fs" % (name, json.dumps(args, ensure_ascii=False), r["ttft"] or 0)


def check_determinism(c):
    msg = [{"role": "user", "content": "写一个关于秋天的四行短诗。"}]
    a = c.chat(msg, thinking=False, max_tokens=80)["content"]
    b = c.chat(msg, thinking=False, max_tokens=80)["content"]
    if not a.strip() or a != b:  # 服务上同时有别人的请求时也可能不一样，复测前先确认机器空闲
        raise Fail("temperature=0 两遍不一样\n  1: %r\n  2: %r" % (a[:60], b[:60]))
    return "两遍一致，%d 字" % len(a)


def check_arith(c, n, threshold):
    """三位数乘法不让思考直接算，对这类模型太难（实测关思考 Qwen4 9/20、Qwen3.8-27B 1/20；开思考都是 20/20），
    所以合格线只看开思考；关思考的数附在后面只做记录。"""
    rng = random.Random(20261205)
    qs = []
    for _ in range(n):
        a, b, d = rng.randint(23, 987), rng.randint(23, 987), rng.randint(3, 97)
        qs.append(("%d × %d + %d 等于多少？只回答数字。" % (a, b, d), a * b + d))

    def run(thinking, max_tokens):
        wrong = []
        with ThreadPoolExecutor(max_workers=4) as ex:  # 4 路并发，省点时间；每题独立
            for (q, ans), r in zip(qs, ex.map(lambda x: c.chat([{"role": "user", "content": x[0]}], thinking=thinking,
                                                               max_tokens=max_tokens), qs)):
                got = re.sub(r"[,\s]", "", r["content"])
                if str(ans) not in got:
                    wrong.append((q, ans, r["content"].strip()[:40]))
        return (n - len(wrong)) / float(n), wrong

    acc, wrong = run(True, 2048)
    if acc < threshold:
        raise Fail("开思考正确率 %.0f%% < %.0f%%，错题: %s" % (acc * 100, threshold * 100,
                                                        "；".join("%s 应为 %d 得 %r" % w for w in wrong[:3])))
    acc_off, _ = run(False, 32)
    return "%d/%d 对（%.0f%%）；关思考 %d/%d（只记录，不判）" % (
        round(acc * n), n, acc * 100, round(acc_off * n), n)


def haystack(chars):
    """造大约 chars 个字符的中文填充，里面不含任何一根针的内容。"""
    out, i = [], 0
    while sum(len(x) for x in out) < chars:
        i += 1
        out.append("第%d条：备件编号 %05d 存放在%s区 %d 号货架，最近一次盘点由%s师傅完成，账面数量 %d 件。\n"
                   % (i, 700000 + i * 13, PLACES[i % len(PLACES)], i % 37 + 1, PEOPLE[i % len(PEOPLE)], i * 7 % 901))
    text = "".join(out)
    for n in NEEDLES:  # 访问码前后都不能是数字：编号 082410 里带着 8241 不算
        assert not re.search(r"(?<!\d)%s(?!\d)" % n.split("-")[0], text), "填充里不该出现访问码"
        assert n.split("-")[1] not in text, "填充里不该出现访问码"
    return text


def needle_prompt(text, needle, depth):
    cut = int(len(text) * depth)
    line = "【特别提醒】请记住：机房的访问码是 %s，交接时要用。\n" % needle
    return ("下面是仓库的盘点记录，其中有一条特别提醒。读完回答问题，只回答访问码本身，不要解释。\n\n" +
            text[:cut] + line + text[cut:] + "\n\n问题：机房的访问码是什么？")


def check_needle(c, ctx, lengths, depths):
    """每一档长度 × 每个深度放一根针。实测 prompt token 不到 QSA 预算两倍的档不算数（那是在预算内，测不出 QSA）。"""
    ctx["needle"], fails, notes = [], [], []
    for target in lengths:
        if ctx.get("context_length") and target > ctx["context_length"] - 512:
            notes.append("%d: 超过服务 context_length %d，跳过" % (target, ctx["context_length"]))
            continue
        est, actual, rows = int(target * 1.15), None, []  # 中文大约 1 字 1 个 token 出头；估不准就按实测放大重测一次
        for attempt in (0, 1):
            text = haystack(est)
            rows = []
            for depth in depths:
                needle = NEEDLES[int(round(depth * (len(NEEDLES) - 1)))]
                r = c.chat([{"role": "user", "content": needle_prompt(text, needle, depth)}], thinking=False, max_tokens=32)
                actual = (r.get("usage") or {}).get("prompt_tokens")
                ok = all(part in r["content"] for part in needle.split("-"))
                rows.append({"depth": depth, "needle": needle, "ok": ok, "answer": r["content"].strip()[:40],
                             "prompt_tokens": actual, "seconds": round(r["seconds"], 1)})
                if not ok:
                    fails.append("%d token@%.0f%% 处: 应答 %s，答 %r" % (target, depth * 100, needle, r["content"].strip()[:40]))
            if actual is None or actual >= max(QSA_BUDGET * 2, target * 0.6):
                break
            est = int(est * target / float(actual))
        ctx["needle"].append({"target_tokens": target, "rows": rows})
        notes.append("%d: 实测 %s prompt token%s，找对 %d/%d" % (
            target, actual, "，".join("%s@%.0f%% %.0fs" % ("✓" if x["ok"] else "✗", x["depth"] * 100, x["seconds"]) for x in rows),
            sum(x["ok"] for x in rows), len(rows)))
        if actual is not None and actual < QSA_BUDGET * 2:
            fails.append("%d 这一档实测只有 %d prompt token，不到 QSA 预算 %d 的两倍，这档不算数" % (target, actual, QSA_BUDGET))
    if fails:
        raise Fail("；".join(fails + notes))
    return "；".join(notes)


def check_concurrency(c, n):
    """n 个请求同时发，每个问一道不同的加法（temperature=0、关思考），答对且正常结束才算过。
    以前问的是"用一句话介绍第 N 号展品"：没有标准答案，只能看是不是正常结束；并发时几条请求拼成一个批次解码，
    同一个问题贪心解码出来的句子会随批次组成变，有一次第 0 条反问了 64 个 token 还没写完，被判了不过。"""
    def one(i):
        x, y = 1234 + i * 17, 5678 + i * 29
        r = c.chat([{"role": "user", "content": "计算 %d + %d，只回答结果数字。" % (x, y)}], thinking=False,
                   max_tokens=32, temperature=0.0)
        want = str(x + y)
        digits = "".join(ch for ch in r["content"] if ch.isdigit())
        if r["finish"] != "stop" or digits != want:
            raise Fail("第 %d 个请求: %d + %d 答 %r，finish=%s" % (i, x, y, r["content"][:40], r["finish"]))
        return r["seconds"]

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=n) as ex:
        secs = list(ex.map(one, range(n)))
    return "%d 个并发都成功，最慢 %.1fs，合计 %.1fs" % (n, max(secs), time.time() - t0)


def check_speed(c, ctx, n):
    outs, ttfts = [], []
    with ThreadPoolExecutor(max_workers=1) as ex:
        for r in ex.map(lambda i: c.chat([{"role": "user", "content": "写一段 %d 字左右的短文，介绍分布式存储。" % (120 + i)}],
                                         stream=True, thinking=False, max_tokens=256), range(n)):
            rate = tok_rate(r)
            if rate:
                outs.append(rate)
            if r["ttft"] is not None:
                ttfts.append(r["ttft"])
    if not outs:
        raise Fail("没拿到 usage.completion_tokens，测不了速率")
    ctx["speed"] = {"e2e_tok_s_median": sorted(outs)[len(outs) // 2], "e2e_tok_s_min": min(outs),
                    "e2e_tok_s_max": max(outs), "ttft_s_median": sorted(ttfts)[len(ttfts) // 2] if ttfts else None,
                    "n": n, "max_tokens": 256}
    return "端到端 %.1f tok/s（中位，%d 次，范围 %.1f~%.1f），首 token 中位 %.2fs —— 粗测，只用于和 --compare 的上次比" % (
        ctx["speed"]["e2e_tok_s_median"], n, min(outs), max(outs), ctx["speed"]["ttft_s_median"] or 0)


def compare_speed(ctx, prev_path):
    prev = json.load(open(prev_path, encoding="utf-8")).get("speed")
    if not prev or not ctx.get("speed"):
        return
    a, b = prev["e2e_tok_s_median"], ctx["speed"]["e2e_tok_s_median"]
    d = (b - a) / a * 100
    print("\n和 %s 比：端到端 %.1f → %.1f tok/s（%+.1f%%），首 token %.2f → %.2fs" % (
        prev_path, a, b, d, prev["ttft_s_median"] or 0, ctx["speed"]["ttft_s_median"] or 0))
    print("  差异在 accept-rate 一类噪声范围（约 ±1 tok/s）以内就当没差别，不算提速也不算变慢。")


# ---------------------------------------------------------------- 主流程
def parse_list(s, cast):
    try:
        return [cast(x) for x in s.split(",") if x.strip()]
    except ValueError:
        return None


def main():
    ap = argparse.ArgumentParser(description="Qwen4 部署验收（打 SGLang OpenAI 接口）")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=30400)
    ap.add_argument("--model", default=None, help="不给就用 /v1/models 的第一个")
    ap.add_argument("--timeout", type=int, default=900, help="单个请求最长等多久（秒）")
    ap.add_argument("--quick", action="store_true", help="跳过长文本、并发、速度")
    ap.add_argument("--arith", type=int, default=20)
    ap.add_argument("--arith-threshold", type=float, default=0.9)
    ap.add_argument("--needle-lengths", default="8192,32768", help="逗号分隔的目标 prompt token 数")
    ap.add_argument("--needle-depths", default="0.1,0.5,0.9")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--speed", action="store_true", help="顺带粗测端到端 tok/s")
    ap.add_argument("--save", default=None, help="把结果 JSON 存到这个文件")
    ap.add_argument("--compare", default=None, help="和上次 --save 的文件比速度")
    ap.add_argument("--json", action="store_true", help="结果以 JSON 打印（不含 server_info 全文）")
    a = ap.parse_args()
    lengths, depths = parse_list(a.needle_lengths, int), parse_list(a.needle_depths, float)
    if not lengths or min(lengths) <= 0 or not depths or not all(0 <= d <= 1 for d in depths):
        print("--needle-lengths 要是正整数列表，--needle-depths 要是 0~1 的数", file=sys.stderr)
        return 2

    c = Client(a.host, a.port, a.timeout, a.model)
    ctx = {"host": a.host, "port": a.port, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "checks": []}
    checks = [
        ("server_info", "解析器登记为 qwen4", lambda: check_server_info(c, ctx)),
        ("models", "/v1/models 有模型", lambda: check_models(c, ctx)),
        ("chat", "普通对话", lambda: check_chat(c)),
        ("chat_stream", "流式对话", lambda: check_chat_stream(c)),
        ("thinking_on", "开思考", lambda: check_thinking_on(c)),
        ("thinking_off", "关思考", lambda: check_thinking_off(c)),
        ("tool_call", "工具调用（非流式）", lambda: check_tool_call(c, False)),
        ("tool_call_think", "工具调用（开思考）", lambda: check_tool_call(c, True)),
        ("tool_stream", "工具调用（流式）", lambda: check_tool_stream(c)),
        ("determinism", "temperature=0 可复现", lambda: check_determinism(c)),
        ("arith", "算术正确率", lambda: check_arith(c, a.arith, a.arith_threshold)),
    ]
    if not a.quick:
        checks += [
            ("needle", "长文本找针", lambda: check_needle(c, ctx, lengths, depths)),
            ("concurrency", "并发", lambda: check_concurrency(c, a.concurrency)),
        ]
        if a.speed:
            checks.append(("speed", "粗测速度（只记录）", lambda: check_speed(c, ctx, 6)))

    print("目标 %s:%d" % (a.host, a.port))
    n_fail = 0
    for cid, desc, fn in checks:
        t0 = time.time()
        rec = {"id": cid, "desc": desc}
        try:
            rec["detail"], rec["ok"] = fn(), True
        except Unreachable as e:
            print("  ✗ %s %s" % (desc, e))
            print("\n连不上服务，后面的检查不跑了。")
            return 2
        except Fail as e:
            rec["detail"], rec["ok"] = str(e), False
            n_fail += 1 if cid != "speed" else 0
        except Exception as e:  # 接口格式和预期不一样之类：记下来，继续跑下一项
            rec["detail"], rec["ok"] = "检查脚本自己出错了: %s: %s" % (type(e).__name__, e), False
            n_fail += 1
        rec["seconds"] = round(time.time() - t0, 1)
        ctx["checks"].append(rec)
        print("  %s %-22s %s  (%.1fs)" % ("✓" if rec["ok"] else "✗", desc, rec["detail"], rec["seconds"]), flush=True)

    if a.compare and ctx.get("speed"):
        compare_speed(ctx, a.compare)
    if a.quick:
        print("  – --quick：跳过了长文本找针、并发、速度")
    elif not a.speed:
        print("  – 没带 --speed：跳过了速度粗测")
    verdict = "PASS" if n_fail == 0 else "FAIL"
    print("\n%s：%d 项通过，%d 项没过" % (verdict, sum(r["ok"] for r in ctx["checks"]), n_fail))
    if a.save:
        json.dump(ctx, open(a.save, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("结果已存到 %s" % a.save)
    if a.json:
        ctx.pop("server_info", None)
        print(json.dumps(ctx, ensure_ascii=False, indent=1))
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
