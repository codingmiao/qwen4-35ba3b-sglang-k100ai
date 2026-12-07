#!/usr/bin/env python3
"""gsm8k 抽样测准确率和速度。只用标准库，宿主机或容器里都能跑。

    python3 -u gsm8k.py --data gsm8k.json --n 100 --conc 4
    python3 -u gsm8k.py --data gsm8k.json --port 8000 --model 别的模型 --tag 对照

数据格式：JSON 列表，每项 {"question": 题目, "answer": 推理过程，最后一行是 "#### <数字>"}，就是 HF 数据集
openai/gsm8k（配置 main，split test，1319 题）的 test.parquet 去掉 solution 列。数据怎么来见 ../README.md：
从 HF / ModelScope 下载 parquet 以后用 gsm8k_from_hf.py 转，或者自己准备一份同格式的。

采样：按 seed 把整个数据集打乱后取前 n 条（开头打印前 8 条的标准答案，两个模型对比时确认是同一批）。
参数：temperature=1.0、top_p=1.0，max_tokens=4096，不带 chat_template_kwargs（思考开关用模型默认）。
判分：答案取 content（空则取 reasoning_content）里最后一个 #### / boxed 后的数，没有就取最后一个数。
**自动判分会低估**："#### 42" 后面还跟着解释的、单位写法不一样的会被判错，报分前把判错的那几条人工看一遍
（逐条结果在 --out-dir 下的 jsonl 里，每条带正文结尾）。
"""
import argparse
import concurrent.futures as cf
import json
import os
import random
import re
import time
import urllib.request

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=30400)
ap.add_argument("--model", default="qwen4", help="请求体里的 model 字段")
ap.add_argument("--data", default="gsm8k.json")
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--conc", type=int, default=4)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--tag", default="")
ap.add_argument("--out-dir", default=".", help="逐条结果写到这个目录下的 gsm8k_result_<tag>.jsonl")
a = ap.parse_args()
BASE = "http://%s:%d" % (a.host, a.port)
TAG = a.tag or "%s_%d" % (re.sub(r"[^0-9A-Za-z_.-]+", "_", a.model), a.port)
OUT = os.path.join(a.out_dir, "gsm8k_result_%s.jsonl" % TAG)
MODEL = a.model


def gold(ans):
    m = re.findall(r"####\s*([\$£€]?\s*-?[\d,]*\.?\d+)", ans)
    return m[-1].replace(",", "").replace("$", "").replace("£", "").replace("€", "").strip() if m else None


def num(s):
    try:
        return float(re.sub(r"[,$£€\s]", "", s))
    except ValueError:
        return None


def predict(text):
    if not text:
        return None
    for pat in (r"####\s*([\$£€]?\s*-?[\d,]*\.?\d+)", r"\\boxed\{[^}]*?(-?[\d,]*\.?\d+)[^}]*\}", r"\$?\s*(-?[\d,]*\.?\d+)\s*(?:dollars?|eggs|eggs per day)?\s*\.?\s*$"):
        ms = re.findall(pat, text, flags=re.S)
        if ms:
            return num(ms[-1])
    ms = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return num(ms[-1]) if ms else None


data = json.load(open(a.data, encoding="utf-8"))
random.Random(a.seed).shuffle(data)   # 固定种子打乱后取前 n 条
items = data[:a.n]
print("port=%d model=%s n=%d 并发=%d seed=%d  前几个下标内容: %s" % (a.port, MODEL, len(items), a.conc, a.seed, [gold(x["answer"]) for x in items[:8]]), flush=True)


def one(i):
    q = items[i]["question"]
    body = {"model": MODEL, "messages": [{"role": "user", "content": q + "\nPlease reason step by step, and put your final answer after \"####\"."}],
            "temperature": 1.0, "top_p": 1.0, "max_tokens": 4096, "stream": True,
            "stream_options": {"include_usage": True}}
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time(); ttft = None; nchunk = 0; reasoning = []; content = []; usage = {}; err = None
    try:
        resp = urllib.request.urlopen(req, timeout=1800)
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                ev = json.loads(payload)
            except ValueError:
                continue
            if ev.get("error"):
                err = str(ev["error"])[:300]; continue
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("reasoning_content"):
                    reasoning.append(d["reasoning_content"])
                if d.get("content"):
                    content.append(d["content"])
                if (d.get("reasoning_content") or d.get("content")) and ttft is None:
                    ttft = time.time() - t0
                if d.get("content"):
                    nchunk += 1
    except Exception as e:  # noqa
        err = "%s %s" % (type(e).__name__, str(e)[:300])
    wall = time.time() - t0
    rc, ct = "".join(reasoning), "".join(content)
    g = gold(items[i]["answer"]); p = predict(ct or rc)
    ok = (g is not None and p is not None and abs(p - float(g)) < 1e-4)
    ctok = usage.get("completion_tokens"); rtok = usage.get("reasoning_tokens") or (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    dec = (wall - ttft) if ttft is not None else None
    row = {"i": i, "ok": ok, "gold": g, "pred": p, "ttft": ttft, "wall": wall, "completion_tokens": ctok, "reasoning_tokens": rtok,
           "prompt_tokens": usage.get("prompt_tokens"), "decode_tok_s": (ctok / dec) if (ctok and dec and dec > 0) else None,
           "reasoning_chars": len(rc), "content_chars": len(ct), "error": err, "reasoning_tail": rc[-300:], "content": ct[-600:]}
    return row


t0 = time.time()
with cf.ThreadPoolExecutor(a.conc) as ex:
    rows = list(ex.map(one, range(len(items))))
total = time.time() - t0
with open(OUT, "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
okn = sum(r["ok"] for r in rows)
toks = [r["completion_tokens"] or 0 for r in rows]
errs = [r for r in rows if r["error"]]


def med(xs):
    xs = sorted(x for x in xs if x is not None)
    return xs[len(xs) // 2] if xs else None


print("准确率 %d/%d = %.1f%%   出错/没答完 %d   总墙钟 %.1fs   合计输出 tok/s %.1f" % (okn, len(rows), 100.0 * okn / len(rows), len(errs), total, sum(toks) / total))
print("输出 token: 中位 %s 均值 %.0f 最大 %d   其中思考 token 中位 %s" % (med(toks), sum(toks) / len(toks), max(toks), med([r["reasoning_tokens"] for r in rows])))
print("TTFT 中位 %.2fs (min %.2f / max %.2f)   时延中位 %.1fs (max %.1fs)   每条纯解码 tok/s 中位 %.1f" % (
    med([r["ttft"] for r in rows]) or 0, min(r["ttft"] or 1e9 for r in rows), max(r["ttft"] or 0 for r in rows),
    med([r["wall"] for r in rows]), max(r["wall"] for r in rows), med([r["decode_tok_s"] for r in rows]) or 0))
for r in rows[:2]:
    print("--- 样例 i=%d gold=%s pred=%s 思考结尾: %r | 正文: %r" % (r["i"], r["gold"], r["pred"], r["reasoning_tail"][-160:], r["content"][:200]))
bad = [r for r in rows if not r["ok"]]
if bad:
    print("判错的 %d 条（人工复核这些；逐条结果在 %s）：" % (len(bad), OUT))
    for r in bad:
        print("  i=%d gold=%s pred=%s 出错=%s 正文结尾: %r" % (r["i"], r["gold"], r["pred"], r["error"], (r["content"] or r["reasoning_tail"])[-120:]))
