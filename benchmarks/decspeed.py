#!/usr/bin/env python3
"""纯解码速度：c 条并发同时发短提示，每条固定输出 max_tokens（ignore_eos），看端到端的输出 tok/s。

    python3 decspeed.py                       # 127.0.0.1:30400，c = 1 2 4 8 12 16，每条 256 token
    python3 decspeed.py --port 30400 --conc 1,4,8 --max-tokens 256 --reps 3

只用标准库，宿主机或容器里都能跑。tok/s = 这一批的 completion_tokens 之和 / 墙钟（取 reps 次里最好的一次）。
为什么要取最好的一次：这张卡上每次启动会抽到几张慢的解码图，同一个并发的速度只有正常的一半；
**服务每次重启后先把要用的并发各测一遍，慢的重启**。输出 tok/s 不能跨并发直接比（输入不同、批大小不同）。
"""
import argparse
import json
import threading
import time
import urllib.request


def one(host, port, model, i, mt, stream):
    body = {"model": model, "messages": [{"role": "user", "content": "请写一篇关于分布式系统一致性的长文，尽量详细，不少于 %d 字。" % (1500 + i)}],
            "max_tokens": mt, "ignore_eos": True, "temperature": 1.0, "chat_template_kwargs": {"enable_thinking": False}}
    if stream:
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}
    req = urllib.request.Request("http://%s:%d/v1/chat/completions" % (host, port), json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    r = urllib.request.urlopen(req, timeout=1800).read()
    t1 = time.time()
    return t1 - t0, r


def completion_tokens(raw):
    last = [l for l in raw.decode("utf-8", "replace").split("\n") if l.startswith("data:") and '"usage"' in l][-1][5:]
    u = json.loads(last)["usage"]
    if u.get("completion_tokens") is None:   # 有的版本把明细放在 choices 里
        raise RuntimeError("流式返回里没有 usage.completion_tokens")
    return u["completion_tokens"]


def bench(a, c):
    one(a.host, a.port, a.model, 0, 8, False)   # 预热（第一次请求要现编一些东西，不计入）
    best = None
    for rep in range(a.reps):
        res = {}
        ths = [threading.Thread(target=lambda i=i: res.__setitem__(i, one(a.host, a.port, a.model, i, a.max_tokens, True))) for i in range(c)]
        t0 = time.time()
        [t.start() for t in ths]
        [t.join() for t in ths]
        wall = time.time() - t0
        ct = sum(completion_tokens(res[i][1]) for i in range(c))
        tps = ct / wall
        print("rep%d: %d 条 x %d tok, 墙钟 %.2fs, 输出 tok/s(合计) %.1f, 每条 %.1f" % (rep, c, ct // c, wall, tps, tps / c))
        best = max(best or 0, tps)
    print("BEST c%d: %.1f tok/s" % (c, best))
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=30400)
    ap.add_argument("--model", default="qwen4", help="请求体里的 model 字段（这个服务不校验它）")
    ap.add_argument("--conc", default="1,2,4,8,12,16", help="并发档，逗号分隔")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    for c in [int(x) for x in a.conc.split(",") if x.strip()]:
        bench(a, c)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
