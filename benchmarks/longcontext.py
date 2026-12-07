#!/usr/bin/env python3
"""长上下文并发测速：c 条并发、每条约 6.5 万 token 的合成提示、固定输出 max_tokens（ignore_eos），看 TTFT 和输出 tok/s。

    python3 -u longcontext.py                                  # c = 1 4 8，每条约 65000 token，输出 512
    python3 -u longcontext.py --conc 4,8 --prompt-tokens 65000 --max-tokens 512 --reps 2
    python3 -u longcontext.py --conc 1 --prompt-tokens 65000 --max-tokens 8     # 单条 65k 的 TTFT（prefill 时间）

只用标准库，宿主机或容器里都能跑。提示是合成的：一长串带随机编号的记录，最后问第一条和最后一条的编号——
每条请求的内容都不一样（不共用前缀，前缀缓存帮不上忙），长度先用 /tokenize 数出来再对到目标值（上下文上限 65536，
提示 + 输出要放得下）。TTFT = 发出请求到收到第一个 token；每条的输出 tok/s = completion_tokens / (时延 - TTFT)；
汇总里的"合计输出 tok/s" = 总输出 token ÷ 墙钟。
每档开始前先 /flush_cache 清前缀缓存，挡位之间歇一会儿（紧跟上一档跑，排队的请求会影响这一档）。
输出开头打印出来前几十个字，可以顺手看模型有没有答对两个编号（开图采样的，不保证每次都对）。
"""
import argparse
import json
import random
import threading
import time
import urllib.error
import urllib.request

WORDS = ("distributed consistency checkpoint replica quorum latency throughput partition leader election commit "
         "replication shard index snapshot consensus vector clock gossip lease fencing token backlog "
         "一致性 检查点 副本 仲裁 延迟 吞吐 分区 选主 提交 复制 分片 索引 快照 共识 租约 回放 对账 限流 熔断 降级 "
         "扩容 缩容 灰度 发布 回滚 告警 巡检 值班 容量 带宽 缓存 命中 过期 淘汰 持久化 恢复 主备 同步 异步").split()
STATUS = ("正常", "已恢复", "处理中", "已关闭", "待复核", "降级中")


def post(path, body, timeout):
    req = urllib.request.Request(BASE + path, json.dumps(body, ensure_ascii=False).encode("utf-8"), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


class Maker(object):
    """每个请求一份不重复的记录列表；用 /tokenize 把行数对到目标 token 数。"""

    def __init__(self, seed):
        self.rnd = random.Random(seed)

    def lines(self, n):
        r = self.rnd
        return ["第 %d 条：编号 %06d，%s，%s，%s，状态 %s。" % (
            i + 1, r.randrange(100000, 1000000), " ".join(r.choice(WORDS) for _ in range(8)),
            " ".join(r.choice(WORDS) for _ in range(8)), r.randrange(1, 999) * r.choice([1, 10, 100]), r.choice(STATUS))
                for i in range(n)]

    def count(self, text, kw):
        return json.loads(post("/tokenize", {"model": "qwen4", "messages": [
            {"role": "user", "content": text + QUESTION}], "chat_template_kwargs": kw}, 120).read())["count"]

    def build(self, target, kw):
        head = self.lines(200)
        per = max(1.0, self.count("\n".join(head), kw) / 200.0)
        lines = self.lines(int(target / per * 1.06) + 20)
        n = min(len(lines), int(target / per))
        while n > 0 and self.count("\n".join(lines[:n]), kw) > target:   # 每行 token 数略有浮动，多了就一行一行往回收
            n -= 1
        text = "\n".join(lines[:n])
        return text, lines[0], lines[n - 1], self.count(text, kw)


QUESTION = "\n\n以上是全部记录。第 1 条和最后一条记录的编号分别是什么？只回答这两个编号，用逗号隔开。"


def one(kw, mt, res, i, prompt):
    body = {"model": "qwen4", "messages": [{"role": "user", "content": prompt}], "max_tokens": mt, "ignore_eos": True, "temperature": 1.0,
            "top_p": 0.95, "top_k": 20, "chat_template_kwargs": kw, "stream": True, "stream_options": {"include_usage": True}}
    try:
        t0 = time.time(); r = post("/v1/chat/completions", body, 3600); ttft = None; usage = None; out = []
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            d = line[5:].strip()
            if d == "[DONE]":
                break
            j = json.loads(d)
            if j.get("usage"):
                usage = j["usage"]
            if j.get("choices"):
                delta = j["choices"][0].get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    if ttft is None:
                        ttft = time.time() - t0
                    if delta.get("content") and len("".join(out)) < 60:
                        out.append(delta["content"])
        t1 = time.time()
        res[i] = (ttft, t1 - t0, usage["completion_tokens"], usage["prompt_tokens"], "".join(out), None)
    except Exception as e:
        res[i] = (None, time.time() - t0, 0, 0, "", type(e).__name__ + " " + str(e)[:200])


def flush():
    for _ in range(60):   # 400 = 还有请求没结束，等它
        try:
            post("/flush_cache", {}, 60).read()
            return
        except urllib.error.HTTPError as e:
            if e.code != 400:
                raise
            time.sleep(2)
    raise RuntimeError("flush_cache 一直返回 400：还有请求没结束")


def main():
    global BASE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=30400)
    ap.add_argument("--conc", default="1,4,8")
    ap.add_argument("--prompt-tokens", type=int, default=65000)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gap", type=float, default=30, help="挡位之间歇几秒")
    a = ap.parse_args()
    BASE = "http://%s:%d" % (a.host, a.port)
    kw = {"enable_thinking": False}
    concs = [int(x) for x in a.conc.split(",") if x.strip()]
    mk = Maker(a.seed)
    prompts = []
    for k in range(max(concs) * a.reps + 1):   # 多出来的 1 条只用来预热
        text, first, last, n = mk.build(a.prompt_tokens - 40, kw)   # 留 40 给对话模板
        prompts.append((text, first, last, n))
        if k == 0:
            print("第 1 条提示 %d token（目标 %d）。逐条数 token、准备提示要一两分钟……" % (n, a.prompt_tokens), flush=True)
    print("提示都准备好了（最长 %d token）。先发一条长请求预热……" % max(p[3] for p in prompts), flush=True)
    # 预热：服务起来后的第一条长请求要现编一点东西，会比后面的慢；不计入结果
    post("/v1/chat/completions", {"model": "qwen4", "messages": [{"role": "user", "content": prompts[-1][0]}], "max_tokens": 8,
                                  "chat_template_kwargs": kw}, 1800).read()
    for c in concs:
        for rep in range(a.reps):
            flush(); time.sleep(2)
            res, meta = {}, {}
            ths = []
            for k in range(c):
                text, first, last, n = prompts[(rep * c + k) % len(prompts)]
                meta[k] = (n, first, last)
                ths.append(threading.Thread(target=one, args=(kw, a.max_tokens, res, k, text)))
            t0 = time.time(); [t.start() for t in ths]; [t.join() for t in ths]; wall = time.time() - t0
            print("c=%d  提示约 %d token  输出上限 %d  （第 %d 遍）" % (c, a.prompt_tokens, a.max_tokens, rep + 1), flush=True)
            for k in range(c):
                ttft, lat, ct, pt, out, err = res[k]
                n, first, last = meta[k]
                if err:
                    print("  req%d FAIL %.1fs %s" % (k, lat, err), flush=True); continue
                want = "%s 和 %s" % (first.split("编号 ")[1][:6], last.split("编号 ")[1][:6])
                print("  req%d prompt=%d out=%d  TTFT=%.2fs  输出tok/s=%.2f (首字后)  时延=%.2fs  回答开头: %r（应为 %s）" % (
                    k, pt, ct, ttft, ct / (lat - ttft), lat, out[:40], want), flush=True)
            ok = [res[k] for k in range(c) if not res[k][5]]
            if ok:
                # 合计输出 tok/s = 总输出 token ÷ 墙钟（从发出第一条到最后一条结束）；单条速率取中位
                tt = sorted(x[0] for x in ok); gen = sum(x[2] for x in ok) / wall
                per = sorted(x[2] / (x[1] - x[0]) for x in ok)
                lat = sorted(x[1] for x in ok)
                print("  汇总: TTFT 中位 %.2fs (min %.2f / max %.2f)  全部完成用了 %.1fs  合计输出 tok/s %.1f  单条输出 tok/s 中位 %.2f  时延中位 %.2fs  最长 %.2fs" % (
                    tt[len(tt) // 2], tt[0], tt[-1], wall, gen, per[len(per) // 2], lat[len(lat) // 2], lat[-1]), flush=True)
            if len(ok) < c:
                print("  有 %d 条没完成" % (c - len(ok)), flush=True)
        time.sleep(a.gap)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
