#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""取消请求的三条路径（scheduler.py 两处 + tokenizer_manager.py 一处），每条都要看到它真的走到了。

镜像里和"请求被取消"有关的问题有三处，2026-12-09 都是服务接到真实客户端的流量以后才暴露的：
  - scheduler.py：两处调用了没带进来的 _make_abort_req（分块 prefill 中途被取消、等待队列里被取消）——NameError，4 个调度进程全死。
  - scheduler.py：等待队列里取消的路径上调用了 self.beam_coordinator，而 Scheduler 根本没有这个属性——AttributeError，同样全死。
  - tokenizer_manager.py：abort_request 里"请求的状态已经不在了就不发取消"。流式请求被客户端断开时，状态先被丢掉、
    两秒后来的取消被这段吞掉——没人要的请求照常 prefill、解码到 max_new_tokens 才停（白占运行位和算力）。
    没修的时候日志里的样子是一串 "state was deleted in TokenizerManager"。
这里把三条路径各走一遍，每条都看日志里的证据，然后看服务还活着、下一条请求正常、日志里没有 Traceback。
  "等待队列里取消"要先把运行位占满（Q4_MAX_RUNNING 条占位请求同时在跑，默认 16 = 启动脚本的 --max-running-requests），
  这之后进来的请求才只能在等待队列里排队。证据是日志里的 "[qwen4-port] abort of a queued request"
  （只看服务没死不算数：第一版就是这么漏掉 beam_coordinator 的——请求还没排队就已经开始跑了，走的是另一条路径）。
  "流式请求断开以后要停"的证据：断开以后这条请求的输出事件最多再来几个（日志里带它 rid 的行数），不会一串。

在宿主机跑（只用标准库；要能 docker exec 到服务所在的容器）：
    python3 abort_check.py [端口，默认 30400]
    Q4_CONTAINER=<容器名，默认 qwen4-port>  Q4_MODEL=<模型名，默认 qwen4>  Q4_MAX_RUNNING=<服务的 --max-running-requests，默认 16>
日志：目录 /mydata/models/logs 下最新的 <容器名>-sglang-*.log；没有这个目录就看容器里的 /tmp/qwen4_server.log。
退出码：0 = 全部通过；1 = 有没过的；2 = 用法 / 环境错误（服务没起）。
注意：本脚本自己断开的请求是故意的；测试期间会占满运行位约一分钟，别在这时候跑基准，也别指望别的请求不被排队。
"""
import http.client
import json
import os
import socket
import subprocess
import sys
import threading
import time

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 30400
CONT = os.environ.get("Q4_CONTAINER", "qwen4-port")   # 服务所在的容器名
MODEL = os.environ.get("Q4_MODEL", "qwen4")           # /v1/messages 用的模型名（--served-model-name）
MAX_RUNNING = int(os.environ.get("Q4_MAX_RUNNING", "16"))   # 服务的 --max-running-requests
CONT_LOG = "/tmp/qwen4_server.log"                    # 容器里 start_qwen4.sh 的日志
HOST_LOG = subprocess.run(
    ["bash", "-c", "ls -t /mydata/models/logs/%s-sglang-*.log 2>/dev/null | head -n 1" % CONT],
    stdout=subprocess.PIPE).stdout.decode().strip()


def sh(cmd):
    return subprocess.run(["bash", "-c", cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT).stdout.decode("utf-8", "replace")


class Log(object):
    """日志只往前读：记下起点，之后只看新写出来的部分。"""

    def __init__(self):
        self.path = HOST_LOG or CONT_LOG
        self.in_container = not HOST_LOG

    def size(self):
        if self.in_container:
            out = sh("docker exec %s stat -c %%s %s 2>/dev/null || echo 0" % (CONT, CONT_LOG)).strip()
            return int(out or 0)
        try:
            return os.path.getsize(self.path)
        except OSError:
            return 0

    def since(self, off):
        if self.in_container:
            return sh("docker exec %s bash -c 'tail -c +%d %s'" % (CONT, off + 1, CONT_LOG))
        try:
            with open(self.path, "rb") as f:
                f.seek(off)
                return f.read().decode("utf-8", "replace")
        except OSError:
            return ""


LOG = Log()


def sched_pids():
    out = sh("docker exec %s pgrep -f 'sglang::scheduler' | sort | tr '\\n' ' '" % CONT)
    return out.split()


def req(method, path, body=None, t=300):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=t)
    c.request(method, path, None if body is None else json.dumps(body), {"Content-Type": "application/json"})
    return c, c.getresponse()


def send(path, body, stream):
    """发一条请求就返回连接。stream="headers"：等到响应头再返回；stream=False：非流式，放到线程里等整条跑完；
    stream="noheaders"：/v1/chat/completions 的响应头要等这条请求被排上、出了第一块才发（serving_chat.py 先取生成器的
    第一块再回 200），排队中拿不到，所以不等响应头、发出去就返回。"""
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=300)
    if stream == "noheaders":
        c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        return c
    if stream:
        c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        c.getresponse()
        return c
    c.connect()
    def one():
        try:
            c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            c.getresponse().read()
        except Exception:
            pass
    threading.Thread(target=one, daemon=True).start()
    return c


def disconnect(c):
    """像客户端那样断开：先 shutdown 再关（另一个线程里正在等的 recv 也要醒）。"""
    try:
        c.sock.shutdown(socket.SHUT_RDWR)
    except Exception:
        pass
    c.close()


def chat(text, max_tokens=32, stream=True):
    return {"model": MODEL, "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens, "stream": stream,
            "chat_template_kwargs": {"enable_thinking": False}}


def messages(text, max_tokens=32):
    return {"model": MODEL, "max_tokens": max_tokens, "stream": True, "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": text}]}


def fill(n, tokens=320):
    """n 条占位请求（短输入、tokens 个输出 token，不提前断开），把运行位占满。"""
    out = [None] * n

    def one(i):
        try:
            c, r = req("POST", "/generate", {"input_ids": FILL_IDS, "sampling_params": {"max_new_tokens": tokens, "ignore_eos": True},
                                             "stream": True})
            out[i] = (r.status, len(r.read()))
            c.close()
        except Exception as e:  # 占位请求自己出错了也要记下来
            out[i] = (0, repr(e))
    ts = [threading.Thread(target=one, args=(i,)) for i in range(n)]
    for t in ts:
        t.start()
    return ts, out


def running_full(off, n):
    """日志里出现过 "#running-req: n" 的解码批次，说明运行位占满了。"""
    for _ in range(120):
        if ("#running-req: %d," % n) in LOG.since(off):
            return True
        time.sleep(0.25)
    return False


def prefill_started(off):
    """日志里从 off 起出现过 Prefill batch 就说明长请求开跑了。"""
    for _ in range(240):
        if "Prefill batch" in LOG.since(off):
            return True
        time.sleep(0.25)
    return False


def wait_log(off, needle, seconds):
    end = time.time() + seconds
    while time.time() < end:
        log = LOG.since(off)
        if "Traceback" in log or needle in log:
            return log
        time.sleep(0.5)
    return LOG.since(off)


FILL_IDS = []   # main() 里定：长提示的开头一段
results = []


def check(name, ok, detail=""):
    results.append(ok)
    print("  %s %s%s" % ("ok  " if ok else "FAIL", name, ("  —— " + detail[-700:]) if (detail and not ok) else ""), flush=True)


def main():
    print("日志: %s%s" % (LOG.path, "（容器里）" if LOG.in_container else ""))
    pids = sched_pids()
    if len(pids) < 4:
        print("环境错误：调度进程不到 4 个（%s），服务没起，或者容器名不对（Q4_CONTAINER）" % pids)
        return 2
    # 4 万个 token 的提示：分块 prefill 一块 8192，要跑 5 块（几秒），够在中途断开、也够让别的请求排上队
    tok = json.loads(req("POST", "/tokenize", {"model": MODEL, "messages": [{"role": "user", "content": "写一篇很长的文章。" * 5000}]})[1].read())["tokens"]
    long_ids = (tok * 10)[:40000]
    global FILL_IDS
    FILL_IDS = long_ids[:128]
    print("长提示 %d 个 token；调度进程 %s；运行位 %d" % (len(long_ids), " ".join(pids), MAX_RUNNING), flush=True)
    long_gen = {"input_ids": long_ids, "sampling_params": {"max_new_tokens": 16, "ignore_eos": True}, "stream": True}

    # 1) 分块 prefill 中途取消（/generate 流式）：走 process_pending_chunked_abort；断开以后这条请求不能再往下跑
    off = LOG.size()
    rid1 = "q4-abort-check-1-%d" % int(time.time())
    c, r = req("POST", "/generate", dict(long_gen, rid=rid1, sampling_params={"max_new_tokens": 2000, "ignore_eos": True}))
    check("1) 长请求的分块 prefill 开跑了", prefill_started(off))
    disconnect(c)  # 客户端断开
    log = wait_log(off, "stop", 10)
    time.sleep(6)
    log = LOG.since(off)
    check("1) 断开以后这条请求停了（日志里带它 rid 的输出事件不超过 4 行；不停的话每步一行）", 0 < log.count(rid1) <= 4, str(log.count(rid1)))
    check("1) 断开以后 10 秒内日志里没有 Traceback / NameError / AttributeError", "Traceback" not in log, log)
    check("1) 调度进程还是原来那 4 个", sched_pids() == pids, str(sched_pids()))

    # 2) 等待队列里取消：先拿 MAX_RUNNING 条占位请求把运行位占满，这时进来的 B 只能在等待队列里排队；断开 B
    #    （第一版是让一条长请求占着分块 prefill、以为 B 进不来——其实 B 照样被排进了同一块，走的不是这条路）。
    #    四种 B：/generate 流式（两秒后的后台取消）、/generate 非流式（4 秒一次的断开检查）、/v1/messages、/v1/chat/completions。
    #    证据都是日志里的 "abort of a queued request"。
    #    /v1/chat/completions 要在拿到响应头之前断开（见 send）：原先是等到响应头才断，那时响应头已经要等请求排上才发，
    #    断开晚了，这条路径其实没走到（2026-12-09 第三次跑才发现）。
    for tag, path, body, stream in (
            ("2a) /generate 流式", "/generate",
             {"input_ids": long_ids[:30000], "sampling_params": {"max_new_tokens": 8, "ignore_eos": True}, "stream": True}, "headers"),
            ("2b) /generate 非流式", "/generate",
             {"input_ids": long_ids[:30000], "sampling_params": {"max_new_tokens": 8, "ignore_eos": True}, "stream": False}, False),
            ("2c) /v1/messages", "/v1/messages", messages("这是一段占位的文字。" * 3000), "headers"),
            ("2d) /v1/chat/completions", "/v1/chat/completions", chat("这是一段占位的文字。" * 3000), "noheaders")):
        off = LOG.size()
        ts, fout = fill(MAX_RUNNING, 480)
        full = running_full(off, MAX_RUNNING)
        check("%s %d 条占位请求同时在跑" % (tag, MAX_RUNNING), full, LOG.since(off)[-600:])
        off_b = LOG.size()
        b = send(path, body, stream)   # 非流式的响应头要等整条请求跑完才回来，所以放在线程里发
        time.sleep(0.5)
        disconnect(b)  # 运行位是满的，B 这时在等待队列里
        log = wait_log(off_b, "[qwen4-port] abort of a queued request", 14)
        check("%s 断开以后日志里有 'abort of a queued request'（排队中取消这条路真的走到了）" % tag,
              "abort of a queued request" in log, log[-900:])
        for t in ts:
            t.join(90)
        check("%s 占位请求都正常跑完" % tag, all(f and f[0] == 200 and f[1] > 0 for f in fout), str(fout)[:400])
        check("%s 没有 Traceback / NameError / AttributeError" % tag, "Traceback" not in LOG.since(off), LOG.since(off)[-900:])
        check("%s 调度进程还是原来那 4 个" % tag, sched_pids() == pids, str(sched_pids()))

    # 3) 取消之后服务还能正常用（两条接口都试）
    c, r = req("POST", "/v1/chat/completions", chat("9 乘 9 等于几？只答数字。", 200, stream=False))
    out = json.loads(r.read())
    text = out["choices"][0]["message"]["content"] if r.status == 200 else ""
    check("3) 取消之后下一条 /v1/chat/completions 正常（回答里有 81）", r.status == 200 and "81" in text, str(out)[:400])
    c.close()
    c, r = req("POST", "/v1/messages", {"model": MODEL, "max_tokens": 200, "thinking": {"type": "disabled"}, "messages": [{"role": "user", "content": "8 乘 8 等于几？只答数字。"}]})
    raw = r.read().decode("utf-8", "replace")
    check("3) 取消之后下一条 /v1/messages 正常（回答里有 64）", r.status == 200 and "64" in raw, raw[:400])
    c.close()
    # 4) 已经在跑的流式请求被断开：要停下来（tokenizer_manager.py 那一处；没修的话一直解码到 max_tokens）
    off = LOG.size()
    rid4 = "q4-abort-check-4-%d" % int(time.time())
    c, r = req("POST", "/generate", {"input_ids": long_ids[:2048], "rid": rid4, "stream": True,
                                     "sampling_params": {"max_new_tokens": 3000, "ignore_eos": True}})
    first = r.readline()
    time.sleep(0.5)
    off4 = LOG.size()
    disconnect(c)
    time.sleep(8)
    log4 = LOG.since(off4)
    check("4) 在跑的流式请求断开以后停了（收到过输出；断开以后日志里带它 rid 的输出事件不超过 4 行）",
          b"data:" in first and log4.count(rid4) <= 4, "first=%d bytes, rid lines=%d" % (len(first), log4.count(rid4)))
    check("4) 没有 Traceback", "Traceback" not in log4, log4[-600:])
    log = LOG.since(0)
    check("3) 整份日志里没有 Scheduler hit an exception", "Scheduler hit an exception" not in log)
    check("3) 调度进程自始至终是同一批", sched_pids() == pids)
    print("结果：", "全部通过" if all(results) else "有没过的")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
