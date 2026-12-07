#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""取消请求不再打死调度进程（scheduler.py 的 _make_abort_req）。

镜像的 scheduler.py 在两处调用了没带进来的 _make_abort_req：请求在分块 prefill 中途被取消、
在等待队列里被取消。没打补丁时任何一条走到这里都是 NameError，4 个调度进程全死、服务退出。
这里在服务外面用客户端断开的方式各走一遍，然后看服务还活着、下一条请求正常、日志里没有 Traceback。

在宿主机或容器里跑（只用标准库；在宿主机跑要能 docker exec 到服务所在的容器，默认名字 qwen4-port，在容器里跑时带 LOGONLY=1 跳过看日志那一步）：
    python3 abort_check.py [端口，默认 30400]
退出码：0 = 两条取消路径都过了；1 = 有没过的；2 = 用法 / 环境错误（服务没起）。
注意：本脚本自己断开的请求是故意的；测试期间别跑别的基准。
"""
import http.client
import json
import os
import subprocess
import sys
import threading
import time

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 30400
CONT = os.environ.get("Q4_CONTAINER", "qwen4-port")   # 容器名，不一样就设 Q4_CONTAINER
LOG = "/tmp/qwen4_server.log"


def sh(cmd):
    return subprocess.run(["bash", "-c", cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT).stdout.decode("utf-8", "replace")


def logsize():
    return int(sh("docker exec %s stat -c %s %s 2>/dev/null || echo 0" % (CONT, "%s", LOG)).strip() or 0)


def log_since(off):
    return sh("docker exec %s bash -c 'tail -c +%d %s'" % (CONT, off + 1, LOG))


def sched_pids():
    out = sh("docker exec %s pgrep -f 'sglang::scheduler' | sort | tr '\\n' ' '" % CONT)
    return out.split()


def req(method, path, body=None, t=300):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=t)
    c.request(method, path, None if body is None else json.dumps(body), {"Content-Type": "application/json"})
    return c, c.getresponse()


def prefill_started(off):
    """日志里从 off 起出现过 Prefill batch 就说明分块 prefill 开跑了。"""
    for _ in range(120):
        if "Prefill batch" in log_since(off):
            return True
        time.sleep(0.25)
    return False


def wait_gone(marker_off, tries=400):
    for _ in range(tries):
        log = log_since(marker_off)
        if "Traceback" in log or "NameError" in log:
            return "crash"
        time.sleep(0.5)
    return "ok"


results = []


def check(name, ok, detail=""):
    results.append(ok)
    print("  %s %s%s" % ("ok  " if ok else "FAIL", name, ("  —— " + detail) if (detail and not ok) else ""), flush=True)


def main():
    pids = sched_pids()
    if len(pids) < 4:
        print("环境错误：调度进程不到 4 个（%s），服务没起来" % pids)
        return 2
    base = logsize()
    # 一条约 36k token 的提示（分块 prefill 一块 8192，要跑 5 块，够在中途断开；上限 60000 是防分词结果变长）
    tok = json.loads(req("POST", "/tokenize", {"model": "qwen4", "messages": [{"role": "user", "content": "写一篇很长的文章。" * 9000}]})[1].read())["tokens"]
    long_ids = tok[:60000]
    print("长提示 %d 个 token；调度进程 %s" % (len(long_ids), " ".join(pids)), flush=True)

    # 1) 分块 prefill 中途取消（/generate 流式）
    off = logsize()
    c, r = req("POST", "/generate", {"input_ids": long_ids, "sampling_params": {"max_new_tokens": 64, "ignore_eos": True}, "stream": True})
    check("1) 长请求的分块 prefill 开跑了", prefill_started(off))
    c.close()  # 客户端断开
    time.sleep(4)
    check("1) 断开以后调度进程还是原来那 4 个", sched_pids() == pids, str(sched_pids()))
    check("1) 4 秒内日志里没有 Traceback / NameError", wait_gone(off, 8) == "ok", log_since(off)[-600:])

    # 2) 等待队列里取消：长请求 A 占着分块 prefill，B 排在队列里，断开 B
    off = logsize()
    a, ra = req("POST", "/generate", {"input_ids": long_ids, "sampling_params": {"max_new_tokens": 16, "ignore_eos": True}, "stream": True})
    check("2) A 的分块 prefill 开跑了", prefill_started(off))
    off_b = logsize()
    b, rb = req("POST", "/v1/chat/completions", {"model": "qwen4", "messages": [{"role": "user", "content": "1 加 1 等于几？"}], "max_tokens": 32, "stream": True})
    time.sleep(1.5)
    b.close()  # 这时 A 还在分块 prefill（独占的），B 只能在等待队列里
    time.sleep(3)
    check("2) B 断开以后调度进程还是原来那 4 个", sched_pids() == pids, str(sched_pids()))
    check("2) A 照常跑完", ra.status == 200 and len(ra.read()) > 0)
    a.close()
    log = log_since(off)
    check("2) 日志里没有 Traceback / NameError", "Traceback" not in log and "NameError" not in log, log[-600:])

    # 3) 取消之后服务还能正常用
    c, r = req("POST", "/v1/chat/completions", {"model": "qwen4", "messages": [{"role": "user", "content": "9 乘 9 等于几？只答数字。"}],
                                                 "max_tokens": 200, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
    out = json.loads(r.read())
    text = out["choices"][0]["message"]["content"] if r.status == 200 else ""
    check("3) 取消之后下一条请求正常（回答里有 81）", r.status == 200 and "81" in text, str(out)[:300])
    check("3) 调度进程自始至终是同一批", sched_pids() == pids)
    print("结果：", "全部通过" if all(results) else "有没过的")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
