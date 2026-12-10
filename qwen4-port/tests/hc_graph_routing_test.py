#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""慢图改道（srt/model_executor/runner/decode_cuda_graph_runner.py）的自检，不用卡。

这里验的是判定和改道表（纯计算），加上接线；量图本身合不合规（四张卡对齐、不搞坏服务）要在服务上验：
启动日志里有一行 HC decode graph timing，各并发的纯解码对得上。

  1) 判慢图：健康的图每步耗时和批大小成直线，判不出慢的；启动里量到的那种（bs4 比别的慢 15 ms）判出 [4]；
     另一次启动里 bs2 和 bs16 慢，判出 [2, 16]；带噪声的随机数不误判；只抓了两张图时不判
  2) 改道表：慢的 bs 改到比它大的最小一张健康图（bs1 慢也一样：垫一个空位到 bs2 的图上）；最大的那张慢了没有地方改（只报警，不在表里）
  3) 接线：load_batch 里垫到图上的那一步后面接着改道；capture 的末尾做判定；开关 SGLANG_HC_GRAPH_ROUTING 默认开

容器内跑（装了包里的文件以后）：
    PYTHONPATH=<overlay> python3 hc_graph_routing_test.py --expect-sha <sha256>
--expect-sha 是 files/srt/model_executor/runner/decode_cuda_graph_runner.py 的 sha256，用来确认加载的是包里这一份。
退出码：0 = 通过；1 = 不过；2 = 用法 / 环境错误。
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import random
import sys

# 启动里的两次实测（各图每步毫秒，批 1 / 2 / 4 / 8 / 12 / 16）
BOOT_BS4 = {1: 13.05, 2: 15.83, 4: 32.42, 8: 19.62, 12: 22.95, 16: 25.80}
BOOT_BS2_16 = {1: 13.0, 2: 32.0, 4: 16.5, 8: 19.7, 12: 23.0, 16: 42.0}
SIZES = [1, 2, 4, 8, 12, 16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expect-sha", default="")
    args = ap.parse_args()
    try:
        from sglang.srt.model_executor.runner import decode_cuda_graph_runner as m
    except Exception as e:  # 没 torch / 没 sglang
        print("环境错误：导入不了 decode_cuda_graph_runner：%r" % (e,))
        return 2
    if args.expect_sha:
        got = hashlib.sha256(open(m.__file__, "rb").read()).hexdigest()
        if got != args.expect_sha:
            print("不过：加载的不是包里的 decode_cuda_graph_runner.py（sha256 %s…）" % got[:12])
            return 1
    bad = []

    def check(name, cond, detail=""):
        print(("通过  " if cond else "不过  ") + name + ("  " + detail if detail and not cond else ""))
        bad.append(not cond)

    # 1) 判慢图
    healthy = {b: 13.1 + 0.8 * b for b in SIZES}
    check("健康的图（和批大小成直线）判不出慢图", m._hc_slow_graph_sizes(healthy) == [], str(m._hc_slow_graph_sizes(healthy)))
    check("bs4 慢的那次启动判出 [4]", m._hc_slow_graph_sizes(BOOT_BS4) == [4], str(m._hc_slow_graph_sizes(BOOT_BS4)))
    check("bs2 和 bs16 慢的那次启动判出 [2, 16]", m._hc_slow_graph_sizes(BOOT_BS2_16) == [2, 16], str(m._hc_slow_graph_sizes(BOOT_BS2_16)))
    # 噪声幅度取启动里见过的：同一张图两次启动差 1~3 ms
    rng = random.Random(7)
    fp = 0
    for _ in range(5000):
        k = rng.choice([4, 6, 8])
        sizes = sorted(rng.sample(range(1, 33), k))
        fp += bool(m._hc_slow_graph_sizes({b: 13.1 + 0.8 * b + rng.gauss(0, 1.2) for b in sizes}))
    check("带 1.2 ms 噪声的 5000 组随机耗时没有误判", fp == 0, "误判 %d 组" % fp)
    check("只抓了两张图时不判（两点总在一条线上）", m._hc_slow_graph_sizes({1: 13.0, 4: 40.0}) == [])

    # 2) 改道表
    check("bs4 慢 → 改到 bs8", m._hc_graph_routing([4], SIZES) == {4: 8}, str(m._hc_graph_routing([4], SIZES)))
    check("bs2 慢 → 改到 bs4；bs16 慢没有更大的图，不在表里", m._hc_graph_routing([2, 16], SIZES) == {2: 4}, str(m._hc_graph_routing([2, 16], SIZES)))
    check("bs1 慢 → 改到 bs2（垫一个空位）", m._hc_graph_routing([1], SIZES) == {1: 2}, str(m._hc_graph_routing([1], SIZES)))
    check("bs1 和 bs4 慢 → 2 和 8", m._hc_graph_routing([1, 4], SIZES) == {1: 2, 4: 8})
    check("没有慢图时表是空的", m._hc_graph_routing([], SIZES) == {})
    check("全部慢图时表是空的（只报警）", m._hc_graph_routing(SIZES, SIZES) == {})
    check("抓图列表里没有 4 时 bs3 → bs8，bs2 慢 → bs8", m._hc_graph_routing([2], [1, 2, 8, 16]) == {2: 8})

    # 3) 接线
    src = inspect.getsource(m)
    i_pad = src.index("                bs = self._pad_to_bucket(raw_bs, self.capture_bs)\n")
    check("load_batch 里垫到图上的那一步后面接着改道",
          src[i_pad:].split("padded_num_tokens = bs * self.captured_req_width", 1)[0].count("_hc_graph_route.get(bs, bs)") == 1)
    cap = inspect.getsource(m.DecodeCudaGraphRunner.capture)
    tail = cap[cap.rindex("self._profiler = None"):]
    calls = [ln.strip() for ln in tail.splitlines() if "(" in ln and not ln.strip().startswith(("self._profiler", "#", "or ", "and ", "if ("))]
    check("判定在 capture 的末尾、剖析收尾（self._profiler = None）以后，后面只剩注释",
          calls == ["self._hc_graph_route = _hc_decide_graph_routing(self)"], str(calls))
    init = inspect.getsource(m.DecodeCudaGraphRunner.__init__)
    check("__init__ 里先把改道表设成 None", "self._hc_graph_route = None" in init)
    check("开关 SGLANG_HC_GRAPH_ROUTING 读的是环境变量", 'os.environ.get("SGLANG_HC_GRAPH_ROUTING", "1")' in src)
    check("门槛 6 ms、每张图计时 20 次", m.HC_GRAPH_SLOW_MS == 6.0 and m.HC_GRAPH_REPLAYS == 20)

    print("%d 项里 %d 项不过" % (len(bad), sum(bad)))
    return 1 if any(bad) else 0


if __name__ == "__main__":
    sys.exit(main())
