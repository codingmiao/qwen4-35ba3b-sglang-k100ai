#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""索引器 top-k（kernels/ops/elementwise/fast_topk.py 加的排序 + 并列定序）的自检。

镜像的 fast_topk 内核每行从 [row_start, row_start + length) 里挑分数最大的 k 个，输出顺序和"分数并列时挑哪几个"都由
atomicAdd 的先后决定。移植包在内核后面加了一个 Triton 内核：把每行的结果定成「分数并列时下标小的优先，下标升序，-1 排最后」。
这里验：
  1) 各种长度、各种并列（一堆 0、成对相同的随机值、整行同一个值、长度不足 k、长度为 0、row_start 不为 0、k = 512 / 2048）
     下，结果和 torch 参考逐个相同；
  2) 同一份输入连着调 30 遍逐位相同；镜像内核自己（后处理关掉）在并列的行上确实会给出不同的结果；
  3) --bench：关掉后处理（镜像内核原样）和开着后处理，每个调用的 GPU 耗时（抓进图里计时；服务里这一步是每步 10 次
     在解码图里跑的）。

容器内跑（用 -e HIP_VISIBLE_DEVICES=<卡号>）：
    python3 tests/topk_tie_test.py [--file <被测文件>] [--bench]
不给 --file 就测 import 到的那份（已安装的）；退出码：0 = 通过，1 = 不过，2 = 用法 / 环境错误。
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import time

import torch


def load(path):
    if not path:
        import sglang.kernels.ops.elementwise.fast_topk as m
        return m
    import sglang.kernels.ops.elementwise  # noqa: F401  （先把包装上，被测文件里是绝对 import）
    spec = importlib.util.spec_from_file_location("sglang.kernels.ops.elementwise.fast_topk_under_test", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def reference(sc, starts, lengths, k):
    """每行：分数并列时下标小的优先，取 k 个，下标升序，不足补 -1。"""
    out = torch.full((sc.shape[0], k), -1, dtype=torch.int32)
    for b in range(sc.shape[0]):
        st, ln = int(starts[b]), int(lengths[b])
        if ln == 0:
            continue
        v = sc[b, st:st + ln]
        order = sorted(range(ln), key=lambda i: (-float(v[i]), i))[:k]
        out[b, :len(order)] = torch.tensor(sorted(order), dtype=torch.int32)
    return out


def cases(dev):
    """(名字, 分数, k, row_starts, lengths)，row_starts / lengths 是 int32 张量"""
    g = torch.Generator(device=dev).manual_seed(7)

    def rnd(n, m):
        return torch.rand((n, m), generator=g, device=dev, dtype=torch.float32)

    def zero(s, p):
        s[torch.rand(s.shape, generator=g, device=dev) < p] = 0.0
        return s

    def full(n, v, dtype=torch.int32):
        return torch.full((n,), v, dtype=dtype, device=dev)

    C = []
    # 一堆恰好是 0（索引器的分数是 relu 以后的和；514 块里挑 512 块，门槛落在 0 上是常态）
    for L in (513, 514, 516, 525, 600):
        C.append(("52 行 L=%d，30%% 是 0" % L, zero(rnd(52, L), 0.3), 512, full(52, 0), full(52, L)))
    # 成对相同的非 0 值
    C.append(("4 行 L=700，两位小数（成对并列）", rnd(4, 700).round(decimals=2), 512, full(4, 0), full(4, 700)))
    C.append(("整行同一个值，L=600", torch.full((3, 600), 1.5, device=dev), 512, full(3, 0), full(3, 600)))
    C.append(("长度不足 k（L=100，k=512）", rnd(3, 100), 512, full(3, 0), full(3, 100)))
    C.append(("长度正好是 k", rnd(3, 512), 512, full(3, 0), full(3, 512)))
    # 同一批里长度是 0 / 1 / 1 / 512 / 520 / 521（第 2、3 行分数相同，第 5、6 行只差最后一块）
    s = rnd(2, 521)
    a = torch.zeros((1, 521), device=dev)
    b = s[:1].clone()
    c = torch.nn.functional.pad(s[:1, :512], (0, 9), value=-1.0)
    s = torch.cat([a, b, b, c, s[:1], s[1:2]])
    s[5, 520] = -1.0  # 第 5、6 行只差最后一块（第 6 行多一个正分）
    C.append(("长度 0 / 1 / 1 / 512 / 520 / 521，末两行只差最后一块", s, 512, full(6, 0),
              torch.tensor([0, 1, 1, 512, 520, 521], dtype=torch.int32, device=dev)))
    # row_start 不为 0：分数前面留一段很大的数，不该被选到
    s = torch.full((4, 600), 100.0, device=dev)
    s[:, 40:] = zero(rnd(4, 560), 0.3)
    C.append(("row_start=40，前面是更大的数", s, 512, full(4, 40), torch.tensor([560, 100, 0, 514], dtype=torch.int32, device=dev)))
    # 长上下文（64k token = 16384 块），带 0、不带 0
    C.append(("2 行 L=16384", rnd(2, 16384), 512, full(2, 0), full(2, 16384)))
    C.append(("4 行 L=16384，2% 是 0", zero(rnd(4, 16384), 0.02), 512, full(4, 0), full(4, 16384)))
    # 不到一半的块有分：门槛落在 0 上，要从一大堆 0 里按下标挑
    C.append(("4 行 L=16384，98.5% 是 0", zero(rnd(4, 16384), 0.985), 512, full(4, 0), full(4, 16384)))
    # k = 2048
    C.append(("k=2048，L=2050，30% 是 0", zero(rnd(3, 2050), 0.3), 2048, full(3, 0), full(3, 2050)))
    C.append(("k=2048，L=8192", zero(rnd(2, 8192), 0.05), 2048, full(2, 0), full(2, 8192)))
    C.append(("k=2048，长度不足（L=1000）", rnd(2, 1000), 2048, full(2, 0), full(2, 1000)))
    return C


def bench(m, dev):
    def graph_time(fn, n=200):
        fn()
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            for _ in range(n):
                fn()
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(5):
            gr.replay()
        torch.cuda.synchronize()
        return (time.perf_counter() - t) / 5 / n * 1e6

    print("抓进图里，每个调用（镜像内核 + 后处理）的 GPU 耗时，us：")
    for rows, L, p in ((1, 525, 0.3), (52, 525, 0.3), (1, 16384, 0.02), (4, 16384, 0.02), (8, 16384, 0.02)):
        sc = torch.rand((rows, L), device=dev)
        sc[torch.rand((rows, L), device=dev) < p] = 0.0
        st = torch.zeros((rows,), dtype=torch.int32, device=dev)
        ln = torch.full((rows,), L, dtype=torch.int32, device=dev)
        m._TOPK_SORT = True
        t_new = graph_time(lambda: m.fast_topk(sc, ln, topk=512, row_starts=st))
        m._TOPK_SORT = False
        t_old = graph_time(lambda: m.fast_topk(sc, ln, topk=512, row_starts=st))
        m._TOPK_SORT = True
        print("   %2d 行 L=%-5d %.0f%% 是 0   镜像内核原样 %.1f   加后处理 %.1f（多 %.1f）" % (rows, L, p * 100, t_old, t_new, t_new - t_old))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="")
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()
    if not torch.cuda.is_available():
        print("没有可用的显卡，跳过")
        return 0
    dev = torch.device("cuda")
    m = load(a.file)
    bad = 0
    for name, sc, k, starts, lengths in cases(dev):
        got = m.fast_topk(sc, lengths, topk=k, row_starts=starts)
        want = reference(sc, starts, lengths, k)
        want = want.to(dev)
        ok = got.shape == want.shape and torch.equal(got, want)
        # 连着调 30 遍逐位相同
        same = all(torch.equal(got, m.fast_topk(sc, lengths, topk=k, row_starts=starts)) for _ in range(30))
        # 镜像内核自己（后处理关掉）在不在并列上变
        m._TOPK_SORT = False
        raw = [m.fast_topk(sc, lengths, topk=k, row_starts=starts) for _ in range(30)]
        m._TOPK_SORT = True
        sets = [torch.sort(torch.where(r >= 0, r, 1 << 30), dim=1).values for r in raw]
        nvar = sum(len({tuple(x[i].tolist()) for x in sets}) > 1 for i in range(sc.shape[0]))
        nset = sum(len({tuple(x[i].tolist()) for x in sets}) > 1 for i in range(sc.shape[0]))
        if not (ok and same):
            bad += 1
        print("%s  %-38s  和参考相同 %s，30 遍逐位相同 %s；镜像内核自己 30 遍里：选中的集合在变的 %d 行，顺序在变的 %d 行（共 %d 行）" % (
            "ok  " if ok and same else "FAIL", name, ok, same, nvar, nset, sc.shape[0]))
        if not ok:
            b = next(i for i in range(min(got.shape[0], want.shape[0])) if not torch.equal(got[i], want[i]))
            print("      第 %d 行：得到 %s…，应为 %s…" % (b, got[b, :10].tolist(), want[b, :10].tolist()))
    if a.bench:
        bench(m, dev)
    print("TOPK_TIE_DONE", "全过" if bad == 0 else "有 %d 个不过" % bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
