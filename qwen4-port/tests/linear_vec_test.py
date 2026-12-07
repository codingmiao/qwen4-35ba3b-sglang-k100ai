#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""小批量线性层向量内核（quantization/unquant.py）的自检：结果对、接得上、图里一样。

没量化的线性层在 UnquantizedLinearMethod.apply 里走 F.linear。一批输入是 1~8 行、每卡权重形状 (N, K) 和行数 M 都在
_HC_LINEAR_VEC_CONFIGS 表里时移植包改走向量内核（和 lm_head 的是同一个），其余照旧。这里验：
  1) 表里每一项的内核结果对 fp32 参考，也和 F.linear 对得上（都是 bf16 输出，差在末位）；
  2) UnquantizedLinearMethod.apply 接上了：表里的走内核，表外的行数（M > 8）、量过不划算的 (N, K, M)、别的形状、
     fp16、三维、不连续、带 bias 走 F.linear；
  3) cuda graph：抓进去的内核和 eager 逐位相同，换了输入重放也相同；
  4) 开关：SGLANG_HC_LINEAR_VEC=0 时回到 F.linear（本进程里改 + 另起进程看环境变量），LOG 开关能记日志；
  5) 参考：图里的耗时，内核对 F.linear。

容器内跑；--expect-sha 是 files/srt/layers/quantization/unquant.py 的 sha256，用来确认加载的是包里这一份：
    PYTHONPATH=<overlay> python3 linear_vec_test.py --expect-sha <sha256>
退出码：0 = 通过（没有可用显卡时跳过）；1 = 不过；2 = 用法 / 环境错误。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import logging
import os
import subprocess
import sys
import time

import torch

TOL = 0.05  # bf16 输出对 fp32 参考，实测最大偏差 0.004 以内
TOL_MM = 0.03  # 内核对 F.linear，都是 bf16


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expect-sha")
    args = ap.parse_args()
    mod = importlib.import_module("sglang.srt.layers.quantization.unquant")
    got = hashlib.sha256(open(mod.__file__, "rb").read()).hexdigest()
    print(f"加载的 unquant.py：{mod.__file__}\n  sha256 {got}")
    if args.expect_sha and args.expect_sha != got:
        print("结果： FAIL（加载的不是包里这一份）")
        return 1
    if not torch.cuda.is_available() or torch.version.hip is None:
        print("没有可用的 HIP 显卡，跳过")
        return 0
    failed = False

    def check(ok, msg):
        nonlocal failed
        failed |= not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {msg}")

    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(0)
    if not mod._HC_LINEAR_VEC_ENABLED:
        print("这台机器上开关是关的（不是 hcu，或 SGLANG_HC_LINEAR_VEC=0），跳过")
        return 0
    meth = mod.UnquantizedLinearMethod()

    class Layer:
        pass

    def run(x, W, bias=None):
        layer = Layer()
        layer.weight = W
        return meth.apply(layer, x, bias)

    def mk(m, k, n):
        return ((torch.randn(m, k, generator=g, device=dev) * 0.5).to(torch.bfloat16),
                (torch.randn(n, k, generator=g, device=dev) * 0.02).to(torch.bfloat16))

    # 1) 表里每一项
    items = sorted((n, k, m) for (n, k), ms in mod._HC_LINEAR_VEC_CONFIGS.items() for m in ms)
    for n, k, m in items:
        x, W = mk(m, k, n)
        BN, BK, _, _ = mod._HC_LINEAR_VEC_CONFIGS[(n, k)][m]
        check(n % BN == 0 and k % BK == 0, f"({n}, {k}) M={m}：配置 BN={n and BN} BK={BK} 能整除")
        check(mod.hc_linear_vec_supported(x, W), f"({n}, {k}) M={m}：supported 为 True")
        out = run(x, W)
        ref = x.float() @ W.float().T
        mm = torch.nn.functional.linear(x, W)
        d = (out.float() - ref).abs().max().item()
        dmm = (out.float() - mm.float()).abs().max().item()
        frac = (out != mm).float().mean().item()
        check(out.shape == (m, n) and out.dtype == torch.bfloat16 and out.is_contiguous(), f"({n}, {k}) M={m}：输出 [{m}, {n}] bf16 连续")
        check(d <= TOL, f"({n}, {k}) M={m}：对 fp32 参考 max|d| {d:.4f}")
        check(dmm <= TOL_MM, f"({n}, {k}) M={m}：对 F.linear max|d| {dmm:.4f}（{frac * 100:.1f}% 的元素差一个 bf16 末位）")

    # 2）表外的一律走 F.linear
    x, W = mk(12, 2048, 3072)
    check(not mod.hc_linear_vec_supported(x, W), "(3072, 2048) M=12：表里没有，走 F.linear")
    x, W = mk(12, 2048, 2048)
    check(not mod.hc_linear_vec_supported(x, W), "(2048, 2048) M=12：表的批大小最大到 8，走 F.linear")
    x, W = mk(8, 2048, 8192)
    check(not mod.hc_linear_vec_supported(x, W), "(8192, 2048) M=8：量过更慢，走 F.linear")
    x, W = mk(4, 2048, 2560)
    check(not mod.hc_linear_vec_supported(x, W), "(2560, 2048) M=4：量过持平，走 F.linear")
    x, W = mk(1, 2048, 4096)
    check(not mod.hc_linear_vec_supported(x, W), "(4096, 2048) M=1：表里没有，走 F.linear")
    x, W = mk(4, 1024, 2048)
    check(not mod.hc_linear_vec_supported(x, W), "(2048, 1024) M=4：量过是持平，走 F.linear")
    x, W = mk(1, 2048, 640)
    check(not mod.hc_linear_vec_supported(x.float().half(), W), "fp16 的输入：走 F.linear")
    bad = torch.zeros(2, 2 * 2048, dtype=torch.bfloat16, device=dev)[:, ::2]
    check(not mod.hc_linear_vec_supported(bad, W), "不连续的输入：走 F.linear")
    check(not mod.hc_linear_vec_supported(x[None], W), "三维的输入：走 F.linear")
    b = torch.zeros(640, dtype=torch.bfloat16, device=dev)
    check(not mod.hc_linear_vec_supported(x, W, b), "带 bias：走 F.linear")
    check(not mod.hc_linear_vec_supported(x, W[:, ::2]), "权重不连续：走 F.linear")
    out = run(x, W, b)
    check(torch.equal(out, torch.nn.functional.linear(x, W, b)), "带 bias 的结果等于 F.linear(x, W, b)")

    # apply 的结果到底是哪条路算的
    def which(x, W, bias=None):
        r = run(x, W, bias)
        if mod.hc_linear_vec_supported(x, W, bias) and torch.equal(r, mod.hc_linear_vec(x, W)):
            return "vec"
        if torch.equal(r, torch.nn.functional.linear(x, W, bias)):
            return "mm"
        return "?"

    for n, k, m in items[:1] + items[-2:]:
        x, W = mk(m, k, n)
        check(which(x, W) == "vec", f"apply ({n}, {k}) M={m}：走向量内核")
    x, W = mk(1, 2048, 4096)
    check(which(x, W) == "mm", "apply (4096, 2048) M=1：走 F.linear")

    # 3) cuda graph
    for n, k, m in ((3072, 2048, 1), (2048, 2048, 4), (8192, 2048, 2)):
        x, W = mk(m, k, n)
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            run(x, W)
        torch.cuda.synchronize()
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            go = run(x, W)
        torch.cuda.synchronize()
        check(int((go != 0).sum()) == 0, f"cuda graph ({n}, {k}) M={m}：（准备）抓图不执行内核，图里的输出还是 0")
        cg.replay()
        torch.cuda.synchronize()
        eager = run(x, W)
        check(torch.equal(go, eager), f"cuda graph ({n}, {k}) M={m}：重放出来的结果和 eager 逐位相同")
        x.copy_((torch.randn(m, k, generator=g, device=dev) * 0.5).to(torch.bfloat16))
        cg.replay()
        torch.cuda.synchronize()
        eager2 = run(x, W)
        ref2 = x.float() @ W.float().T
        check(torch.equal(go, eager2) and (go.float() - ref2).abs().max().item() <= TOL,
              f"cuda graph ({n}, {k}) M={m}：换了输入重放，等于 eager，对 fp32 参考 max|d| {(go.float() - ref2).abs().max().item():.4f}")

    # 4) 开关
    x, W = mk(1, 2048, 3072)
    saved = mod._HC_LINEAR_VEC_ENABLED
    mod._HC_LINEAR_VEC_ENABLED = False
    off = which(x, W)
    mod._HC_LINEAR_VEC_ENABLED = saved
    check(off == "mm", "开关关掉（进程内改 _HC_LINEAR_VEC_ENABLED）：apply 走 F.linear")
    saved_log = mod._HC_LINEAR_VEC_LOG
    mod._HC_LINEAR_VEC_LOG = True
    mod._HC_LINEAR_VEC_SEEN.clear()
    rec = []

    class H(logging.Handler):
        def emit(self, r):
            rec.append(r.getMessage())

    h = H()
    lg = logging.getLogger(mod.__name__)
    lg.addHandler(h)
    lg.setLevel(logging.INFO)
    run(x, W)
    run(x, W)
    mod._HC_LINEAR_VEC_LOG = saved_log
    lg.removeHandler(h)
    check(rec == ["线性层小批量走向量内核：N=3072 K=2048 M=1"], f"LOG 开关：同一个 (N, K, M) 只记一次，记的是 {rec}")
    code = ("import torch, sglang.srt.layers.quantization.unquant as m; "
            "print(m.hc_linear_vec_supported(torch.zeros(1, 2048, dtype=torch.bfloat16, device='cuda'), "
            "torch.zeros(3072, 2048, dtype=torch.bfloat16, device='cuda')))")
    for val, want in (("0", "False"), ("1", "True")):
        env = dict(os.environ, SGLANG_HC_LINEAR_VEC=val, PYTHONWARNINGS="ignore")
        p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=600)
        check(p.returncode == 0 and p.stdout.strip().endswith(want), f"SGLANG_HC_LINEAR_VEC={val} 起的进程：supported 为 {want}")

    # 5) 参考：图里的耗时
    def us(fn, n=10):
        fn()
        torch.cuda.synchronize()
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            fn()
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            for _ in range(n):
                fn()
        torch.cuda.synchronize()
        best = 1e9
        for _ in range(3):
            t = time.perf_counter()
            for _ in range(10):
                cg.replay()
            torch.cuda.synchronize()
            best = min(best, (time.perf_counter() - t) / (10 * n) * 1e6)
        return best

    print("  参考（cuda graph 里，us）：", flush=True)
    for n, k, m in items:
        # 一个进程里抓的图别超过 16 张（抓多了内核会变慢）：这里 6 个形状 × 2 = 12 张，加上前面 3 张
        if (n, m) not in ((3072, 1), (3072, 4), (2048, 1), (2048, 4), (8192, 1), (640, 1)):
            continue
        x, W = mk(m, k, n)
        mb = W.numel() * 2 / 1e6
        t1 = us(lambda: mod.hc_linear_vec(x, W))
        t2 = us(lambda: torch.nn.functional.linear(x, W))
        print(f"    ({n}, {k}) M={m} 权重 {mb:5.2f} MB：向量内核 {t1:6.1f}（{mb / t1 * 1e3:4.0f} GB/s）  F.linear {t2:6.1f}（{mb / t2 * 1e3:4.0f} GB/s）", flush=True)
    print("结果：", "FAIL" if failed else "全部通过")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
