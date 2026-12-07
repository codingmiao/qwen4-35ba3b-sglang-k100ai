#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""小批量 lm_head 向量内核（logits_processor.py）的自检：结果对、接得上、图里一样。

lm_head 是 bf16 的 [M, K] × [K, V]。M 是 1 / 2 / 4 / 8 时移植包走向量内核（每行输入一个 fp32 累加器），
其余走原来的 torch.matmul。这里验：
  1) 四个 M 的内核结果对 fp32 参考，也和 torch.matmul 对得上（都是 bf16 输出，差在末位）；
  2) LogitsProcessor._compute_lm_head 接上了：M=1/2/4/8 走内核，3、5、16 行、fp16、不连续的输入都走 matmul；
  3) cuda graph：抓进去的内核和 eager 逐位相同，换了输入重放也相同；
  4) 开关：SGLANG_HC_LM_HEAD_VEC=0 时回到 matmul（本进程里改开关 + 另起一个进程看环境变量）；
  5) 参考：图里的耗时，内核对 torch.matmul。

容器内跑；--expect-sha 是 files/srt/layers/logits_processor.py 的 sha256，用来确认加载的是包里这一份：
    PYTHONPATH=<overlay> python3 lm_head_vec_test.py --expect-sha <sha256>
退出码：0 = 通过（没有可用显卡时跳过）；1 = 不过；2 = 用法 / 环境错误。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import os
import subprocess
import sys
import time

import torch

V, K = 62080, 2048  # TP=4 时每卡的 lm_head 权重 [62080, 2048]
TOL = 0.05  # bf16 输出对 fp32 参考，实测最大偏差 0.004~0.007
TOL_MM = 0.03  # 内核对 torch.matmul，都是 bf16，实测 0.016 以内


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expect-sha")
    args = ap.parse_args()
    mod = importlib.import_module("sglang.srt.layers.logits_processor")
    got = hashlib.sha256(open(mod.__file__, "rb").read()).hexdigest()
    print(f"加载的 logits_processor.py：{mod.__file__}\n  sha256 {got}")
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
    W = (torch.randn(V, K, generator=g, device=dev) * 0.02).to(torch.bfloat16)
    check(sorted(mod._LM_HEAD_VEC_CONFIGS) == [1, 2, 4, 8], "内核的批大小表是 1 / 2 / 4 / 8")
    check(mod.lm_head_vec_supported(torch.zeros(1, K, dtype=torch.bfloat16, device=dev), W), "M=1、bf16、连续：走向量内核")
    for m in (3, 5, 12, 16, 64):
        check(not mod.lm_head_vec_supported(torch.zeros(m, K, dtype=torch.bfloat16, device=dev), W), f"M={m}：走 torch.matmul")
    check(not mod.lm_head_vec_supported(torch.zeros(1, K, dtype=torch.float16, device=dev), W), "fp16 的输入：走 torch.matmul")
    check(not mod.lm_head_vec_supported(torch.zeros(2, 2 * K, dtype=torch.bfloat16, device=dev)[:, ::2], W),
          "不连续的输入：走 torch.matmul")
    check(not mod.lm_head_vec_supported(torch.zeros(1, K + 2, dtype=torch.bfloat16, device=dev), torch.zeros(V, K + 2, dtype=torch.bfloat16, device=dev)),
          "K 不是 BK 的整数倍：走 torch.matmul")
    check(not mod.lm_head_vec_supported(torch.zeros(1, K, dtype=torch.bfloat16, device=dev), torch.zeros(V + 4, K, dtype=torch.bfloat16, device=dev)),
          "V 不能被 BN 整除：走 torch.matmul")

    # 1) 四个 M 的结果
    xs = {}
    for m in (1, 2, 4, 8):
        x = (torch.randn(m, K, generator=g, device=dev) * 0.5).to(torch.bfloat16)
        xs[m] = x
        out = mod.lm_head_vec(x, W)
        ref = x.float() @ W.float().T
        mm = torch.matmul(x, W.T)
        d = (out.float() - ref).abs().max().item()
        dmm = (out.float() - mm.float()).abs().max().item()
        frac = (out != mm).float().mean().item()
        argmax_same = torch.equal(out.argmax(-1), mm.argmax(-1))
        check(out.shape == (m, V) and out.dtype == torch.bfloat16 and out.is_contiguous(), f"M={m}：输出 [M, V] bf16 连续")
        check(d <= TOL, f"M={m}：对 fp32 参考 max|d| {d:.4f}")
        check(dmm <= TOL_MM, f"M={m}：对 torch.matmul max|d| {dmm:.4f}（{frac * 100:.1f}% 的元素差一个 bf16 末位）")
        check(argmax_same, f"M={m}：每行的最大值位置和 torch.matmul 相同")

    # 2）接上了：LogitsProcessor._compute_lm_head
    class Head:
        pass

    head = Head()
    head.weight = W
    lp = mod.LogitsProcessor.__new__(mod.LogitsProcessor)
    lp.use_fp32_lm_head = False
    lp.rl_on_policy_target = None

    def which(hs):
        """返回 _compute_lm_head 的结果是哪条路算的：对两条路各自的结果逐位比。"""
        r = lp._compute_lm_head(hs, head)
        if mod.lm_head_vec_supported(hs, W) and torch.equal(r, mod.lm_head_vec(hs, W)):
            return "vec"
        if torch.equal(r, torch.matmul(hs.to(W.dtype), W.T)):
            return "mm"
        return "?"

    for m in (1, 2, 4, 8):
        check(which(xs[m]) == "vec", f"_compute_lm_head M={m}：走向量内核")
    for m in (3, 5, 16):
        check(which((torch.randn(m, K, generator=g, device=dev) * 0.5).to(torch.bfloat16)) == "mm", f"_compute_lm_head M={m}：走 torch.matmul")

    # 3) cuda graph
    for m in (1, 4):
        x = xs[m].clone()
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            mod.lm_head_vec(x, W)
        torch.cuda.synchronize()
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            go = mod.lm_head_vec(x, W)
        torch.cuda.synchronize()
        check(int((go != 0).sum()) == 0, f"cuda graph M={m}：（准备）抓图不执行内核，图里的输出还是 0")
        cg.replay()
        torch.cuda.synchronize()
        eager = mod.lm_head_vec(x, W)
        check(torch.equal(go, eager), f"cuda graph M={m}：重放出来的结果和 eager 逐位相同")
        x.copy_((torch.randn(m, K, generator=g, device=dev) * 0.5).to(torch.bfloat16))
        cg.replay()
        torch.cuda.synchronize()
        eager2 = mod.lm_head_vec(x, W)
        r1 = go.clone()
        cg.replay()
        torch.cuda.synchronize()
        ref2 = x.float() @ W.float().T
        check(torch.equal(go, r1) and torch.equal(go, eager2) and (go.float() - ref2).abs().max().item() <= TOL,
              f"cuda graph M={m}：换了输入重放两次结果相同，等于 eager，对 fp32 参考 max|d| {(go.float() - ref2).abs().max().item():.4f}")

    # 4) 开关
    saved = mod._LM_HEAD_VEC_ENABLED
    mod._LM_HEAD_VEC_ENABLED = False
    off = which(xs[1])
    mod._LM_HEAD_VEC_ENABLED = saved
    check(off == "mm", "开关关掉（进程内改 _LM_HEAD_VEC_ENABLED）：_compute_lm_head 走 torch.matmul")
    code = ("import torch, sglang.srt.layers.logits_processor as m; "
            "print(m.lm_head_vec_supported(torch.zeros(1, 2048, dtype=torch.bfloat16, device='cuda'), "
            "torch.zeros(4096, 2048, dtype=torch.bfloat16, device='cuda')))")
    env = dict(os.environ, SGLANG_HC_LM_HEAD_VEC="0", PYTHONWARNINGS="ignore")
    p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=600)
    check(p.returncode == 0 and p.stdout.strip().endswith("False"), "SGLANG_HC_LM_HEAD_VEC=0 起的进程：lm_head_vec_supported 为 False")
    env = dict(os.environ, SGLANG_HC_LM_HEAD_VEC="1", PYTHONWARNINGS="ignore")
    p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=600)
    check(p.returncode == 0 and p.stdout.strip().endswith("True"), "SGLANG_HC_LM_HEAD_VEC=1 起的进程：为 True")

    # 5) 参考：图里的耗时
    def us(fn, n=5):
        fn()
        torch.cuda.synchronize()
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

    for m in (1, 2, 4, 8):
        x = xs[m]
        print(f"  参考：M={m}，[M, {K}] × [{K}, {V}] bf16 在 cuda graph 里：向量内核 {us(lambda: mod.lm_head_vec(x, W)):6.1f} us，"
              f"torch.matmul {us(lambda: torch.matmul(x, W.T)):6.1f} us")
    print("结果：", "FAIL" if failed else "全部通过")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
