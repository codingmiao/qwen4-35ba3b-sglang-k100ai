#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""hc_mix（hyper-connection 低秩混合）融合内核的自检：结果对、逐位可复现。

背景：镜像里的 hc_mix_triton.py 用一个常驻内核 + fp32 原子加做 down 投影，求和顺序随
CTA 调度变化，贪心解码同一个提示两次的结果会跑偏（Qwen4-35B-A3B 在 K100_AI 上实测，
18 次里 13 次不一样，logprob 最大差 1.96）。移植包换成普通内核、固定求和顺序。
默认是三个内核的 v2（SGLANG_HC_MIX_V1=1 是两个内核的 v1，也一起验），这里用纯 torch 参考对拍，并检查：
  1) 精度：和参考实现对得上（bf16）；
  2) 复现：连跑多次逐位相同，旁边有别的内核在抢卡时也相同；
  3) cuda graph：抓进去的调用和 eager 逐位相同，重放之间也相同；
  4) 开关：SGLANG_HC_MIX_FUSED=0 时 fused_hc_mix_supported() 返回 False。

容器内跑；--expect-sha 是 files/ 里那个文件的 sha256，用来确认加载的是补丁版：
    PYTHONPATH=<overlay> python3 hc_mix_det_test.py --expect-sha <sha256>
退出码：0 = 通过（没有可用显卡时跳过）；1 = 不过；2 = 用法 / 环境错误。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import sys
import time

import torch
import torch.nn.functional as F

TOL_ABS = 0.02  # bf16 输出，实测最大偏差 0.0039


def ref_mix(x, w_down, w_up, hc):
    hs = x.shape[-1] // hc
    g = torch.sigmoid(F.linear(F.silu(F.linear(x, w_down) / hc), w_up)).unflatten(-1, (hc, hs))
    return (g * x.unflatten(-1, (hc, hs))).mean(-2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expect-sha")
    args = ap.parse_args()
    mod = importlib.import_module("sglang.srt.layers.hc_mix_triton")
    src = open(mod.__file__, "rb").read()
    sha = hashlib.sha256(src).hexdigest()
    print(f"加载的 hc_mix_triton.py：{mod.__file__}\n  sha256 {sha}")
    if args.expect_sha and sha != args.expect_sha:
        print("结果： FAIL（加载的不是补丁版）")
        return 1
    if not torch.cuda.is_available():
        print("没有可用的显卡，跳过")
        return 0
    if mod._ATOMIC:
        print("结果： FAIL（SGLANG_HC_MIX_ATOMIC=1 选的是镜像原版原子加内核，它本来就不确定）")
        return 1

    dev = torch.device("cuda")
    hc, hs, lowrank = 4, 2048, 256
    torch.manual_seed(0)
    w_down = torch.randn(lowrank, hc * hs, device=dev, dtype=torch.bfloat16) * 0.02
    w_up = torch.randn(hc * hs, lowrank, device=dev, dtype=torch.bfloat16) * 0.06
    failed = False

    def graph_us(x, n=50):
        s3 = torch.cuda.Stream()
        with torch.cuda.stream(s3):
            for _ in range(3):
                mod.fused_hc_mix(x, w_down, w_up, hc, hs)
        torch.cuda.synchronize()
        gg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gg):
            for _ in range(n):
                mod.fused_hc_mix(x, w_down, w_up, hc, hs)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(10):
            gg.replay()
        torch.cuda.synchronize()
        return (time.perf_counter() - t) / (10 * n) * 1e6

    # 默认 v2（三个内核），再切到 v1（两个内核）各验一遍。两种内核各抓 6 张图，
    # 一共 12 张：一个进程里抓图超过约 22 张以后所有内核都会变慢 3 倍，别再加。
    for version in ("v2", "v1"):
        mod._MIX_V1 = version == "v1"
        if mod._MIX_V1:
            print("  --- SGLANG_HC_MIX_V1=1：两个内核的 v1 ---")
        times = []
        for rows in (1, 2, 4, 8, 12, 16):
            x = torch.randn(rows, hc * hs, device=dev, dtype=torch.bfloat16)
            if not mod.fused_hc_mix_supported(x, w_down, w_up):
                print(f"  rows={rows:2d}  FAIL fused_hc_mix_supported() 返回 False")
                failed = True
                continue
            out = mod.fused_hc_mix(x, w_down, w_up, hc, hs)
            err = (out.float() - ref_mix(x, w_down, w_up, hc)).abs().max().item()
            ok = err <= TOL_ABS
            failed |= not ok
            print(f"  rows={rows:2d}  {'ok  ' if ok else 'FAIL'} 精度 max|diff|={err:.4f}")
            # 复现：另一个流上同时跑 GEMM 抢卡
            outs = [mod.fused_hc_mix(x, w_down, w_up, hc, hs) for _ in range(4)]
            s = torch.cuda.Stream()
            with torch.cuda.stream(s):
                for _ in range(4):
                    a = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
                    outs.append(mod.fused_hc_mix(x, w_down, w_up, hc, hs))
                    torch.mm(a, a)
            torch.cuda.synchronize()
            same = all(torch.equal(o, outs[0]) for o in outs[1:])
            failed |= not same
            print(f"          {'ok  ' if same else 'FAIL'} 复现 {len(outs)} 次逐位相同" + ("" if same else "  最大差 %.3g" % max((o.float() - outs[0].float()).abs().max().item() for o in outs[1:])))
            if rows not in (1, 4, 16):
                continue
            # cuda graph
            s2 = torch.cuda.Stream()
            with torch.cuda.stream(s2):
                mod.fused_hc_mix(x, w_down, w_up, hc, hs)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                go = mod.fused_hc_mix(x, w_down, w_up, hc, hs)
            torch.cuda.synchronize()
            replay = []
            for _ in range(3):
                g.replay()
                replay.append(go.clone())
            with torch.cuda.stream(s):
                torch.mm(torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16), torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16))
            g.replay()
            replay.append(go.clone())
            torch.cuda.synchronize()
            same = all(torch.equal(r, outs[0]) for r in replay)
            failed |= not same
            print(f"          {'ok  ' if same else 'FAIL'} cuda graph 重放 {len(replay)} 次和 eager 逐位相同")
            times.append(f"rows={rows}: {graph_us(x):.1f} us")
        print(f"  参考：{version} 在 cuda graph 里每次调用  " + "，".join(times) + "（Qwen4-35B-A3B 每步解码 81 次）")
    mod._MIX_V1 = False

    # 开关
    saved = mod._FUSED_MIX_MAX_ROWS
    mod._FUSED_MIX_MAX_ROWS = 0
    off = not mod.fused_hc_mix_supported(torch.randn(1, hc * hs, device=dev, dtype=torch.bfloat16), w_down, w_up)
    mod._FUSED_MIX_MAX_ROWS = saved
    failed |= not off
    print(f"  {'ok  ' if off else 'FAIL'} SGLANG_HC_MIX_FUSED=0 / _FUSED_MIX_MAX_ROWS=0 时回到 torch.compile 路径")

    # v2 装不下 k 的形状回落到 v1（k = 16*256 的倍数但不是 32*256 的倍数）
    k1 = 16 * 256 * 3
    w_d1 = torch.randn(lowrank, k1, device=dev, dtype=torch.bfloat16) * 0.02
    w_u1 = torch.randn(k1, lowrank, device=dev, dtype=torch.bfloat16) * 0.06
    x1 = torch.randn(2, k1, device=dev, dtype=torch.bfloat16)
    ok = mod.fused_hc_mix_supported(x1, w_d1, w_u1) and (
        mod.fused_hc_mix(x1, w_d1, w_u1, hc, k1 // hc).float() - ref_mix(x1, w_d1, w_u1, hc)
    ).abs().max().item() <= TOL_ABS
    failed |= not ok
    print(f"  {'ok  ' if ok else 'FAIL'} k={k1}（32*256 不整除）走 v1 的形状也算得对")

    print("结果：", "FAIL" if failed else "全部通过")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
