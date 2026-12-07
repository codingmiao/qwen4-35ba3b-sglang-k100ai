#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""K/V FP4 舍入（fp4_fake_quant.py）的 Triton 路径自检：和 torch 版逐位相同、能抓进 cuda graph。

背景：Qwen4 的 10 个 attention 层每层对压缩后的 K、V 各做一次 FP4 假量化，torch 版一次要发
十五六个小算子，其中求每 16 个数的最大绝对值那一步在 K100_AI 上 8192 行要 1.1 ms。
这里用 torch 版（包里保留，SGLANG_KV_FP4_FAST=0 就走它）逐位对拍，检查：
  1) 逐位相同：各种形状、各种量级（scale 落在 e4m3 的次正规段 / 正常段 / 上限 448 / 下限 2^-9）、
     恰好落在两档正中间的数、正负零；
  2) 开关：SGLANG_KV_FP4_FAST=0 时入口走 torch 版；
  3) cuda graph：抓进去的调用和 eager 逐位相同，重放之间也相同。

容器内跑；--expect-sha 是 files/ 里 fp4_fake_quant.py 的 sha256，用来确认加载的是补丁版：
    PYTHONPATH=<overlay> python3 kv_fp4_fast_test.py --expect-sha <sha256>
退出码：0 = 通过（或在非 HIP 设备上跳过）；1 = 不过；2 = 用法 / 环境错误。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import os
import sys
import time


def cases(torch, n, d, seed):
    """生成几组输入，覆盖 scale 的各种取值段。"""
    g = torch.Generator(device="cuda").manual_seed(seed)
    out = []
    for name, std in (("randn*1", 1.0), ("randn*0.01", 0.01), ("randn*300", 300.0), ("randn*1e-5", 1e-5)):
        out.append((name, torch.randn(n, d, generator=g, device="cuda", dtype=torch.float32).mul(std).to(torch.bfloat16)))
    out.append(("全 0", torch.zeros(n, d, device="cuda", dtype=torch.bfloat16)))
    # e2m1 两档的正中间：除以 scale 以后落在 0.25 / 0.75 / 1.25 / 1.75 / 2.5 / 3.5 / 5.0 上，偶数舍入的方向要对
    mid = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.5, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0, 0.0],
                       device="cuda", dtype=torch.float32)
    for scale in (2.0**-9, 2.0**-9 * 1.375, 0.01171875, 0.015625, 0.02, 1.0, 64.0, 72.0, 448.0):
        tile = (mid * scale).reshape(1, 16).to(torch.bfloat16)
        out.append((f"正中间 scale={scale}", tile.repeat(n, d // 16).contiguous()))
    # 负零、极小值
    z = torch.zeros(n, d, device="cuda", dtype=torch.bfloat16)
    z[:, 1::2] = -0.0
    out.append(("正负零", z))
    out.append(("最小次正规", torch.full((n, d), 9.2e-41, device="cuda", dtype=torch.bfloat16)))
    return out


def bits(t):
    import torch
    return t.contiguous().view(torch.int16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expect-sha", default=None, help="files/ 版 fp4_fake_quant.py 的 sha256")
    args = ap.parse_args()
    try:
        import torch  # noqa: F401
    except Exception as e:
        print(f"环境错误：import torch 失败（{e}）。容器内先 source /opt/dtk/env.sh")
        return 2
    if not torch.cuda.is_available():
        print("SKIP：看不到 GPU（HIP_VISIBLE_DEVICES 为空？）")
        return 0
    fp4 = importlib.import_module("sglang.kernels.ops.quantization.fp4_fake_quant")
    if args.expect_sha:
        got = hashlib.sha256(open(fp4.__file__, "rb").read()).hexdigest()
        if got != args.expect_sha:
            print(f"FAIL：加载的 {fp4.__file__} 不是移植包里的版本（sha256 {got[:12]}… != {args.expect_sha[:12]}…）")
            return 1
    print(f"设备：{torch.cuda.get_device_name(0)}  fp4={fp4.__file__}  _HAS_TRITON={fp4._HAS_TRITON}")
    x = torch.zeros(8, 512, device="cuda", dtype=torch.bfloat16)
    if not fp4._use_triton_kv_fp4(x):
        print("SKIP：这台设备不走 Triton 路径（不是 HIP，或者 SGLANG_KV_FP4_FAST=0）")
        return 0

    failed = False
    total = 0
    for n, d in ((1, 512), (16, 512), (17, 512), (333, 512), (1000, 256), (8192, 512), (8192, 1024), (3, 16)):
        for seed in (0, 1):
            for name, t in cases(torch, n, d, seed):
                fast = fp4.fake_quant_compressed_kv(t)
                ref = fp4.fake_quant_compressed_kv_torch(t)
                same = fast.shape == ref.shape and fast.dtype == ref.dtype and torch.equal(bits(fast), bits(ref))
                total += 1
                if not same:
                    failed = True
                    bad = (bits(fast) != bits(ref)).nonzero()[:3].tolist()
                    print(f"  FAIL n={n} d={d} {name}: 不同 {int((bits(fast) != bits(ref)).sum())} 个，前几处 {bad}  "
                          f"fast {[fast[i, j].item() for i, j in bad]}  ref {[ref[i, j].item() for i, j in bad]}")
    print(f"逐位对拍 {total} 组：{'FAIL' if failed else '全部逐位相同'}")

    # 非连续的输入（按步长切出来的）也逐位相同
    big = torch.randn(900, 1024, device="cuda", dtype=torch.float32).to(torch.bfloat16)
    view = big[::3, ::2]
    same = torch.equal(bits(fp4.fake_quant_compressed_kv(view)), bits(fp4.fake_quant_compressed_kv_torch(view)))
    failed |= not same
    print(f"非连续输入（[::3, ::2]）：逐位相同 {same}")

    # 开关关掉时走 torch 版
    os.environ["SGLANG_KV_FP4_FAST"] = "0"
    off = not fp4._use_triton_kv_fp4(x) and torch.equal(bits(fp4.fake_quant_compressed_kv(x)), bits(fp4.fake_quant_compressed_kv_torch(x)))
    os.environ["SGLANG_KV_FP4_FAST"] = "1"
    failed |= not off
    print(f"开关关掉（SGLANG_KV_FP4_FAST=0）：走 torch 版 {off}")

    # cuda graph：抓进去的调用和 eager 逐位相同，换了输入重放也和 torch 版逐位相同
    for n in (1, 16):
        t = torch.randn(n, 512, device="cuda", dtype=torch.float32).to(torch.bfloat16)
        eager = fp4.fake_quant_compressed_kv(t).clone()
        torch.cuda.synchronize()
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                o = fp4.fake_quant_compressed_kv(t)
        torch.cuda.synchronize()
        g.replay()
        torch.cuda.synchronize()
        same1 = torch.equal(bits(o), bits(eager))
        t.copy_(torch.randn(n, 512, device="cuda", dtype=torch.float32).to(torch.bfloat16))
        g.replay()
        torch.cuda.synchronize()
        same2 = torch.equal(bits(o), bits(fp4.fake_quant_compressed_kv_torch(t)))
        failed |= not (same1 and same2)
        print(f"cuda graph n={n}：重放和 eager 逐位相同 {same1}；换输入后重放和 torch 版逐位相同 {same2}")
    del g, o

    # 顺手记一笔速度（只记录，不判过/不过）
    for n in (1, 16, 512, 8192):
        t = torch.randn(n, 512, device="cuda", dtype=torch.float32).to(torch.bfloat16)
        for _ in range(5):
            fp4.fake_quant_compressed_kv_torch(t)
            fp4.fake_quant_compressed_kv(t)
        torch.cuda.synchronize()
        res = {}
        for name, fn in (("torch", fp4.fake_quant_compressed_kv_torch), ("triton", fp4.fake_quant_compressed_kv)):
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(50):
                fn(t)
            torch.cuda.synchronize()
            res[name] = (time.time() - t0) / 50 * 1e3
        print(f"  参考：{n} 行 x 512  torch {res['torch']:.3f} ms/次  triton {res['triton']:.3f} ms/次（每层每块 K、V 各一次，10 层）")
    print("结果：", "FAIL" if failed else "全部通过")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
