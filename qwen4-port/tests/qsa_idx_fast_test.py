#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""QSA indexer 打分（mqa.py）的 Triton 快速路径自检：结果和 tilelang 版、纯 torch 参考对得上。

容器内跑（要先 source /opt/dtk/env.sh）；--expect-sha 是 files/ 里 mqa.py 的 sha256，
用来确认加载的是移植包的版本：
    PYTHONPATH=<overlay> python3 qsa_idx_fast_test.py --expect-sha <sha256>
退出码：0 = 通过（或在非 HIP 设备上跳过）；1 = 不过；2 = 用法 / 环境错误。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import sys
import time

HEADS, DIM, RATIO = 4, 128, 4
TOL_REL_TL = 1e-5    # 和 tilelang 版：两边都是 bf16 乘、fp32 加，只是加的顺序不同
TOL_REL_TORCH = 1e-3  # 和纯 torch 参考


def make(torch, rows, keys, prefix, seed=0):
    torch.manual_seed(seed)
    q = torch.randn(rows, HEADS, DIM, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(keys, 1, DIM, device="cuda", dtype=torch.bfloat16)
    starts = torch.zeros(rows, device="cuda", dtype=torch.int32)
    pos = prefix + torch.arange(rows, device="cuda")
    ends = ((pos // RATIO + 1).clamp(max=keys)).to(torch.int32)
    return q, k, starts, ends


def rel_err(a, b):
    v = torch.isfinite(b)
    if not torch.equal(torch.isfinite(a), v):
        return float("inf")
    if not v.any():
        return 0.0
    return (((a[v] - b[v]).abs()) / b[v].abs().clamp(min=1e-2)).max().item()


def check(mqa, q, k, starts, ends, tag=""):
    """从入口（qsa_mqa_prefill）走一次，和 tilelang 版、纯 torch 参考比。返回是否通过。"""
    rows, keys = q.shape[0], k.shape[0]
    try:
        fast = mqa.qsa_mqa_prefill(q, k, starts, ends)
        tl_out = mqa.tilelang_qsa_mqa_prefill(q, k, starts, ends)
        ref = mqa.torch_qsa_mqa_prefill(q, k, starts, ends)
    except Exception as e:
        print(f"  rows={rows:5d} keys={keys:5d}  FAIL {type(e).__name__}: {str(e)[:110]}")
        return False
    e_tl, e_ref = rel_err(fast, tl_out), rel_err(fast, ref)
    used = mqa._use_triton_qsa_mqa_prefill(q, k)
    ok = fast.shape == (rows, keys) and e_tl <= TOL_REL_TL and e_ref <= TOL_REL_TORCH
    print(f"  rows={rows:5d} keys={keys:5d}  {'ok  ' if ok else 'FAIL'} 走快速路径={used}  "
          f"对 tilelang {e_tl:.1e}  对 torch {e_ref:.1e}{tag}")
    return ok and used


def main():
    global torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--expect-sha", default=None, help="files/ 版 mqa.py 的 sha256")
    args = ap.parse_args()
    try:
        import torch  # noqa: F401
    except Exception as e:
        print(f"环境错误：import torch 失败（{e}）。容器内先 source /opt/dtk/env.sh")
        return 2
    if not torch.cuda.is_available():
        print("SKIP：看不到 GPU（HIP_VISIBLE_DEVICES 为空？）")
        return 0
    mqa = importlib.import_module("sglang.srt.layers.attention.qsa.mqa")
    if args.expect_sha:
        got = hashlib.sha256(open(mqa.__file__, "rb").read()).hexdigest()
        if got != args.expect_sha:
            print(f"FAIL：加载的 {mqa.__file__} 不是移植包里的版本（sha256 {got[:12]}… != {args.expect_sha[:12]}…）")
            return 1
    print(f"设备：{torch.cuda.get_device_name(0)}  mqa={mqa.__file__}  HAS_TRITON={mqa.HAS_TRITON}")
    if not mqa.HAS_TRITON or not mqa._use_triton_qsa_mqa_prefill(*make(torch, 8, 8192, 0)[:2]):
        print("SKIP：这台设备不走 Triton 快速路径（不是 HIP，或者 SGLANG_QSA_IDX_FAST=0）")
        return 0

    failed = False
    # (行数, 键数, 前缀 token 数)：长上下文的最后一块、带前缀的短续写、多请求拼在一起、键数不是 64 的倍数、极小的形状
    cases = [(2048, 16384, 65536 - 8192), (8192, 8192, 24576), (8192, 4096, 16384), (8192, 4095, 16380),
             (333, 6000, 24000), (1000, 16383, 65000), (4096, 8192, 0), (1, 8192, 32000), (17, 12288, 40000),
             (2048, 2048, 8192), (1, 1, 0), (5, 7, 20)]
    for rows, keys, prefix in cases:
        failed |= not check(mqa, *make(torch, rows, keys, prefix, seed=rows % 7))
    # 256k 上下文的最后一块：行多、键也多，
    # 整块的 logits 一个就是 2 GiB，服务在跑的时候放不下，按 256 行切开比
    rows, keys, prefix = 8192, 65536, 262144 - 8192
    q, k, starts, ends = make(torch, rows, keys, prefix, seed=3)
    for a in range(0, rows, 256):
        failed |= not check(mqa, q[a:a + 256], k, starts[a:a + 256], ends[a:a + 256],
                            tag=f"  （256k 上下文，第 {a // 256 + 1}/32 段）")
    del q, k

    # 关掉开关（SGLANG_QSA_IDX_FAST=0）时走的是 tilelang，和 tilelang 逐位相同
    mqa._QSA_IDX_FAST = False
    for rows, keys, prefix in [(2048, 2048, 8192), (8192, 8192, 24576)]:
        q, k, starts, ends = make(torch, rows, keys, prefix)
        same = torch.equal(mqa.qsa_mqa_prefill(q, k, starts, ends), mqa.tilelang_qsa_mqa_prefill(q, k, starts, ends))
        failed |= not same
        print(f"  开关关掉 rows={rows} keys={keys}: 和 tilelang 逐位相同 {same}")
    mqa._QSA_IDX_FAST = True

    # 顺手记一笔速度（只记录，不判过/不过）
    for keys in (2048, 8192, 16384):
        q, k, starts, ends = make(torch, 8192, keys, keys * RATIO - 8192)
        outs = []
        for name, fn in (("tilelang", mqa.tilelang_qsa_mqa_prefill), ("triton", mqa.triton_qsa_mqa_prefill)):
            for _ in range(2):
                fn(q, k, starts, ends)
            torch.cuda.synchronize()
            t = time.time()
            for _ in range(3):
                outs.append(fn(q, k, starts, ends))
            torch.cuda.synchronize()
            print(f"  参考：8192 行 x {keys} 键 {name} {(time.time() - t) / 3 * 1e3:.2f} ms/次（每层每块，10 层）")
        del outs
    print("结果：", "FAIL" if failed else "全部通过")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
