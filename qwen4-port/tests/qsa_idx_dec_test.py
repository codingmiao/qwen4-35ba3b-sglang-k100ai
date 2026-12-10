#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""QSA indexer 解码打分（mqa.py 的 qsa_mqa_decode）的 Triton 快速路径自检：结果和 tilelang 版、纯 torch 参考对得上。

容器内跑（要先 source /opt/dtk/env.sh）；--expect-sha 是 files/ 里 mqa.py 的 sha256，
用来确认加载的是移植包的版本：
    PYTHONPATH=<overlay> python3 qsa_idx_dec_test.py --expect-sha <sha256>
退出码：0 = 通过（或在非 HIP 设备上跳过）；1 = 不过；2 = 用法 / 环境错误。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import sys

HEADS, DIM, PAGE, KV_HEADS = 4, 128, 16, 1  # 压缩后的页大小：64 // 4
TOL_REL_TL = 1e-5     # 和 tilelang 版：两边都是 bf16 乘、fp32 加，只是加的顺序不同
TOL_REL_TORCH = 1e-3  # 和纯 torch 参考


def make(torch, ctx_lens, max_model_len, seed=0, seq=False):
    torch.manual_seed(seed)
    batch = len(ctx_lens)
    max_pages = max_model_len // PAGE
    pages = max(1, int(sum(ctx_lens)) // PAGE + 4096)
    q = torch.randn(batch, HEADS, DIM, device="cuda", dtype=torch.bfloat16)
    k_cache = torch.randn(pages, PAGE, KV_HEADS, DIM, device="cuda", dtype=torch.bfloat16)
    # 位置 → 页的映射：seq=False 完全打乱（服务里经过一翻腾以后也会这样）；seq=True 是服务里刚分配时的样子——
    # 一条请求的页是从空闲链表上顺次取的，基本是递增的。计时必须用 seq=True：全打乱的映射在单卡上会把
    # 取数的开销夸大好几倍（压实内核那次也是这样；这里的数只用来在几种配置之间比，快慢以服务里的剖析为准）。
    if seq:
        start = 64
        perm = torch.zeros(batch, max_pages, dtype=torch.int32)
        for b, c in enumerate(ctx_lens):
            need = (c + PAGE - 1) // PAGE
            perm[b, :need] = torch.arange(start, start + need, dtype=torch.int32)
            perm[b, need:] = perm[b, 0]
            start += need + 16
            assert start <= pages, (start, pages)
    else:
        perm = torch.randint(1, pages, (batch, max_pages), dtype=torch.int32)
    perm = perm.to("cuda")
    ctx = torch.tensor(ctx_lens, device="cuda", dtype=torch.int32)
    return q, k_cache, perm, ctx, max_model_len


def rel_err(a, b):
    v = torch.isfinite(b)
    if not torch.equal(torch.isfinite(a), v):
        return float("inf")
    if not v.any():
        return 0.0
    return (((a[v] - b[v]).abs()) / b[v].abs().clamp(min=1e-2)).max().item()


def check(mqa, q, k_cache, page_table, ctx, max_model_len, tag=""):
    """从入口（qsa_mqa_decode）走一次，和 tilelang 版、纯 torch 参考比。返回是否通过。"""
    try:
        fast = mqa.qsa_mqa_decode(q, k_cache, page_table, ctx, max_model_len)
        used = mqa._use_triton_qsa_mqa_decode(q.shape[-1])
        mqa._QSA_IDX_DEC_FAST = False
        tl_out = mqa.qsa_mqa_decode(q, k_cache, page_table, ctx, max_model_len)
        mqa._QSA_IDX_DEC_FAST = True
        ref = mqa.torch_qsa_mqa_decode(q, k_cache, page_table, ctx, max_model_len)
    except Exception as e:
        print(f"  批={q.shape[0]:2d} 上下文={ctx.tolist()}{tag}  FAIL {type(e).__name__}: {str(e)[:110]}")
        return False
    e_tl, e_ref = rel_err(fast, tl_out), rel_err(fast, ref)
    ok = fast.shape == tl_out.shape and e_tl <= TOL_REL_TL and e_ref <= TOL_REL_TORCH
    print(f"  批={q.shape[0]:2d} 上下文={str(ctx.tolist())[:40]:40s}  {'ok  ' if ok else 'FAIL'} 走快速路径={used}  "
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
    if not mqa.HAS_TRITON or not mqa._use_triton_qsa_mqa_decode(DIM):
        print("SKIP：这台设备不走 Triton 快速路径（不是 HIP，或者 SGLANG_QSA_IDX_DEC_FAST=0）")
        return 0

    failed = False
    M = 262144
    # 服务里的形状（图里的批 1 / 2 / 4 / 6 / 8 / 12 / 16）、长度不齐、不是 256 的整数倍、超过一轮（512 个程序 x 128 = 65536）、极短的
    cases = [
        ([65536], M), ([65600] * 2, M), ([65600] * 4, M), ([65600] * 6, M), ([65600] * 8, M), ([65600] * 12, M),
        ([65600] * 16, M), ([1, 65536, 255, 70000, 3, 1023, 65, 65535], M), ([262100] * 2, M), ([262144] * 4, M),
        ([65536], 65536), ([300, 4096], 8192), ([4], 64), ([1], 16),
    ]
    for ctx_lens, mml in cases:
        failed |= not check(mqa, *make(torch, ctx_lens, mml, seed=sum(ctx_lens) % 7))

    # 关掉开关（SGLANG_QSA_IDX_DEC_FAST=0）时走的是 tilelang，和 tilelang 逐位相同
    mqa._QSA_IDX_DEC_FAST = False
    x = make(torch, [65600] * 4, M)
    same = torch.equal(mqa.qsa_mqa_decode(*x), mqa.tilelang_qsa_mqa_decode(*x))
    failed |= not same
    print(f"  开关关掉 批=4：和 tilelang 逐位相同 {same}")
    mqa._QSA_IDX_DEC_FAST = True
    del x

    # 指针不是 16 字节对齐时不走 Triton（走原路径，结果和 tilelang 逐位相同）
    x = make(torch, [65600] * 4, M)
    q, k_cache, page_table, ctx, _ = x
    big = torch.empty(q.numel() + 8, dtype=q.dtype, device=q.device)
    q_mis = big[1:1 + q.numel()].view_as(q)
    q_mis.copy_(q)
    logits = torch.full((4, M), -float("inf"), dtype=torch.float32, device="cuda")
    did = mqa._triton_qsa_mqa_decode(
        q_mis, k_cache, page_table, ctx, logits, float(mqa.math.sqrt(DIM)), M
    )
    same = torch.equal(mqa.qsa_mqa_decode(q_mis, k_cache, page_table, ctx, M), mqa.tilelang_qsa_mqa_decode(*x))
    failed |= did or not same
    print(f"  q 的指针不对齐：Triton 路径不接 {not did}  结果和 tilelang 逐位相同 {same}")
    del x, q, k_cache, page_table, ctx, big, q_mis, logits
    torch.cuda.empty_cache()

    # 编译份数：上面所有形状加起来这个内核只编了一份（服务里就绪以后不该现编）
    n = sum(len(v[0]) for v in mqa._triton_qsa_mqa_decode_kernel.device_caches.values())
    failed |= n != 1
    print(f"  编译份数 {n}（应为 1）")
    print("结果：", "FAIL" if failed else "全部通过")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
