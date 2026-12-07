#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gfx928（K100_AI）上 QSA 稀疏注意力 triton 内核的自检：补丁后能跑、结果对。

背景：镜像里的 sparse_attn.py 配置表在 gfx928 上凡是 BLOCK_N=64/num_stages=2 的档都要
67584 字节 LDS（上限 65536），输入超过 32 个 token 的 prefill 一来就 OutOfResources，
4 个调度进程全挂。移植包给 gfx928 换了一张表，这里用纯 torch 参考实现对拍。

容器内跑（要先 source /opt/dtk/env.sh）；--expect-sha 是 files/ 里那个文件的 sha256，
用来确认加载的是打过补丁的 sparse_attn.py 而不是镜像原版：
    PYTHONPATH=<overlay> python3 qsa_gfx928_test.py --expect-sha <sha256>
退出码：0 = 通过（或在非 gfx928 卡上跳过）；1 = 不过；2 = 用法 / 环境错误。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import sys
import time

TOL_ABS = 0.05  # bf16 输出绝对值在 ±4 左右，实测最大偏差 0.0156


def ref_plain(q, k, v, idx, cu_q, kv_lens, topk, scale, hq, hkv):
    out = torch.zeros_like(q)
    gs = hq // hkv
    for b in range(len(cu_q) - 1):
        for r in range(int(cu_q[b]), int(cu_q[b + 1])):
            pos = r - int(cu_q[b]) + (int(kv_lens[b]) - (int(cu_q[b + 1]) - int(cu_q[b])))
            row_topk = min(topk, pos + 1)
            for g in range(hkv):
                tok = idx[r, g, :row_topk].long()
                tok = tok[tok >= 0]
                s = (q[r, g * gs : (g + 1) * gs].float() @ k[int(cu_q[b]) + tok, g].float().T) * scale
                out[r, g * gs : (g + 1) * gs] = (torch.softmax(s, -1) @ v[int(cu_q[b]) + tok, g].float()).to(q.dtype)
    return out


def make(seqlens, hq, hkv, d, topk, seed=0):
    torch.manual_seed(seed)
    total = sum(seqlens)
    q = torch.randn(total, hq, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(total, hkv, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(total, hkv, d, device="cuda", dtype=torch.bfloat16)
    idx = torch.full((total, hkv, topk), -1, dtype=torch.int32, device="cuda")
    off = 0
    for length in seqlens:  # 每行候选：前 min(topk, 位置+1, 512) 个合法 token（参考实现是 python 循环，候选多了太慢）
        for p in range(length):
            take = min(min(topk, p + 1), 512)
            cand = torch.randperm(max(p + 1, 1))[:take].to("cuda").to(torch.int32)
            idx[off + p, :, :take] = cand[None, :]
        off += length
    return q, k, v, idx


def main():
    global torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--expect-sha", default=None, help="files/ 版 sparse_attn.py 的 sha256")
    args = ap.parse_args()
    try:
        import torch  # noqa: F401
    except Exception as e:  # 没 source /opt/dtk/env.sh
        print(f"环境错误：import torch 失败（{e}）。容器内先 source /opt/dtk/env.sh")
        return 2
    if not torch.cuda.is_available():
        print("SKIP：看不到 GPU（HIP_VISIBLE_DEVICES 为空？）")
        return 0
    arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":", 1)[0]
    sa = importlib.import_module("sglang.srt.layers.attention.qsa.sparse_attn")
    if args.expect_sha:
        got = hashlib.sha256(open(sa.__file__, "rb").read()).hexdigest()
        if got != args.expect_sha:
            print(f"FAIL：加载的 {sa.__file__} 不是移植包里的版本（sha256 {got[:12]}… != {args.expect_sha[:12]}…）")
            return 1
    print(f"设备：{torch.cuda.get_device_name(0)}  arch={arch or '?'}  sparse_attn={sa.__file__}")
    if arch != "gfx928":
        print(f"SKIP：这张卡是 {arch or '未知'}，不是 gfx928，走的不是移植包那张配置表")
        return 0

    hq, hkv, d, scale, topk = 16, 2, 256, 1.0 / 16, 2048  # Qwen4-35B-A3B 整卡口径（TP 只是把 group 切小，BLOCK_M 不变）
    failed = False
    for kind in ("plain", "chunk"):
        for seqlens in ([1, 16], [32, 32], [33, 33], [64, 64], [65, 100], [128, 129], [300, 300]):
            q, k, v, idx = make(seqlens, hq, hkv, d, topk)
            cu = torch.tensor([0] + list(torch.tensor(seqlens).cumsum(0).tolist()), device="cuda", dtype=torch.int32)
            kv_lens = torch.tensor(seqlens, device="cuda", dtype=torch.int32)
            try:
                if kind == "plain":  # 第一段 prefill（没有前缀）
                    out = sa.sparse_gqa_fwd_interface_triton(q, k, v, max(seqlens), idx, cu, scale)
                else:  # 带前缀的续写 / decode（packed decode 也是这一个内核）
                    out = sa.sparse_gqa_fwd_interface_triton_ck(q, k, v, idx, cu, cu, kv_lens, scale)
            except Exception as e:
                print(f"  [{kind}] total_q={sum(seqlens):5d}  FAIL {type(e).__name__}: {str(e)[:110]}")
                failed = True
                continue
            err = (out.float() - ref_plain(q, k, v, idx, cu, kv_lens, topk, scale, hq, hkv).float()).abs().max().item()
            ok = err <= TOL_ABS
            failed |= not ok
            print(f"  [{kind}] total_q={sum(seqlens):5d}  {'ok  ' if ok else 'FAIL'} max|diff|={err:.4f}")
    # 顺手记一笔速度（只记录，不判过/不过）：原配置表在 gfx928 上这一档直接崩
    q, k, v, idx = make([8192], hq, hkv, d, topk)
    cu = torch.tensor([0, 8192], device="cuda", dtype=torch.int32)
    torch.cuda.synchronize(); t = time.time()
    for _ in range(5):
        sa.sparse_gqa_fwd_interface_triton(q, k, v, 8192, idx, cu, scale)
    torch.cuda.synchronize()
    print(f"  参考：plain 内核 8192 行 x 2048 候选 x {hkv} 组 = {(time.time() - t) / 5 * 1e3:.1f} ms/次（10 个 QSA 层）")
    print("结果：", "FAIL" if failed else "全部通过")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
