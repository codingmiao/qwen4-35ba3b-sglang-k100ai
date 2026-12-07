#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""稀疏注意力解码内核（layers/hc_sparse_decode.py + attention/qwen_sparse_attn_backend.py 的接线）的自检。

镜像里解码时把 prefill 的内核按 q_len = 1 复用：每条请求每个 KV 头一个单 warp 的程序，2051 个 key 串行。
移植包换成「按 key 分段 + 合并」两个内核（分段数是任意整数，段内按实际有效长度循环）。这里验：
  1) 各种批大小、各种长度（满 2051、不满一块、比一段还短、只有 1 个 key、长短不齐、长度不是块大小的整数倍、
     topk 不是 2 的幂）下，输出对原内核的差在 1e-3 量级；原内核的包装跑不了的形状（fp16、一组 8 个 q 头）
     对 fp32 的 torch 参考算；没写到的缓冲区先填 NaN，证明没读到没写的行；
  2) cuda graph：抓图以后只改缓冲区里的长度再重放，结果仍然对（图里不做主机同步）；
  3) 分段规则（按批大小定每个程序几块）和不该走这条路的情形（fp8 的 K/V、dtype / 形状不一致、
     一组 q 头超过 16 个、head_dim 不是 2 的幂、开关关掉）都返回 None；
  4) 接线：后端文件里有调用；开关和分段数覆盖在子进程里生效；
  5) 参考：图里的 GPU 耗时，对原内核（满 2051 个 key，和只有 100 / 1000 个有效 key 的短上下文）。

容器内跑；--expect-sha 是 files/srt/layers/hc_sparse_decode.py 的 sha256，用来确认加载的是包里这一份：
    PYTHONPATH=<overlay> python3 hc_sparse_decode_test.py --expect-sha <sha256>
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

TOPK = 2051  # 服务里运行时的 topk（2048 + 压缩比 - 1），不是 2 的幂
HKV = 1  # TP=4 时每卡的 KV 头数
GROUP = 4  # 每个 KV 头带的 q 头数
D = 256


def reference(qsa, q, pk, pv, counts, cu_k, cu_q, scale):
    """镜像里的路径：相对下标表 + sparse_gqa_packed_decode_triton。"""
    B = q.shape[0]
    rel = torch.arange(TOPK, dtype=torch.int32, device=q.device).unsqueeze(0).expand(B, -1)
    rel = rel.masked_fill(rel >= counts[:, None], -1).contiguous()
    return qsa.sparse_gqa_packed_decode_triton(q, pk, pv, rel, cu_q, cu_k, counts, scale)


def torch_ref(q, pk, pv, counts, cu_k, scale, topk):
    """fp32 的参考：每条请求只在 valid_counts 个有效行（不超过 topk）上做 softmax。"""
    B, H, D = q.shape
    hkv = pk.shape[1]
    group = H // hkv
    out = torch.zeros(B, H, D, dtype=torch.float32)
    cnt = counts.cpu().tolist()
    cuk = cu_k.cpu().tolist()
    for b in range(B):
        n = int(min(cnt[b], topk))
        if n == 0:
            continue
        k = pk[cuk[b]:cuk[b] + n].float()
        v = pv[cuk[b]:cuk[b] + n].float()
        for g in range(hkv):
            sc = (q[b, g * group:(g + 1) * group].float() @ k[:, g, :].T) * scale
            out[b, g * group:(g + 1) * group] = torch.softmax(sc, -1) @ v[:, g, :]
    return out.to(q.device)


def make_case(dev, g, lens, pad=7, dtype=torch.bfloat16, heads=HKV * GROUP, topk=TOPK):
    """按 lens 建一条请求的 K/V（压实后的布局：[容量, KV 头, D]，第 b 条的有效行从 cu_k[b] 起）。"""
    B = len(lens)
    counts = torch.tensor(lens, dtype=torch.int32, device=dev)
    cu_k = torch.zeros(B + 1, dtype=torch.int32, device=dev)
    cu_k[1:] = torch.cumsum(counts, 0)
    cap = int(sum(lens)) + pad
    pk = torch.randn(cap, HKV, D, generator=g, device=dev).to(dtype)
    pv = torch.randn(cap, HKV, D, generator=g, device=dev).to(dtype)
    q = torch.randn(B, heads, D, generator=g, device=dev).to(dtype)
    cu_q = torch.arange(B + 1, dtype=torch.int32, device=dev)
    return q, pk, pv, counts, cu_k, cu_q


def close(a, b):
    d = (a.float() - b.float()).abs()
    return bool(((d <= b.float().abs() * 0.02 + 0.004)).all()), float(d.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expect-sha")
    args = ap.parse_args()
    hsd = importlib.import_module("sglang.srt.layers.hc_sparse_decode")
    bmod = importlib.import_module("sglang.srt.layers.attention.qwen_sparse_attn_backend")
    qsa = importlib.import_module("sglang.srt.layers.attention.qsa.sparse_attn")
    got = hashlib.sha256(open(hsd.__file__, "rb").read()).hexdigest()
    print(f"加载的 hc_sparse_decode.py：{hsd.__file__}\n  sha256 {got}")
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
        print(f"  {'ok  ' if ok else 'FAIL'} {msg}", flush=True)

    if not hsd.HC_SPARSE_DECODE_ENABLED:
        print("这台机器上开关是关的（不是 hcu，或 SGLANG_HC_SPARSE_DECODE=0），跳过")
        return 0
    dev = torch.device("cuda")
    torch.cuda.set_device(0)
    g = torch.Generator(device=dev).manual_seed(11)
    scale = 1.0 / (D ** 0.5)
    wired = "hc_sparse_decode(" in open(bmod.__file__, encoding="utf-8").read()
    check(wired, "后端文件里有 hc_sparse_decode( 的调用（接上了）")

    # 1) 正确性
    def one(lens, tag, dtype=torch.bfloat16, heads=HKV * GROUP, topk=TOPK, maxd=0.0):
        q, pk, pv, counts, cu_k, cu_q = make_case(dev, g, lens, dtype=dtype, heads=heads, topk=topk)
        std = topk == TOPK and dtype is torch.bfloat16 and heads == HKV * GROUP
        cfg = hsd.decode_config(len(lens), HKV, topk, heads // HKV, D)
        if cfg is None:
            return None
        nseg = cfg[0]
        # 三个中间缓冲区一建出来就填 NaN：内核要是读到了没写的行，结果就会带 NaN
        real_empty = torch.empty
        made = []

        def nan_empty(*args, **kwargs):
            t = real_empty(*args, **kwargs)
            made.append(t)
            if t.dtype == torch.float32:
                t.fill_(float("nan"))
            return t

        torch.empty = nan_empty
        try:
            out = hsd.hc_sparse_decode(q, pk, pv, cu_k, counts, scale, topk)
        finally:
            torch.empty = real_empty
        assert len(made) >= 3
        if out is None:
            return None
        torch.cuda.synchronize()
        live = counts > 0
        if std:
            ref = reference(qsa, q, pk, pv, counts, cu_k, cu_q, scale).reshape(len(lens), heads, D)  # 原内核
            ref_tag = "对原内核"
        else:
            ref = torch_ref(q, pk, pv, counts, cu_k, scale, topk)  # 原内核的包装跑不了这种输入，对 fp32 的参考
            ref_tag = "对 fp32 参考"
        ok, dmax = close(out[live], ref[live])
        ok &= bool(torch.isfinite(out).all())
        ok &= out.shape == q.shape and out.dtype == q.dtype and out.is_contiguous()
        if bool((~live).any()):
            ok &= bool((out[~live] == 0).all())  # 没有有效 key 的行出 0（原内核是 NaN）
        check(ok, f"{tag}：分 {nseg} 段，{ref_tag}的最大差 {dmax:.2e}")
        return max(maxd, dmax)

    for B in (1, 2, 4, 8, 12, 16):
        one([TOPK] * B, f"B={B} 每条 {TOPK} 个 key")
    for B, n in ((1, 1), (4, 1), (4, 31), (8, 32), (8, 33), (16, 100), (2, 2050), (4, 1024), (16, 2049), (12, 2033)):
        one([n] * B, f"B={B} 每条 {n} 个 key")
    one([2050, 1, 999, 0], "B=4 长短不齐（2050 / 1 / 999 / 0）")
    one([3, 2051, 65, 128, 0, 7, 700, 31], "B=8 长短不齐（含一条 0）")
    one([2051, 1, 999, 0, 100, 1000, 3, 2049], "B=8 长短不齐（一头满、一头 0）")
    one([1000] * 4, "topk 1000（不是 2 的幂）", topk=1000)
    one([500, 1000, 250, 999], "topk 1000、长短不齐", topk=1000)
    one([12, 5, 1, 12], "topk 12（一块都放不满）", topk=12)
    one([TOPK] * 4, "fp16", dtype=torch.float16)
    one([TOPK] * 4, "一个 KV 头带 8 个 q 头", heads=8)

    # 2) cuda graph
    B = 4
    q, pk, pv, counts, cu_k, cu_q = make_case(dev, g, [TOPK] * B)
    first = hsd.hc_sparse_decode(q, pk, pv, cu_k, counts, scale, TOPK)  # 先编译、热身
    if first is None:
        print("  FAIL B=4 的热身调用返回了 None，后面没法测")
        return 1
    torch.cuda.synchronize()
    st = torch.cuda.Stream()
    with torch.cuda.stream(st):
        hsd.hc_sparse_decode(q, pk, pv, cu_k, counts, scale, TOPK)
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        out_g = hsd.hc_sparse_decode(q, pk, pv, cu_k, counts, scale, TOPK)
    torch.cuda.synchronize()
    ok = True
    dmax = 0.0
    for lens in ([TOPK] * B, [2050, 5, 1000, 0], [17, 2047, 3, 512], [1, 1, 1, 1]):
        c = torch.tensor(lens, dtype=torch.int32, device=dev)
        counts.copy_(c)
        cu_k[1:].copy_(torch.cumsum(c, 0).to(torch.int32))
        cg.replay()
        ref = reference(qsa, q, pk, pv, counts, cu_k, cu_q, scale).reshape(B, HKV * GROUP, D)
        live = counts > 0
        o, d = close(out_g[live], ref[live])
        ok &= o
        dmax = max(dmax, d)
        if bool((~live).any()):
            ok &= bool((out_g[~live] == 0).all())
    check(ok, f"cuda graph：抓图后只改缓冲区里的长度再重放，三组长度都对（最大差 {dmax:.2e}）")
    del cg

    # 3) 规则和不适用的情形
    hsd.SPLIT_OVERRIDE = 0

    def segs(batch, hkv=HKV, topk=TOPK):
        """按规则算出来的分段数。"""
        bpr = hsd.pick_blocks(batch, hkv, topk)
        return -(-(-(-topk // hsd.BLOCK_N)) // bpr) if bpr > 0 else 0

    want = {1: 65, 2: 33, 3: 22, 4: 22, 5: 13, 8: 13, 12: 8, 16: 8, 32: 4, 128: 1}
    got = {b: segs(b) for b in want}
    check(got == want, f"分段规则（topk {TOPK} = {-(-TOPK // hsd.BLOCK_N)} 块，程序总数往上凑到 {hsd.TARGET_PROGRAMS}）：{got}")
    check(segs(4, topk=2048) == 32 and segs(12, topk=2048) == 8 and segs(1, topk=2048) == 64,
          "topk 2048（64 块）时每段的块数都除得尽：批 1 / 4 / 12 → 64 / 32 / 8 段")
    check(segs(1, 2) == 33 and segs(2, 2) == 22 and segs(4, 2) == 13,
          "KV 头数也算进程序总数（1 条 × 2 头 → 33 段，2 条 × 2 头 → 22 段，4 条 × 2 头 → 13 段）")
    check(segs(4, topk=1000) == 32 and segs(4, topk=12) == 1 and segs(0) == 0 and segs(4, topk=0) == 0,
          "topk 1000（32 块）→ 32 段；topk 12（一块放不满）→ 1 段；批 0 / topk 0 → 不用")
    check(hsd.decode_config(4, HKV, TOPK, 32, D) is None, "一组 32 个 q 头（超过 16）：不用")
    check(hsd.decode_config(4, HKV, TOPK, 4, 192) is None, "head_dim 192（不是 2 的幂）：不用")

    H = HKV * GROUP

    def fb(tag, q=None, pk=None, pv=None, counts_=None, topk=TOPK, dtype=torch.bfloat16):
        q0, pk0, pv0, c0, k0, _ = make_case(dev, g, [TOPK] * 4, dtype=dtype)
        r = hsd.hc_sparse_decode(q0 if q is None else q, pk0 if pk is None else pk, pv0 if pv is None else pv,
                                 k0, c0 if counts_ is None else counts_, scale, topk)
        check(r is None, f"{tag}：返回 None")
        return q0, pk0, pv0, c0, k0

    q, pk, pv, counts, cu_k = fb("K/V 是 fp16、q 是 bf16（dtype 不一致）", q=torch.randn(4, H, D, generator=g, device=dev).to(torch.bfloat16), dtype=torch.float16)
    fb("q 不连续", q=torch.randn(H, 4, D, generator=g, device=dev).to(torch.bfloat16).transpose(0, 1))
    fb("K 和 V 的 KV 头数不一致", pv=torch.randn(pk.shape[0], 2, D, generator=g, device=dev).to(torch.bfloat16))
    fb("批大小和 valid_counts 对不上", counts_=counts[:3])
    fb("valid_counts 不是 int32", counts_=counts.to(torch.int64))
    fb("一组 32 个 q 头（超过 16）", q=torch.randn(4, HKV * 32, D, generator=g, device=dev).to(torch.bfloat16))
    if hasattr(torch, "float8_e4m3fn"):
        pk8 = pk.view(torch.float8_e4m3fn)
        fb("K/V 是 fp8e4m3（fp8 的 KV 缓存）", pk=pk8, pv=pv.view(torch.float8_e4m3fn))
    saved_on = hsd.HC_SPARSE_DECODE_ENABLED
    hsd.HC_SPARSE_DECODE_ENABLED = False
    check(hsd.hc_sparse_decode(q, pk, pv, cu_k, counts, scale, TOPK) is None, "开关关掉（进程内改）：返回 None")
    hsd.HC_SPARSE_DECODE_ENABLED = saved_on
    hsd.SPLIT_OVERRIDE = 16
    try:
        c16 = hsd.decode_config(4, HKV, TOPK, GROUP, D)
        r = hsd.hc_sparse_decode(q, pk, pv, cu_k, counts, scale, TOPK)
        ok16 = hsd.pick_blocks(4, HKV, TOPK) == 5 and c16[:3] == (13, 160, 32)
    finally:
        hsd.SPLIT_OVERRIDE = 0
    check(ok16 and r is not None and close(r, reference(qsa, q, pk, pv, counts, cu_k, cu_q, scale).reshape(4, HKV * GROUP, D))[0],
          "SGLANG_HC_SPARSE_DECODE_SPLIT=16（进程内改）：每段 5 块 → 最多 13 段，结果对")

    # 4) 开关和分段数（子进程）
    code = ("import sglang.srt.layers.hc_sparse_decode as m; "
            "print(m.HC_SPARSE_DECODE_ENABLED, m.pick_blocks(1, 1, 2051), m.pick_blocks(4, 1, 2051), m.pick_blocks(16, 1, 2051))")
    for env_add, wantv in ((("SGLANG_HC_SPARSE_DECODE", "0"), "False 1 3 9"),
                           (("SGLANG_HC_SPARSE_DECODE", "1"), "True 1 3 9"),
                           (("SGLANG_HC_SPARSE_DECODE_SPLIT", "8"), "True 9 9 9"),
                           (("SGLANG_HC_SPARSE_DECODE_SPLIT", "7"), "True 10 10 10"),
                           (("SGLANG_HC_SPARSE_DECODE_SPLIT", "200"), "True 0 0 0")):  # 比总块数（65）还多：不用
        env = dict(os.environ, PYTHONWARNINGS="ignore")
        env.update([env_add])
        p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=600)
        check(p.returncode == 0 and p.stdout.strip().endswith(wantv),
              f"{env_add[0]}={env_add[1]} 的子进程：开关和每个程序的块数是 {wantv}")

    # 5) 参考：图里的 GPU 耗时
    def gput(fn, n=16):
        fn()
        torch.cuda.synchronize()
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            fn()
        c = torch.cuda.CUDAGraph()
        with torch.cuda.graph(c):
            for _ in range(n):
                fn()
        torch.cuda.synchronize()
        best = 1e9
        for _ in range(3):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(20):
                c.replay()
            torch.cuda.synchronize()
            best = min(best, (time.perf_counter() - t0) / (20 * n) * 1e6)
        try:
            c.reset()  # 一个进程里活的图别攒太多（抓多了会变慢、还会出错）
        except AttributeError:
            pass
        del c
        return best

    for B, n in [(B, TOPK) for B in (1, 2, 4, 8, 12, 16)] + [(B, n) for B, n in ((1, 100), (4, 100), (16, 100), (4, 1000), (16, 1000))]:
        q, pk, pv, counts, cu_k, cu_q = make_case(dev, g, [n] * B)
        t_new = gput(lambda: hsd.hc_sparse_decode(q, pk, pv, cu_k, counts, scale, TOPK))

        def orig():
            rel = torch.arange(TOPK, dtype=torch.int32, device=dev).unsqueeze(0).expand(B, -1)
            rel = rel.masked_fill(rel >= counts[:, None], -1).contiguous()
            return qsa.sparse_gqa_packed_decode_triton(q, pk, pv, rel, cu_q, cu_k, counts, scale)

        t_old = gput(orig)
        print(f"  参考：B={B}、每条 {n} 个有效 key，图里每层：新内核 {t_new:.1f} us（分 {hsd.decode_config(B, HKV, TOPK, GROUP, D)[0]} 段），"
              f"原路径 {t_old:.1f} us（含相对下标表）", flush=True)
    print("结果：", "FAIL" if failed else "全部通过")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
