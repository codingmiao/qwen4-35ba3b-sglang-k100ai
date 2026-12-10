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
  6) 解码取 K/V 之前的压实：池子开 SGLANG_USE_HND_KVCACHE（K、V 都按 token 连续）时走包里的入口，对镜像默认排布下的压实和 torch 逐位相同；
     两种排布各只编一份（批大小、长度不另编；请求下标 int64 / int32 各算一份）；参考：图里每层的耗时（位置→槽位是打乱的，比服务里慢好几倍，只用来看相对大小）。
  7) 池子按 token 连续存时，注意力内核直接按页表取数（hc_sparse_decode_paged，省掉压实）：和「压实 + hc_sparse_decode」逐位相同、对 fp32 的参考在容差里；
     位置→槽位连续 / 打乱、请求下标 int64 / int32、长短不齐、中间夹 -1、cuda graph 重放；不该接的情形返回 None；开关 SGLANG_HC_SPARSE_DECODE_FUSED 默认开；
     只按分段数各编一份；接线；参考：图里每层的耗时。

容器内跑；--expect-sha 是 files/srt/layers/hc_sparse_decode.py 的 sha256，用来确认加载的是包里这一份：
    PYTHONPATH=<overlay> python3 hc_sparse_decode_test.py --expect-sha <hc_sparse_decode.py 的 sha256> --expect-sha-qsa <qsa/sparse_attn.py 的 sha256>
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
import torch.nn.functional as F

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
    ap.add_argument("--expect-sha-qsa")
    args = ap.parse_args()
    hsd = importlib.import_module("sglang.srt.layers.hc_sparse_decode")
    bmod = importlib.import_module("sglang.srt.layers.attention.qwen_sparse_attn_backend")
    qsa = importlib.import_module("sglang.srt.layers.attention.qsa.sparse_attn")
    got = hashlib.sha256(open(hsd.__file__, "rb").read()).hexdigest()
    print(f"加载的 hc_sparse_decode.py：{hsd.__file__}\n  sha256 {got}")
    if args.expect_sha and args.expect_sha != got:
        print("结果： FAIL（加载的不是包里这一份）")
        return 1
    got_qsa = hashlib.sha256(open(qsa.__file__, "rb").read()).hexdigest()
    print(f"加载的 qsa/sparse_attn.py：{qsa.__file__}\n  sha256 {got_qsa}")
    if args.expect_sha_qsa and args.expect_sha_qsa != got_qsa:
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
    # 6) 解码取 K/V 之前的压实（qsa/sparse_attn.py 的 qwen_sparse_kv_compact_hnd_triton + 后端 _compact_qsa_kv 的接线）
    #    池子开 SGLANG_USE_HND_KVCACHE 以后 K、V 都是 (pages, heads, page, dim)。服务形状：每卡 1 个 KV 头、head_dim 256、page 64、topk 2051
    print("6) 压实（V 按 token 连续的排布）", flush=True)
    PAGES, PAGE, CTX = 4097, 64, 65536
    kn = qsa._compact_kv_hcu_fa
    check(hasattr(qsa, "qwen_sparse_kv_compact_hnd_triton"), "qsa/sparse_attn.py 里有 qwen_sparse_kv_compact_hnd_triton")
    bsrc = open(bmod.__file__, encoding="utf-8").read()
    i_c = bsrc.index("    def _compact_qsa_kv(")
    i_g = bsrc.index("        qwen_sparse_kv_extraction_compact_triton(", i_c)
    check('if layout == "hnd":' in bsrc[i_c:i_g] and "qwen_sparse_kv_compact_hnd_triton(" in bsrc[i_c:i_g],
          "后端 _compact_qsa_kv 里 hnd 这种排布走 qwen_sparse_kv_compact_hnd_triton，排在镜像的通用内核前面")
    g2 = torch.Generator(device=dev).manual_seed(7)

    def pool_case(B, lens, req_dtype):
        """同一份 K/V 数据两种排布：K 都是 [页, 头, 页内位置, 维度]；V 一种 [页, 头, 维度, 页内位置]（镜像默认），一种 [页, 头, 页内位置, 维度]。"""
        k = torch.randn((PAGES, HKV, PAGE, D), device=dev, generator=g2).to(torch.bfloat16)
        v_t = torch.randn((PAGES, HKV, PAGE, D), device=dev, generator=g2).to(torch.bfloat16)
        v_d = v_t.permute(0, 1, 3, 2).contiguous()
        nreq = 32
        r2t = (((torch.arange(nreq * CTX, device=dev).reshape(nreq, CTX) * 7919 + torch.arange(nreq, device=dev)[:, None] * 104729)
                % (PAGES * PAGE - PAGE) + PAGE).to(torch.int32))  # 第 0 页不用
        idx = torch.full((B, TOPK), -1, dtype=torch.int32, device=dev)
        for b, n in enumerate(lens):
            if n > 0:
                idx[b, :n] = torch.rand(CTX, device=dev, generator=g2).topk(n).indices.sort().values.int()
        seq = torch.full((B,), CTX, dtype=torch.int32, device=dev)  # 服务里是上下文长度（65536），不是有效 key 的个数
        valid_counts = torch.tensor(lens, dtype=torch.int32, device=dev)
        cu_k = F.pad(valid_counts.cumsum(0), (1, 0)).int().contiguous()
        reqi = torch.randperm(nreq, device=dev, generator=g2)[:B].to(req_dtype).contiguous()
        pk = torch.full((sum(lens) or B, HKV, D), 7, dtype=torch.bfloat16, device=dev)
        pv = torch.full_like(pk, 7)
        return k, v_d, v_t, r2t, reqi, idx, seq, cu_k, pk, pv

    def torch_ref_compact(k, v_t, r2t, reqi, idx, cu_k):
        out_k, out_v = [], []
        rq, ix, ck = reqi.long().cpu(), idx.long().cpu(), cu_k.cpu().tolist()
        for b in range(ix.shape[0]):
            pos = ix[b, : ck[b + 1] - ck[b]]
            slot = r2t[rq[b].item()][pos.cpu()].long()
            page, off = (slot // PAGE).cpu(), (slot % PAGE).cpu()
            out_k.append(k[page, :, off, :].reshape(len(pos), HKV * D))
            out_v.append(v_t[page, :, off, :].reshape(len(pos), HKV * D))
        return torch.cat(out_k).view(-1, HKV, D), torch.cat(out_v).view(-1, HKV, D)

    def nvar():
        """这个内核在当前进程里编了几份（镜像的 Triton 把编译结果放在 JITFunction.device_caches 里）。"""
        n = 0
        for v in kn.device_caches.values():
            d = v[0] if isinstance(v, tuple) and v and hasattr(v[0], "__len__") else v
            n += len(d)
        return n

    nvar0 = nvar()
    for req_dtype in (torch.int64, torch.int32):
        n_a = nvar()
        for B, lens in ((1, [TOPK]), (2, [TOPK, 100]), (4, [TOPK] * 4), (6, [2050, 0, 7, 1000, TOPK, 33]), (16, [TOPK] * 16)):
            k, v_d, v_t, r2t, reqi, idx, seq, cu_k, pk, pv = pool_case(B, list(lens), req_dtype)
            qsa.qwen_sparse_kv_extraction_compact_hcu_fa_triton(k, v_d, r2t, reqi, idx, seq, cu_k, pk, pv, B, TOPK, PAGE)
            ref_k, ref_v = pk.clone(), pv.clone()
            pk.fill_(7); pv.fill_(7)
            qsa.qwen_sparse_kv_compact_hnd_triton(k, v_t, r2t, reqi, idx, seq, cu_k, pk, pv, B, TOPK, PAGE)
            tk, tv = torch_ref_compact(k, v_t, r2t, reqi, idx, cu_k)
            torch.cuda.synchronize()
            same = torch.equal(pk, ref_k) and torch.equal(pv, ref_v)
            vs_torch = torch.equal(pk[: tk.shape[0]], tk) and torch.equal(pv[: tv.shape[0]], tv)
            rows = tk.shape[0]
            check(same and vs_torch and rows == pk.shape[0],
                  f"B={B}、每条 {[n for n in lens]} 个有效、req 下标 {str(req_dtype).replace('torch.', '')}："
                  f"{'和 hcu_fa 排布下逐位相同、' if same else '和 hcu_fa 排布下的结果不同！'}"
                  f"{'和 torch 逐位相同' if vs_torch else '和 torch 的不同！'}（{rows} 行）")
        n_b = nvar()
        check(n_b - n_a == 2, f"编译出来的份数：req 下标 {str(req_dtype).replace('torch.', '')} 时批 1 / 2 / 4 / 6 / 16 两种排布一共新编 {n_b - n_a} 份"
                               "（每种一份；批大小、长度不另编。实测这个镜像的 Triton 3.6 里整数等于 1 也不另编，加不加 do_not_specialize 都是一份；请求下标换一种 dtype 才会再编一份，服务里它是固定的）")

    def gput1(fn, n=8):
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
            c.reset()
        except AttributeError:
            pass
        return best

    for B in (1, 4, 8, 16):
        k, v_d, v_t, r2t, reqi, idx, seq, cu_k, pk, pv = pool_case(B, [TOPK] * B, torch.int64)
        t_d = gput1(lambda: qsa.qwen_sparse_kv_extraction_compact_hcu_fa_triton(k, v_d, r2t, reqi, idx, seq, cu_k, pk, pv, B, TOPK, PAGE))
        t_t = gput1(lambda: qsa.qwen_sparse_kv_compact_hnd_triton(k, v_t, r2t, reqi, idx, seq, cu_k, pk, pv, B, TOPK, PAGE))
        print(f"  参考（位置→槽位是打乱的，比服务里慢好几倍；服务里见剖析）：64k 上下文、B={B}，图里每层："
              f"V 按维度存（镜像默认）{t_d:.1f} us，V 按 token 存 {t_t:.1f} us", flush=True)

    # 7) 注意力内核直接按页表取数（hc_sparse_decode_paged；后端在压实之前调，只认按 token 连续存的池子）
    print("7) 注意力内核直接取数（hc_sparse_decode_paged）", flush=True)
    check(hasattr(hsd, "hc_sparse_decode_paged") and hsd.FUSED_ENABLED, "hc_sparse_decode.py 里有 hc_sparse_decode_paged，开关默认开")
    i_p = bsrc.index("    def _forward_paged_attention(")
    i_call = bsrc.index("hc_sparse_decode_paged(", i_p)
    i_comp = bsrc.index("        self._compact_qsa_kv(", i_p)
    cond = bsrc[i_p:i_call]
    check(i_call < i_comp and 'if is_hip() and layout == "hnd" and not is_fp8_kv_dtype(k_buffer.dtype):' in cond
          and bsrc[i_p:i_comp].count("hc_sparse_decode_paged(") == 1,
          "后端 _forward_paged_attention 里排在压实前面调，条件带 is_hip、hnd 排布、不是 fp8")
    fp = lambda *a: hsd.hc_sparse_decode_paged(*a)

    def packed(q, pk, pv, counts, cu_k):
        return hsd.hc_sparse_decode(q, pk, pv, cu_k, counts, scale, TOPK)

    def seq_mapping(r2t_):
        """服务里刚分配出来的样子：第 r 条请求的上下文占一段连续的槽位（页也是连续的）；池子只有 PAGES 页，放不下的绕回来。"""
        nreq, ctx = r2t_.shape
        return ((torch.arange(nreq * ctx, device=dev).reshape(nreq, ctx) + PAGE) % (PAGES * PAGE - PAGE)).to(torch.int32)

    def nvar_paged():
        n = 0
        for v in hsd._dec_partial_paged.device_caches.values():
            d = v[0] if isinstance(v, tuple) and v and hasattr(v[0], "__len__") else v
            n += len(d)
        return n

    def ref32(q, k, v_t, r2t, reqi, idx, seq, counts):
        """fp32 的参考：按位置 -> 槽位取 K/V，只用有效个数以内、位置合法的那几个。"""
        B = q.shape[0]
        ref = torch.zeros(B, HKV * GROUP, D, device=dev)
        rq, ix, ck = reqi.long().cpu(), idx.long().cpu(), counts.cpu().tolist()
        for b in range(B):
            pos = ix[b, : ck[b]]
            pos = pos[(pos >= 0) & (pos < int(seq[b]))]
            slot = r2t[rq[b].item()][pos.cpu()].long()
            pg, off = (slot // PAGE).cpu(), (slot % PAGE).cpu()
            kk, vv = k[pg, 0, off, :].float(), v_t[pg, 0, off, :].float()
            ref[b] = torch.softmax((q[b].float() * scale) @ kk.T, -1) @ vv
        return ref

    n0 = nvar_paged()
    nvar_by_dtype = {}
    for req_dtype in (torch.int64, torch.int32):
        for mode in ("打乱", "连续"):
            for B, lens in ((1, [TOPK]), (2, [TOPK, 100]), (4, [TOPK, 2050, 7, 1000]), (6, [2050, 0, 7, 1000, TOPK, 33]), (16, [TOPK, 0] * 8)):
                k, v_d, v_t, r2t, reqi, idx, seq, cu_k, pk, pv = pool_case(B, list(lens), req_dtype)
                if mode == "连续":
                    r2t = seq_mapping(r2t)
                counts = cu_k[1:] - cu_k[:-1]
                q = torch.randn((B, HKV * GROUP, D), device=dev, generator=g2).to(torch.bfloat16)
                qsa.qwen_sparse_kv_compact_hnd_triton(k, v_t, r2t, reqi, idx, seq, cu_k, pk, pv, B, TOPK, PAGE)
                old = packed(q, pk, pv, counts, cu_k)
                new = fp(q, k, v_t, r2t, reqi, idx, seq, counts, scale, TOPK)
                torch.cuda.synchronize()
                ref = ref32(q, k, v_t, r2t, reqi, idx, seq, counts)
                ok, dmax = close(new, old)
                ok2, dmax2 = close(new, ref)
                check(ok and ok2 and torch.equal(new, old),
                      f"位置→槽位{mode}、req 下标 {str(req_dtype).replace('torch.', '')}、B={B}、每条 {list(lens)}："
                      f"{'和「压实 + hc_sparse_decode」逐位相同' if torch.equal(new, old) else '和「压实 + hc_sparse_decode」的结果不同！'}"
                      f"{'、对 fp32 的参考在容差里' if ok2 else '、对 fp32 的参考超差！'}（最大差 {dmax2:.2e}）")
        nvar_by_dtype[req_dtype] = nvar_paged()
    want_variants = len({(hsd.decode_config(B, HKV, TOPK, GROUP, D)[0], hsd.decode_config(B, HKV, TOPK, GROUP, D)[1]) for B in (1, 2, 4, 6, 16)})
    d64, d32 = nvar_by_dtype[torch.int64] - n0, nvar_by_dtype[torch.int32] - nvar_by_dtype[torch.int64]
    check(d64 == want_variants and d32 == want_variants,
          f"编译出来的份数：批 1 / 2 / 4 / 6 / 16、两种映射，请求下标 int64 新编 {d64} 份、int32 新编 {d32} 份"
          f"（都是 {want_variants} 份：只按分段数分，批大小、长度、映射不另编；请求下标的 dtype 是指针类型、各编各的。服务里是固定的一种，都在抓解码图的时候编好）")

    k, v_d, v_t, r2t, reqi, idx, seq, cu_k, pk, pv = pool_case(4, [TOPK] * 4, torch.int32)
    counts = cu_k[1:] - cu_k[:-1]
    q = torch.randn((4, HKV * GROUP, D), device=dev, generator=g2).to(torch.bfloat16)
    idx2 = idx.clone()
    idx2[1, 100:110] = -1  # 有效个数没变，中间夹着 10 个 -1
    new = fp(q, k, v_t, r2t, reqi, idx2, seq, counts, scale, TOPK)
    qsa.qwen_sparse_kv_compact_hnd_triton(k, v_t, r2t, reqi, idx2, seq, cu_k, pk, pv, 4, TOPK, PAGE)
    torch.cuda.synchronize()
    old1 = packed(q, pk, pv, counts, cu_k)
    ok1, dmax1 = close(new, ref32(q, k, v_t, r2t, reqi, idx2, seq, counts))
    # 压实内核对 -1 那几列不写（缓冲区里留着上一轮的数据），原路径这种情形下会读到旧数据；新内核按无效 key 处理，对得上参考。
    # 服务里不会出现（第 23 条以后 top-k 的 -1 都在行尾、有效个数就是不为 -1 的个数），这一项只保证新内核不读补位的位置。
    check(ok1,
          f"有效个数以内夹着 -1（补位的位置）：这些位置不取，对 fp32 的参考在容差里（最大差 {dmax1:.2e}）；"
          f"这一项{'和' if torch.equal(new, old1) else '不'}和原路径逐位相同（原路径这一项{'也' if torch.equal(new, old1) else '读到了缓冲区里的旧数据、'}不比）")

    # cuda graph：抓图以后只改缓冲区里的内容（长度、下标）再重放
    k, v_d, v_t, r2t, reqi, idx, seq, cu_k, pk, pv = pool_case(8, [TOPK] * 8, torch.int32)
    counts = cu_k[1:] - cu_k[:-1]
    q = torch.randn((8, HKV * GROUP, D), device=dev, generator=g2).to(torch.bfloat16)
    out = torch.empty_like(q)

    def cap7():
        out.copy_(fp(q, k, v_t, r2t, reqi, idx, seq, counts, scale, TOPK))

    cap7()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        cap7()
    cg7 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg7):
        cap7()
    ok = True
    for lens in ([TOPK] * 8, [100, 0, 2050, 7, 1000, 33, 1, TOPK], [TOPK] * 8):
        # 池子、页表不动（图里记的是它们的地址），只换缓冲区里的长度、下标、请求下标
        _, _, _, _, reqi2, idx2, _, cu_k2, _, _ = pool_case(8, lens, torch.int32)
        counts.copy_(cu_k2[1:] - cu_k2[:-1])
        cu_k.copy_(cu_k2)
        idx.copy_(idx2)
        reqi.copy_(reqi2)
        cg7.replay()
        qsa.qwen_sparse_kv_compact_hnd_triton(k, v_t, r2t, reqi, idx, seq, cu_k, pk, pv, 8, TOPK, PAGE)
        torch.cuda.synchronize()
        ok &= torch.equal(out, packed(q, pk, pv, counts, cu_k))
    check(ok, "cuda graph：抓图后只改缓冲区里的长度、下标再重放，三组长度都和原路径逐位相同")
    del cg7

    def fb7(tag, **kw):
        args = dict(q=q, k=k, v=v_t, r2t=r2t, reqi=reqi, idx=idx, seq=seq, counts=counts)
        args.update(kw)
        r = hsd.hc_sparse_decode_paged(args["q"], args["k"], args["v"], args["r2t"], args["reqi"], args["idx"], args["seq"],
                                       args["counts"], scale, TOPK)
        check(r is None, f"{tag}：返回 None")
        return r

    fb7("V 按维度存（镜像默认的排布）", v=v_d)
    fb7("q 不连续", q=q.transpose(0, 1))
    fb7("K 是 fp32", k=k.float())
    fb7("topk 下标不是 int32", idx=idx.long())
    fb7("topk 下标的列数和 topk 对不上", idx=idx[:, :2000].contiguous())
    fb7("请求下标的个数和批对不上", reqi=reqi[:4])
    fb7("valid_counts 不是 int32", counts=counts.to(torch.int64))
    fb7("一组 32 个 q 头（超过 16）", q=torch.randn(8, HKV * 32, D, device=dev, generator=g2).to(torch.bfloat16))
    saved_f = hsd.FUSED_ENABLED
    hsd.FUSED_ENABLED = False
    try:
        check(fp(q, k, v_t, r2t, reqi, idx, seq, counts, scale, TOPK) is None, "开关关掉（进程内改）：返回 None")
    finally:
        hsd.FUSED_ENABLED = saved_f
    code7 = ("import sglang.srt.layers.hc_sparse_decode as m; "
             "f = lambda: m.hc_sparse_decode_paged(None, None, None, None, None, None, None, None, 1.0, 2051); "
             "print(m.FUSED_ENABLED, f())")
    for val, wantv in (("0", "False None"), ("1", "True None"), (None, "True None")):
        env = dict(os.environ, PYTHONWARNINGS="ignore")
        env.pop("SGLANG_HC_SPARSE_DECODE_FUSED", None)
        if val is not None:
            env["SGLANG_HC_SPARSE_DECODE_FUSED"] = val
        p7 = subprocess.run([sys.executable, "-c", code7], env=env, capture_output=True, text=True, timeout=600)
        tag = "没设" if val is None else f"={val}"
        check(p7.returncode == 0 and p7.stdout.strip().endswith(wantv),
              f"SGLANG_HC_SPARSE_DECODE_FUSED{tag} 的子进程：开关{'关' if wantv.startswith('False') else '开'}，返回 {wantv.split()[1]}")

    # 参考：图里每层的耗时。映射像服务里刚分配的样子（连续的槽位），批 1 / 4 / 8 / 16、每条满 2051 个 key
    print("  参考（64k 上下文，位置→槽位是连续的；去留按服务里的 A/B）", flush=True)
    for B in (1, 4, 8, 16):
        k, v_d, v_t, r2t, reqi, idx, seq, cu_k, pk, pv = pool_case(B, [TOPK] * B, torch.int32)
        r2t = seq_mapping(r2t)
        counts = cu_k[1:] - cu_k[:-1]
        q = torch.randn((B, HKV * GROUP, D), device=dev, generator=g2).to(torch.bfloat16)

        def old7():
            qsa.qwen_sparse_kv_compact_hnd_triton(k, v_t, r2t, reqi, idx, seq, cu_k, pk, pv, B, TOPK, PAGE)
            hsd.hc_sparse_decode(q, pk, pv, cu_k, counts, scale, TOPK)

        t_o = gput1(old7)
        t_n = gput1(lambda: fp(q, k, v_t, r2t, reqi, idx, seq, counts, scale, TOPK))
        print(f"    B={B}：压实 + 注意力 {t_o:.1f} us，直接取数 {t_n:.1f} us（差 {t_n - t_o:+.1f}）", flush=True)

    print("结果：", "FAIL" if failed else "全部通过")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
