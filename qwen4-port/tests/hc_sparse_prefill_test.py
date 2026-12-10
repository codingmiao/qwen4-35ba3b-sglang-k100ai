#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""稀疏注意力 prefill 内核（layers/hc_sparse_prefill.py + attention/qwen_sparse_attn_backend.py 的接线）的自检。

镜像里全注意力层 prefill 时每行各读各的 key；移植包换成「一块 16 行共享 key」的两个内核（求并集 + 在并集上过在线 softmax），
结果是精确的（不是近似），但和原内核不逐位相同。这里验：
  1) 各种批次形状（单条、多条、最后一块不满 16 行、序列长度不是 4 的整数倍、256k 上下文、没有前缀时开头只有一两项的行）下，
     新内核和原内核各自对纯 fp32 参考的误差是同一量级（新内核不更大）；两者相差不超过输出幅度的两个 bf16 台阶；
     多条请求时按请求自己的 K/V 算参考，证明下标没串；
  2) 下标表里的重复项：新内核只算一次、原内核算两次（真实下标表没有重复项）；全是 -1 的行三条路都是 NaN、不影响别的行；
  3) 有效项的排法（压紧、尾巴紧跟在块部分后面 / 尾巴固定在最后三列）不影响结果；
  4) cu_seqlens 是 int64（服务里 F.pad(cumsum) 出来就是 int64，不管输入是不是 int32）时结果和 int32 的逐位相同；
  5) 阈值和不该走这条路的情形（开关关掉、dtype 不是 bf16、head_dim、缩放、下标的类型 / 宽度、长度对不上、请求超过 64 条、工作区分不出来）返回 None；
  6) 接线：后端里有调用；开关和排查模式（进程内改、子进程的环境变量）生效，不适用时才调原来的内核；
  7) 参考：空卡上的 GPU 时间（cuda event），对厂商内核和没有前缀时走的那条 Triton 内核；
  8) 编译的份数：Triton 按参数的特征（整数是不是 1、是不是 16 的整数倍，指针是不是 16 字节对齐）各编一份，服务开始后第一次用到新的一份
     会卡住引擎几秒。整个自检跑下来 _tile_prep 只按 cu_seqlens 的类型（int32 / int64）各一份、_tile_attn 一份；按服务里的形状序列
     （单条的 8 块、尾块行数让块数不是 4 的倍数、多条请求混在一批、cu_seqlens 是 int64）再走一遍不新增；不是 16 字节对齐的下标表 /
     cu_seqlens 返回 None；hc_sparse_prefill_warmup() 以后（新进程里）第一次调用不编译。

容器内跑；--expect-sha 是 files/srt/layers/hc_sparse_prefill.py 的 sha256，用来确认加载的是包里这一份：
    PYTHONPATH=<overlay> python3 hc_sparse_prefill_test.py --expect-sha <sha256>
退出码：0 = 通过（没有可用显卡时跳过）；1 = 不过；2 = 用法 / 环境错误。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import os
import subprocess
import sys

import torch

TOPK = 2051  # 服务里运行时的 topk（2048 + 压缩比 - 1）
BLOCK_TOPK = 512
CR = 4  # 压缩比
HKV = 1  # TP=4 时每卡的 KV 头数
GROUP = 4  # 每个 KV 头带的 q 头数
D = 256
SCALE = 1.0 / 16


def synth(requests, seed, dev, compact=True):
    """按 indexer 的构造合成下标表（qsa/kernel.py 的 expand_qsa_block_indices）：requests = [(extend, seq_len), ...]，
    下标是请求内的 token 号。每行在能看到的整块（块号 ≤ (位置 + 1) // 4 - 1）里选不重复的块、最多 512 个，展开成 2048 个 token；
    末尾当前不满的那一块从块首到当前位置（位置 % 4 = 0 / 1 / 2 / 3 的行 1 / 2 / 3 / 0 项）；整块不够 512 个时块部分后面补 -1。
    compact=True 时有效项压紧（块部分在前、尾巴紧跟在最后一个有效 token 之后，-1 都在行尾，服务里是这样）；
    compact=False 时尾巴固定放在最后三列（块部分有效项不满 2048 时两边不连着，只拿来验证内核不看排法）。"""
    g = torch.Generator(device=dev)
    g.manual_seed(seed)
    parts = []
    for ext, sl in requests:
        assert ext <= sl and sl >= 8
        nblk = (sl + 3) // 4
        pos = torch.arange(ext, device=dev) + (sl - ext)
        sc = torch.rand(ext, nblk, device=dev, generator=g)
        visible = ((pos + 1) // CR - 1).clamp(min=-1)
        sc = torch.where(torch.arange(nblk, device=dev)[None, :] <= visible[:, None], sc, torch.full((), -1.0, device=dev))
        pick = torch.topk(sc, min(BLOCK_TOPK, nblk), dim=1).indices
        pick = torch.where(sc.gather(1, pick) >= 0, pick, torch.full_like(pick, -1))
        if nblk < BLOCK_TOPK:
            pick = torch.cat([pick, torch.full((ext, BLOCK_TOPK - nblk), -1, device=dev, dtype=pick.dtype)], 1)
        blk = (pick[:, :, None] * CR + torch.arange(CR, device=dev)[None, None, :]).reshape(ext, -1)[:, :2048]
        blk = torch.where(pick[:, :, None] >= 0, blk.reshape(ext, BLOCK_TOPK, CR), torch.full_like(blk.reshape(ext, BLOCK_TOPK, CR), -1)).reshape(ext, -1)
        tail = (pos // CR * CR)[:, None] + torch.arange(CR - 1, device=dev)[None, :]
        tail = torch.where(torch.arange(CR - 1, device=dev)[None, :] < ((pos % CR + 1) % CR)[:, None], tail, torch.full_like(tail, -1))
        row = torch.cat([blk, tail], 1)
        if compact:
            order = torch.arange(TOPK, device=dev)[None, :].expand_as(row)
            row = torch.gather(row, 1, torch.argsort(torch.where(row >= 0, order, order + TOPK), dim=1, stable=True))
        parts.append(row.to(torch.int32))
    idx = torch.cat(parts).contiguous()
    el = [r[0] for r in requests]
    sl = [r[1] for r in requests]
    q = torch.randn(sum(el), HKV * GROUP, D, dtype=torch.bfloat16, device=dev, generator=g)
    k = torch.randn(sum(sl), HKV, D, dtype=torch.bfloat16, device=dev, generator=g)
    v = torch.randn(sum(sl), HKV, D, dtype=torch.bfloat16, device=dev, generator=g)
    cq = torch.tensor([0] + torch.tensor(el).cumsum(0).tolist(), dtype=torch.int32, device=dev)
    ck = torch.tensor([0] + torch.tensor(sl).cumsum(0).tolist(), dtype=torch.int32, device=dev)
    return q, k, v, idx, cq, ck, el, sl, torch.tensor(sl, dtype=torch.int32, device=dev)


def fp32_reference(q, k, v, idx, el, sl):
    """纯 fp32 的参考：每行只在自己的有效下标上做 softmax，重复的下标算两次（和原内核的语义一样）。"""
    dev = q.device
    k2, v2 = k.view(-1, D), v.view(-1, D)
    out = torch.empty(q.shape, dtype=torch.float32, device=dev)
    kb, off = [0], 0
    for s in sl:
        kb.append(kb[-1] + s)
    for i, e in enumerate(el):
        for r0 in range(0, e, 128):
            rr = torch.arange(r0, min(e, r0 + 128), device=dev)
            x = idx[off + rr].to(torch.int64).clamp(min=0) + kb[i]
            sc = torch.einsum("rhd,rtd->rht", q[off + rr].float(), k2[x].float()) * SCALE
            p = torch.softmax(sc.masked_fill(~(idx[off + rr] >= 0)[:, None, :], float("-inf")), -1)
            out[off + rr] = torch.einsum("rht,rtd->rhd", p, v2[x].float())
        off += e
    return out


def vendor(sg, q, k, v, idx, cq, ck, kl):
    return sg(q.contiguous(), k, v, idx, cq, ck, kl, scale=SCALE, max_seqlen_q=q.shape[0])


def variants(fn):
    """一个 Triton 内核在这个进程里编了几份（不同特征的参数各一份）。"""
    return sum(len(v[0]) for v in fn.device_caches.values())


def service_shapes(hsp, new, dev):
    """服务里会遇到的形状：一条 65k 请求的 8 块（尾块行数取几种，块数有是 / 不是 4 的倍数的）、别的长度的尾块、
    4 并发和 8 并发时混在一批的（一条的尾块 + 另一条的第一块）、cu_seqlens 是 int64。每调一次，返回调用前后两个内核的份数。"""
    out = []
    for tail in (8022, 8045, 8037, 8050, 8029):
        reqs = [(8192, 8192 * i) for i in range(1, 8)] + [(tail, 7 * 8192 + tail)]
        for r in reqs:
            out.append([r])
    for sl in (65443, 65449, 131072, 262144, 200000):
        out.append([(8192, sl)])
    out.append([(8022, 65366), (8192, 8192)])
    out.append([(8045, 65445), (8192, 8192), (7000, 15192), (8192, 8192)])
    out.append([(8022, 65366), (8192, 8192)])
    seen = []
    for r in out:
        q, k, v, idx, cq, ck, el, sl, kl = synth(r, seed=5, dev=dev)
        cq64 = torch.nn.functional.pad(torch.tensor(el, dtype=torch.int64, device=dev).cumsum(0), (1, 0)).contiguous()
        ck64 = ck.to(torch.int64)
        b = (variants(hsp._tile_prep), variants(hsp._tile_attn))
        res = new(q, k, v, idx, cq64, ck64, el, sl)
        a = (variants(hsp._tile_prep), variants(hsp._tile_attn))
        seen.append((a[0] - b[0], a[1] - b[1], res is None))
    return seen


def timed(fn, n=10):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    a = torch.cuda.Event(enable_timing=True)
    b = torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(n):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expect-sha")
    args = ap.parse_args()
    hsp = importlib.import_module("sglang.srt.layers.hc_sparse_prefill")
    bmod = importlib.import_module("sglang.srt.layers.attention.qwen_sparse_attn_backend")
    qsa = importlib.import_module("sglang.srt.layers.attention.qsa.sparse_attn")
    sg, _ = bmod._resolve_sparse_gqa_attn_funcs()
    got = hashlib.sha256(open(hsp.__file__, "rb").read()).hexdigest()
    print(f"加载的 hc_sparse_prefill.py：{hsp.__file__}\n  sha256 {got}")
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

    if not hsp.HC_SPARSE_PREFILL_ENABLED:
        print("这台机器上开关是关的（不是 hcu，或 SGLANG_HC_SPARSE_PREFILL=0），跳过")
        return 0
    dev = torch.device("cuda")
    new = lambda q, k, v, idx, cq, ck, el, sl: hsp.hc_sparse_prefill(q, k, v, idx, cq, ck, el, sl, SCALE)

    # 1) 各种批次形状：对 fp32 参考的误差、和原内核的差
    cases = [
        [(8022, 65366)],
        [(8192, 8192)],  # 没有前缀：开头几行只有尾巴里的一两项
        [(3000, 9000), (2510, 65366), (2682, 20000)],  # 序列长度不是 4 的整数倍；三条拼在一批
        [(16, 8192), (8176, 16384)],  # 最后一块不满 16 行；第一条请求只有一块
        [(1024, 262144), (1000, 262150), (6192, 131072)],
        [(4000, 4096), (17, 5000), (4000, 65536)],
        [(40, 1000), (8, 2044), (980, 1030)],  # 整块不够 512 个：块部分后面也是 -1
    ]
    for ci, reqs in enumerate(cases):
        q, k, v, idx, cq, ck, el, sl, kl = synth(reqs, seed=ci, dev=dev)
        out = new(q, k, v, idx, cq, ck, el, sl)
        ref = vendor(sg, q, k, v, idx, cq, ck, kl)
        r32 = fp32_reference(q, k, v, idx, el, sl)
        e_new, e_ref = (out.float() - r32).abs(), (ref.float() - r32).abs()
        amp = float(r32.abs().amax((1, 2)).max())
        rms_new, rms_ref = float(e_new.pow(2).mean().sqrt()), float(e_ref.pow(2).mean().sqrt())
        mx_new, mx_ref = float(e_new.max()), float(e_ref.max())
        both = float((out.float() - ref.float()).abs().max())
        print(f"  {str(reqs)[:70]}：输出幅度 {amp:.3f}；对 fp32 的均方根 新 {rms_new:.6f} / 原内核 {rms_ref:.6f}，"
              f"最大 新 {mx_new:.5f} / 原内核 {mx_ref:.5f}；两者相差 {both:.5f}（一个 bf16 台阶 {amp * 2 ** -8:.5f}）", flush=True)
        check(out is not None and not torch.isnan(out.float()).any().item() and rms_new <= rms_ref * 1.05 and mx_new <= mx_ref * 1.25
              and both <= amp * 2 ** -7,
              f"用例 {ci}：没有 NaN，对 fp32 的误差不比原内核大，两者相差不超过两个 bf16 台阶")

    # 2) 重复项：第 10 行的块部分改成 16 个 token 各出现 128 次，新内核只算一次，厂商内核按出现次数加权
    saved = (hsp.MIN_ROWS, hsp.MIN_SEQ)
    hsp.MIN_ROWS, hsp.MIN_SEQ = 0, 0
    try:
        q, k, v, idx, cq, ck, el, sl, kl = synth([(64, 8192)], seed=11, dev=dev)
        idx[10, 16:2048] = idx[10, :16].repeat(1, 128).reshape(-1)[:2032]
        out = new(q, k, v, idx, cq, ck, el, sl)
        ref = vendor(sg, q, k, v, idx, cq, ck, kl)
        uniq = idx[10:11].clone()
        uniq[0, 16:2048] = -1  # 参考里每个 token 只留一次（尾巴还留着）
        r32 = torch.empty((1, HKV * GROUP, D), dtype=torch.float32, device=dev)
        x = uniq[0][uniq[0] >= 0].to(torch.int64)
        sc = torch.einsum("hd,td->ht", q[10].float(), k.view(-1, D)[x].float()) * SCALE
        r32[0] = torch.softmax(sc, -1) @ v.view(-1, D)[x].float()
        d_new = float((out[10].float() - r32[0]).abs().max())
        d_ref = float((ref[10].float() - r32[0]).abs().max())
        print(f"  有重复项的一行：对「每个 token 只算一次」的 fp32 参考，新内核 {d_new:.5f}，厂商内核 {d_ref:.5f}", flush=True)
        check(d_new < 0.004 and d_ref > 0.01 and d_ref > 10 * d_new, "下标表里有重复项时新内核只算一次（厂商内核算两次）")
    finally:
        hsp.MIN_ROWS, hsp.MIN_SEQ = saved

    q, k, v, idx, cq, ck, el, sl, kl = synth([(1024, 8192)], seed=17, dev=dev)
    idx[5] = -1
    out = new(q, k, v, idx, cq, ck, el, sl)
    ref = vendor(sg, q, k, v, idx, cq, ck, kl)
    npr = qsa.sparse_gqa_fwd_interface_triton(q.contiguous(), k, v, max(sl), idx, cq, SCALE)
    check(bool(torch.isnan(out[5].float()).all()) and bool(torch.isnan(ref[5].float()).all()) and bool(torch.isnan(npr[5].float()).all())
          and not bool(torch.isnan(out[6:].float()).any()) and not bool(torch.isnan(ref[6:].float()).any()),
          "全是 -1 的一行：新内核、厂商内核、没有前缀的 Triton 内核都输出 NaN，别的行不受影响")

    # 3) 有效项的排法不影响结果（块部分选满 2048 项的行，尾巴放哪儿都一样）
    a = synth([(40, 1000), (8, 2044)], seed=12, dev=dev, compact=True)
    b = synth([(40, 1000), (8, 2044)], seed=12, dev=dev, compact=False)
    va, vb = a[3] >= 0, b[3] >= 0
    check(bool((va.sum(1) == vb.sum(1)).all()) and bool((torch.sort(a[3], 1).values == torch.sort(b[3], 1).values).all())
          and not bool((a[3] == b[3]).all()),
          "两种排法的下标表每行的有效项一样多、内容一样（排序后逐个相同），只是摆的位置不一样")
    check(bool(((va[:, 1:] > va[:, :-1]).sum() == 0)) and bool(((~va[:, 1:] & va[:, :-1]).int().cumsum(1) > 0).any(1).all())
          and int(((~vb & vb.flip(1).cumsum(1).gt(0).flip(1)).any(1)).sum()) >= 30,
          "压紧的那份每行 -1 都在行尾；没压紧的那份至少 30 行是 -1 夹在中间（尾巴在最后三列）")
    hsp.MIN_ROWS, hsp.MIN_SEQ = 0, 0
    try:
        oa, ob = new(*a[:8]), new(*b[:8])
        r32 = fp32_reference(a[0], a[1], a[2], a[3], a[6], a[7])
        same = bool((oa.float() - ob.float()).abs().max() == 0)
        err = float((oa.float() - r32).abs().max())
    finally:
        hsp.MIN_ROWS, hsp.MIN_SEQ = saved
    check(same, "两种排法的结果逐位相同")
    print(f"  整块不够 512 个的 48 行：对 fp32 参考的最大误差 {err:.5f}（厂商内核对这份没压紧的下标表会出错，这里只看新内核）", flush=True)
    check(err < 0.02, "块部分不满 2048 项的行（压紧排法）结果正确")

    # 4) cu_seqlens 是 int64（服务里的 dtype：这里合成的 int32 张量过一遍 cumsum 也变 int64）
    for ci, reqs in enumerate(([(8192, 65536)], [(3000, 9000), (2510, 65366), (2682, 20000)])):
        q, k, v, idx, cq, ck, el, sl, kl = synth(reqs, seed=30 + ci, dev=dev)
        cq64 = torch.nn.functional.pad(torch.tensor(el, dtype=torch.int64, device=dev).cumsum(0), (1, 0)).contiguous()
        ck64 = ck.to(torch.int64)
        assert cq64.dtype == torch.int64 and ck64.dtype == torch.int64
        o32, o64 = new(q, k, v, idx, cq, ck, el, sl), new(q, k, v, idx, cq64, ck64, el, sl)
        check(o64 is not None and o32 is not None and bool((o32 == o64).all()),
              f"cu_seqlens 是 int64（{'单条请求' if len(reqs) == 1 else '三条请求'}）：结果和 int32 的逐位相同")

    # 5) 阈值和不该走这条路的情形
    q, k, v, idx, cq, ck, el, sl, kl = synth([(1024, 2048)], seed=13, dev=dev)
    fb = lambda *a_, **k_: new(*a_, **k_)
    check(fb(q, k, v, idx, cq, ck, el, sl) is not None, "行数 ≥ MIN_ROWS（1024）：走这条（上下文只有 2048）")
    check(fb(q[1:], k, v, idx[1:], cq, ck, [1023], sl) is None, "行数 1023、上下文 2048：返回 None（原内核更快）")
    q2, k2, v2, idx2, cq2, ck2, el2, sl2, kl2 = synth([(512, 32768)], seed=14, dev=dev)
    check(fb(q2, k2, v2, idx2, cq2, ck2, el2, sl2) is not None, "行数 ≥ MIN_ROWS // 2（512）且最长序列 ≥ MIN_SEQ（32768）：走这条")
    q3, k3, v3, idx3, cq3, ck3, el3, sl3, kl3 = synth([(512, 32767)], seed=14, dev=dev)
    check(fb(q3, k3, v3, idx3, cq3, ck3, el3, sl3) is None, "行数 512、最长序列 32767：返回 None")
    q4, k4, v4, idx4, cq4, ck4, el4, sl4, kl4 = synth([(511, 262144)], seed=15, dev=dev)
    check(fb(q4, k4, v4, idx4, cq4, ck4, el4, sl4) is None, "行数 511、上下文 262144：返回 None")
    check(fb(q.to(torch.float16), k.to(torch.float16), v.to(torch.float16), idx, cq, ck, el, sl) is None, "K / V / q 是 fp16：返回 None")
    check(fb(q, k, v, idx.to(torch.int64), cq, ck, el, sl) is None, "下标不是 int32：返回 None")
    check(fb(q, k, v, idx[:, :2048].contiguous(), cq, ck, el, sl) is None, "下标表宽度不是 2051：返回 None")
    check(fb(q, k, v, idx, cq, ck, [1023, 1], sl) is None, "extend_lens 和行数对不上：返回 None")
    check(fb(q, k[:, :, :128].contiguous(), v[:, :, :128].contiguous(), idx, cq, ck, el, sl) is None, "head_dim 不是 256：返回 None")
    check(hsp.hc_sparse_prefill(q, k, v, idx, cq, ck, el, sl, 1.0 / 8) is None, "缩放不是 1/16：返回 None")
    q5, k5, v5, idx5, cq5, ck5, el5, sl5, kl5 = synth([(16, 2048)] * 65, seed=16, dev=dev)
    check(fb(q5, k5, v5, idx5, cq5, ck5, el5, sl5) is None, "一批 65 条请求（行数 1040）：返回 None")
    if hasattr(torch, "float8_e4m3fn"):
        check(fb(q, k.view(torch.float8_e4m3fn), v.view(torch.float8_e4m3fn), idx, cq, ck, el, sl) is None, "K / V 是 fp8e4m3（fp8 的 KV 缓存）：返回 None")
    saved_on = hsp.HC_SPARSE_PREFILL_ENABLED
    hsp.HC_SPARSE_PREFILL_ENABLED = False
    check(fb(q2, k2, v2, idx2, cq2, ck2, el2, sl2) is None, "开关关掉（进程内改）：返回 None")
    hsp.HC_SPARSE_PREFILL_ENABLED = saved_on
    saved_ws = dict(hsp._WS)
    hsp._WS.clear()
    hsp.WS_LIMIT_BYTES = 1 << 10
    try:
        check(fb(q, k, v, idx, cq, ck, el, sl) is None and not hsp._WS, "工作区分不出来（上限调到 1 KiB）：返回 None，不留半截工作区")
    finally:
        hsp.WS_LIMIT_BYTES = 1 << 31
        hsp._WS.clear()
        hsp._WS.update(saved_ws)

    # 6) 接线
    bsrc = open(bmod.__file__, encoding="utf-8").read()
    check("from sglang.srt.layers.hc_sparse_prefill import (" in bsrc and bsrc.count("self._hc_sparse_prefill_or(") == 2
          and "    def _hc_sparse_prefill_or(" in bsrc,
          "后端文件里有 _hc_sparse_prefill_or，有前缀（厂商内核）和没有前缀（Triton 内核）两条路都先试新内核")
    run = bmod.QwenSparseAttnBackend._hc_sparse_prefill_or
    calls = []

    def original():
        calls.append(1)
        return torch.full((q2.shape[0], HKV * GROUP, D), 7.0, dtype=torch.bfloat16, device=dev)

    hsp.MIN_ROWS, hsp.MIN_SEQ = 0, 0
    try:
        bmod.HC_SPARSE_PREFILL_ENABLED, bmod.HC_SPARSE_PREFILL_CHECK = False, False
        calls.clear()
        o = run(None, q2, k2, v2, idx2, cq2, ck2, el2, sl2, original)
        check(o is not None and float(o.float().mean()) == 7.0 and len(calls) == 1, "接线：开关关掉 → 调原来的内核")
        bmod.HC_SPARSE_PREFILL_ENABLED, bmod.HC_SPARSE_PREFILL_CHECK = True, False
        calls.clear()
        o = run(None, q2, k2, v2, idx2, cq2, ck2, el2, sl2, original)
        check(o is not None and float(o.float().mean()) != 7.0 and not calls, "接线：开关开着、形状适用 → 不调原来的内核")
        bmod.HC_SPARSE_PREFILL_CHECK = True
        calls.clear()
        o2 = run(None, q2, k2, v2, idx2, cq2, ck2, el2, sl2, original)
        check(o2 is not None and bool((o2 == o).all()) and len(calls) == 1, "接线：排查模式 → 两条都算，用新内核的")
    finally:
        bmod.HC_SPARSE_PREFILL_ENABLED, bmod.HC_SPARSE_PREFILL_CHECK = hsp.HC_SPARSE_PREFILL_ENABLED, hsp.HC_SPARSE_PREFILL_CHECK
        hsp.MIN_ROWS, hsp.MIN_SEQ = saved
    code = ("import sglang.srt.layers.hc_sparse_prefill as m; "
            "print(m.HC_SPARSE_PREFILL_ENABLED, m.HC_SPARSE_PREFILL_CHECK, m.MIN_ROWS, m.MIN_SEQ)")
    for env_add, wantv in ((("SGLANG_HC_SPARSE_PREFILL", "0"), "False False"),
                           (("SGLANG_HC_SPARSE_PREFILL", "1"), "True False"),
                           (("SGLANG_HC_SPARSE_PREFILL_CHECK", "1"), "True True"),
                           (("SGLANG_HC_SPARSE_PREFILL_CHECK", "0"), "True False")):
        env = dict(os.environ, PYTHONWARNINGS="ignore")
        env.update([env_add])
        p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=600)
        check(p.returncode == 0 and p.stdout.strip().endswith(f"{wantv} 1024 32768"),
              f"{env_add[0]}={env_add[1]} 的子进程：开关、排查模式、阈值是 {wantv} 1024 32768")

    # 7) 参考：空卡上的 GPU 时间
    for ci, reqs in enumerate(([(8192, 16384)], [(8022, 65366)], [(8192, 262144)], [(8192, 8192)], [(1024, 8192)], [(512, 65536)])):
        q, k, v, idx, cq, ck, el, sl, kl = synth(reqs, seed=20 + ci, dev=dev)
        t_new = timed(lambda: new(q, k, v, idx, cq, ck, el, sl))
        t_ref = timed(lambda: vendor(sg, q, k, v, idx, cq, ck, kl))
        line = f"  参考：{str(reqs):20} 新内核 {t_new:6.2f} ms，厂商内核 {t_ref:6.2f} ms"
        if el == sl:
            t_np = timed(lambda: qsa.sparse_gqa_fwd_interface_triton(q.contiguous(), k, v, max(sl), idx, cq, SCALE))
            line += f"，没有前缀时走的 Triton 内核 {t_np:6.2f} ms"
        print(line, flush=True)
    # 8) 编译的份数
    p0, a0 = variants(hsp._tile_prep), variants(hsp._tile_attn)
    print(f"  整个自检跑到这里：_tile_prep 编了 {p0} 份，_tile_attn 编了 {a0} 份", flush=True)
    check(p0 == 2 and a0 == 1, "只有 cu_seqlens 是 int32 / int64 的各一份（_tile_prep 2 份，_tile_attn 1 份）")
    seen = service_shapes(hsp, new, dev)
    new_prep, new_attn = sum(x[0] for x in seen), sum(x[1] for x in seen)
    print(f"  服务里的 {len(seen)} 种形状（单条的 8 块、各种尾块、多条混在一批、int64 的 cu_seqlens）：新增 _tile_prep {new_prep} 份、_tile_attn {new_attn} 份",
          flush=True)
    check(new_prep == 0 and new_attn == 0 and not any(x[2] for x in seen),
          "按服务里的形状序列再走一遍，两个内核都不新编、都走这条")
    alloc = torch.empty(8192 * TOPK + 4, dtype=torch.int32, device=dev)
    alloc.fill_(-1)
    q, k, v, idx, cq, ck, el, sl, kl = synth([(8192, 16384)], seed=23, dev=dev)
    for off in (1, 2, 3):
        v_ = alloc[off:off + 8192 * TOPK].view(8192, TOPK)
        assert v_.is_contiguous() and v_.data_ptr() % 16
        check(new(q, k, v, v_, cq, ck, el, sl) is None and variants(hsp._tile_prep) == p0, f"下标表是 16 字节不对齐的整张表（偏移 {off * 4} 字节）：返回 None，不新编")
    cq8 = torch.empty(4, dtype=torch.int64, device=dev)
    cq8[1:3] = cq.to(torch.int64)
    cq8 = cq8[1:3]
    assert cq8.data_ptr() % 16
    check(new(q, k, v, idx, cq8, ck.to(torch.int64), el, sl) is None, "cu_seqlens 不是 16 字节对齐的：返回 None")
    code = """
import torch
import sglang.srt.layers.hc_sparse_prefill as m
dev = torch.device("cuda")
n = lambda fn: sum(len(v[0]) for v in fn.device_caches.values())
m.hc_sparse_prefill_warmup()
p0, a0 = n(m._tile_prep), n(m._tile_attn)
for reqs in ([(8192, 16384)], [(8045, 65366)], [(8045, 65445), (8192, 8192)]):
    el = [r[0] for r in reqs]; sl = [r[1] for r in reqs]; rows = sum(el)
    q = torch.zeros(rows, 4, 256, dtype=torch.bfloat16, device=dev)
    k = torch.zeros(sum(sl), 1, 256, dtype=torch.bfloat16, device=dev)
    idx = torch.zeros(rows, 2051, dtype=torch.int32, device=dev)
    cq = torch.nn.functional.pad(torch.tensor(el, dtype=torch.int64, device=dev).cumsum(0), (1, 0)).contiguous()
    ck = torch.nn.functional.pad(torch.tensor(sl, dtype=torch.int64, device=dev).cumsum(0), (1, 0)).contiguous()
    out = m.hc_sparse_prefill(q, k, k, idx, cq, ck, el, sl, 1.0 / 16)
    assert out is not None and not torch.isnan(out.float()).any()
print(n(m._tile_prep), n(m._tile_attn), p0, a0)
"""
    env = dict(os.environ, PYTHONWARNINGS="ignore")
    p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=900)
    print("  预热的子进程：" + (p.stdout.strip().splitlines() or ["(没有输出)"])[-1] + (p.stderr.strip()[-600:] if p.returncode else ""), flush=True)
    check(p.returncode == 0 and p.stdout.strip().endswith("1 1 1 1"),
          "新进程里先 hc_sparse_prefill_warmup()：两个内核各编 1 份，之后三种形状的调用都不新编")
    bsrc2 = open(bmod.__file__, encoding="utf-8").read()
    check("    hc_sparse_prefill_warmup()\n" in bsrc2[bsrc2.index("    def __init__(self, runner=None) -> None:"):bsrc2.index("    def _kv_descales(")],
          "后端初始化的最后调 hc_sparse_prefill_warmup()（引擎启动时编好）")
    print("结果：", "FAIL" if failed else "全部通过")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
