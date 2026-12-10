# -*- coding: utf-8 -*-
"""稀疏注意力的解码内核（移植包加的，gfx928 用）。

全注意力层（这个模型 10 层）解码时每个请求只在 indexer 选出的 token 上做注意力：预算 index_topk = 2048，
运行时的 topk 是 2048 + 4 - 1 = 2051（kernel.py 里 final_topk = token_topk + compress_ratio - 1），
所以 topk 不是 2 的幂，设计规则时不能按「整除 topk」来。
镜像里的路径（qwen_sparse_attn_backend.py 的 HIP 分支 → sparse_gqa_packed_decode_triton）是把 prefill
的内核 `_sparse_gqa_chunk_prefill` 按 q_len = 1 复用：每条请求每个 KV 头一个单 warp 的程序，按实际有效长度
一块一块串行。TP=4 时每卡只有 1 个 KV 头，c4 一共 4 个程序、占 120 个 CU 的 3%，满 2051 个 key 时一层 390 us，
十层 3.9 ms —— 这是 64k 上下文下 c4 每步比短请求慢 5 ms 里的头一项（另一项是 K/V 压实，约 0.95 ms）。
它前面还有 arange / masked_fill / contiguous 三个小算子（相对下标表），每层也是几十微秒的启动开销。

这里换成两个内核：
  1) _dec_partial：把一条请求的 key 按块（BLOCK_N = 32 个 key 一块）切成若干段，每段一个程序
     （程序总数凑到 TARGET_PROGRAMS = 128 为止），各算各的（在线 softmax 的 m / l / 未归一化的加权和）；
     段内按实际有效长度循环（循环次数是运行时的量，和原内核一样），有效 key 少就只跑有效的块；
  2) _dec_combine：一条请求一个程序，把各段按 m / l 归一后相加。
下标直接用 cu_seqlens_k + 段内位置，不再需要相对下标表。输出是 bf16 的 [B, H, D]，和 q 同形状。

分段规则：总块数 blocks = ceil(topk / 32)；T 是让「批 × KV 头 × T ≤ 128」成立的最大的 2 的幂；
每个程序处理 bpr = ceil(blocks / T) 块，分段数 = ceil(blocks / bpr)（任意整数）。
topk 2051 → 65 块：批 1 / 2 / 4 / 8 / 12 / 16 → 65 / 33 / 22 / 13 / 8 / 8 段。
topk 2048 是 64 块，每段的块数都除得尽：批 1 / 2 / 4 / 8 / 12 / 16 → 64 / 32 / 16 / 16 / 8 / 8 段。

和原内核的差：bf16 输出的最大差 1e-3 量级（fp32 累加顺序不同），不是逐位相同。
没有有效 key 的行（只有图里的补位行会这样）输出 0（原内核是 NaN）。

配置（逐个批大小扫过，见 tests/hc_sparse_decode_test.py 的参考一节；gfx928 单卡，cuda graph 里的 GPU 耗时，
TP=4：每卡 4 个 q 头、1 个 KV 头、head_dim 256、topk 2051）：
  BLOCK_N：32。批 12 / 16 上比 16 快 10 us（59 / 72 对 70 / 82），批 1～8 持平或快 1 us；
  每个程序的块数按上面的规则：批 4 的 5 块（22 段）26.7 us、批 8 的 5 块（13 段）41.7 us，都是各自扫出来最快的；
  分段内核：4 个 warp、2 级流水；
  合并内核：按列切开让寄存器装得下，列数为 1 用 4 个 warp，否则批 × KV 头 ≥ 4 用 2 个 warp（其余 4 个）。
每层耗时（满 2051 个 key）：批 1 约 15 us、批 2 约 19 us、批 4 约 27 us、批 8 约 42 us、批 12 约 59 us、批 16 约 72 us；
原路径 357～416 us（含相对下标表）。有效 key 只有 100 个时：批 1 / 4 / 12 / 16 = 15 / 21 / 23 / 23 us，原路径 38～40 us；
1000 个时：批 4 / 16 = 21 / 51 us，原路径 190～214 us。
批 ≥ 4 以后新内核读零散的 512 字节一行（K / V 各一行），实际带宽 390～420 GB/s，再快要换访存方式。

不适用时返回 None，调用方走原路径：fp8 的 K/V、dtype 不一致、q 的头数不是 KV 头数的整数倍或比值 > 16、
head_dim 不是 2 的幂。
SGLANG_HC_SPARSE_DECODE=0 关掉（只作 A/B）；SGLANG_HC_SPARSE_DECODE_SPLIT=<n> 固定分段数（最多 n 段，只作 A/B）。
只在 hcu 上开。
"""
from __future__ import annotations

import logging
import os
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.srt.utils.common import get_bool_env_var, is_hcu

HC_SPARSE_DECODE_ENABLED = is_hcu() and get_bool_env_var("SGLANG_HC_SPARSE_DECODE", "true")
SPLIT_OVERRIDE = int(os.environ.get("SGLANG_HC_SPARSE_DECODE_SPLIT", "0"))
TARGET_PROGRAMS = 128  # 分段内核的程序总数（批 × KV 头 × 分段数）往上凑到这么多
BLOCK_N = 32  # 分段内核一块 32 个 key
MAX_GROUP = 16  # 一个 KV 头最多带这么多 q 头（内核里的 q 头一维固定 16）
COMBINE_ELEMS = 16384  # 合并内核一次装进寄存器的元素数上限，超了按列再切

logger = logging.getLogger(__name__)
NEGINF = tl.constexpr(float("-inf"))
LOG2E = tl.constexpr(1.4426950408889634)  # 内核里的全局量只能是 constexpr(...)，写成「名字: tl.constexpr = 值」这版 Triton 不认
_LOGGED = False  # 第一次用上时在日志里说一声


@triton.jit
def _dec_partial(q, k, v, pm, pl, pacc, cu_k, counts, scale, sk, topk,
                 HKV: tl.constexpr, GROUP: tl.constexpr, D: tl.constexpr,
                 NSEG: tl.constexpr, CHUNK: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    sp = tl.program_id(1)
    b = pid // HKV
    g = pid % HKV
    k0 = tl.load(cu_k + b).to(tl.int64)
    n = tl.minimum(tl.load(counts + b), topk)
    start = sp * CHUNK
    if start < n:
        offs_h = tl.arange(0, 16)
        offs_d = tl.arange(0, D)
        qv = tl.load(q + b * (HKV * GROUP * D) + (g * GROUP + offs_h[:, None]) * D + offs_d[None, :],
                     mask=(offs_h < GROUP)[:, None], other=0.0)
        qv = (qv * scale * LOG2E).to(qv.dtype)
        offs_n = tl.arange(0, BLOCK_N)
        mx = tl.full([16], NEGINF, tl.float32)
        ln = tl.zeros([16], tl.float32)
        acc = tl.zeros([16, D], tl.float32)
        ne = tl.minimum(n, start + CHUNK)  # ne = min(n, 本段的末尾)：最后一段可能不满，别越过本段
        nb = (ne - start + BLOCK_N - 1) // BLOCK_N
        for i in range(0, nb * BLOCK_N, BLOCK_N):  # 循环次数是运行时的量：有效 key 少就只跑有效的块
            pos = start + i + offs_n
            valid = pos < ne
            tok = k0 + pos
            keys = tl.load(k + g * sk + tok[None, :] * D + offs_d[:, None], mask=valid[None, :], other=0.0)
            values = tl.load(v + g * sk + tok[:, None] * D + offs_d[None, :], mask=valid[:, None], other=0.0)
            sc = tl.dot(qv, keys)
            sc = tl.where(valid[None, :], sc, NEGINF)
            nmx = tl.maximum(mx, tl.max(sc, 1))
            alpha = tl.math.exp2(mx - nmx)
            p = tl.math.exp2(sc - nmx[:, None])
            acc = tl.dot(p.to(values.dtype), values, acc * alpha[:, None])
            ln = ln * alpha + tl.sum(p, 1)
            mx = nmx
        idx = (pid * NSEG + sp).to(tl.int64)
        tl.store(pm + idx * 16 + offs_h, mx)
        tl.store(pl + idx * 16 + offs_h, ln)
        row = tl.minimum(offs_h, GROUP - 1)
        tl.store(pacc + idx * GROUP * D + row[:, None] * D + offs_d[None, :], acc, mask=(offs_h < GROUP)[:, None])


@triton.jit
def _dec_combine(pm, pl, pacc, out, counts, topk, NH: tl.constexpr, HKV: tl.constexpr, GROUP: tl.constexpr,
                 R: tl.constexpr, D: tl.constexpr, DC: tl.constexpr, NC: tl.constexpr,
                 NSPLIT: tl.constexpr, NSEG: tl.constexpr, CHUNK: tl.constexpr):
    pid = tl.program_id(0)
    col = tl.program_id(1)
    b = pid // HKV
    g = pid % HKV
    n = tl.minimum(tl.load(counts + b), topk)
    offs_s = tl.arange(0, NSPLIT)  # 凑到 2 的幂（tl.arange 的要求）
    offs_h = tl.arange(0, R)
    offs_d = col * DC + tl.arange(0, DC)
    vs = (offs_s * CHUNK) < n
    hr = offs_h < GROUP
    base = (pid * NSEG).to(tl.int64)  # 行要按真正的分段数走，按凑过的数走会读到别的请求的行
    ms = tl.load(pm + (base + offs_s)[:, None] * 16 + g * GROUP + offs_h[None, :],
                 mask=vs[:, None] & hr[None, :], other=NEGINF)
    ls = tl.load(pl + (base + offs_s)[:, None] * 16 + g * GROUP + offs_h[None, :],
                 mask=vs[:, None] & hr[None, :], other=0.0)
    m = tl.max(ms, 0)
    m = tl.where(m == NEGINF, 0.0, m)
    w = tl.math.exp2(ms - m[None, :])
    a = tl.load(pacc + ((base + offs_s)[:, None, None] * GROUP + offs_h[None, :, None]) * D + offs_d[None, None, :],
                mask=(vs[:, None, None] & hr[None, :, None]), other=0.0)
    den = tl.sum(ls * w, 0)
    o = tl.sum(a * w[:, :, None], 0) / tl.where(den > 0.0, den, 1.0)[:, None]
    tl.store(out + b * (NH * D) + (g * GROUP + offs_h[:, None]) * D + offs_d[None, :],
             o.to(out.dtype.element_ty), mask=hr[:, None])


def pick_blocks(batch: int, num_kv_heads: int, topk: int) -> int:
    """分段内核每个程序处理几块（BLOCK_N 个 key 一块）；凑不出来（批 ≤ 0 也算）返回 0。"""
    if batch <= 0 or num_kv_heads <= 0 or topk <= 0:
        return 0
    blocks = triton.cdiv(topk, BLOCK_N)
    if SPLIT_OVERRIDE > 0:
        if SPLIT_OVERRIDE > blocks:
            return 0
        return triton.cdiv(blocks, SPLIT_OVERRIDE)
    target = 1
    while batch * num_kv_heads * (target * 2) <= TARGET_PROGRAMS:
        target *= 2
    return triton.cdiv(blocks, target)


def decode_config(batch: int, num_kv_heads: int, topk: int, group: int, head_dim: int) -> Optional[tuple]:
    """这个形状用的 (NSEG, CHUNK, BLOCK_N, num_stages, R, NC, DC, NSPLIT)；不适用返回 None。
    NSPLIT 是 NSEG 凑到 2 的幂的数（合并内核里 tl.arange 的长度），中间缓冲区按 NSEG 分行。"""
    if not HC_SPARSE_DECODE_ENABLED:
        return None
    if batch <= 0 or topk <= 0 or num_kv_heads <= 0:
        return None
    if not 1 <= group <= MAX_GROUP:
        return None
    if head_dim & (head_dim - 1) or head_dim < 16:
        return None
    bpr = pick_blocks(batch, num_kv_heads, topk)
    if bpr <= 0:
        return None
    nseg = triton.cdiv(triton.cdiv(topk, BLOCK_N), bpr)
    chunk = bpr * BLOCK_N
    nsplit = triton.next_power_of_2(nseg)
    r = triton.next_power_of_2(group)
    nc = triton.next_power_of_2(max(1, (nsplit * r * head_dim + COMBINE_ELEMS - 1) // COMBINE_ELEMS))
    while head_dim % nc or (head_dim // nc) & (head_dim // nc - 1):
        nc //= 2
    if nc < 1:
        return None
    return nseg, chunk, BLOCK_N, 2, r, nc, head_dim // nc, nsplit


def hc_sparse_decode(q, packed_k, packed_v, cu_seqlens_k, valid_counts, scale, topk: int):
    """解码一步的稀疏注意力。返回 [B, H, D]（和 q 同形状、同 dtype、连续）；不适用返回 None（调用方走原路径）。

    q：[B, H, D] 连续的 bf16 / fp16；packed_k / packed_v：压实后的 K/V，[容量, KV 头, D]（第 b 条请求的
    有效行在 [cu_seqlens_k[b], cu_seqlens_k[b] + valid_counts[b])）；valid_counts、cu_seqlens_k：int32；topk：预算。
    """
    try:
        if (
            q.dim() != 3
            or not q.is_contiguous()
            or q.dtype not in (torch.bfloat16, torch.float16)
            or not q.is_cuda
        ):
            return None
        batch, heads, head_dim = q.shape
        if packed_k.dim() != 3 or packed_k.stride(2) != 1 or packed_v.stride(2) != 1:
            return None
        if packed_k.dtype != q.dtype or packed_v.dtype != q.dtype:
            return None
        hkv = packed_k.shape[1]
        if packed_v.shape[1] != hkv or packed_k.shape[2] != head_dim or packed_v.shape[2] != head_dim:
            return None
        if heads % hkv or valid_counts.dim() != 1 or valid_counts.shape[0] != batch or cu_seqlens_k.numel() < batch + 1:
            return None
        if valid_counts.dtype != torch.int32 or cu_seqlens_k.dtype != torch.int32:
            return None
        cfg = decode_config(batch, hkv, int(topk), heads // hkv, head_dim)
        if cfg is None:
            return None
        nseg, chunk, block_n, stages, r, nc, dc, nsplit = cfg
        group = heads // hkv
        combine_warps = 4 if nc == 1 or batch * hkv < 4 else 2
        nprog = batch * hkv * nseg
        dev = q.device
        pm = torch.empty((nprog * 16,), dtype=torch.float32, device=dev)
        pl = torch.empty((nprog * 16,), dtype=torch.float32, device=dev)
        pacc = torch.empty((nprog * group * head_dim,), dtype=torch.float32, device=dev)
        out = torch.empty_like(q)
        _dec_partial[(batch * hkv, nseg)](
            q, packed_k, packed_v, pm, pl, pacc, cu_seqlens_k, valid_counts, float(scale),
            packed_k.stride(1), int(topk),
            HKV=hkv, GROUP=group, D=head_dim, NSEG=nseg, CHUNK=chunk, BLOCK_N=block_n,
            num_warps=4, num_stages=stages,
        )
        _dec_combine[(batch * hkv, nc)](
            pm, pl, pacc, out, valid_counts, int(topk),
            NH=heads, HKV=hkv, GROUP=group, R=r, D=head_dim, DC=dc, NC=nc, NSPLIT=nsplit, NSEG=nseg, CHUNK=chunk,
            num_warps=combine_warps, num_stages=1,
        )
        global _LOGGED
        if not _LOGGED:
            _LOGGED = True
            logger.info("hc_sparse_decode：第一次用上（批 %d，KV 头 %d，每组 %d 个 q 头，head_dim %d，topk %d，分 %d 段）",
                        batch, hkv, group, head_dim, topk, nseg)
        return out
    except Exception:  # 内核启动不了也不能让服务挂：退回原路径
        logger.warning("hc_sparse_decode 出错，这一步走原路径", exc_info=True)
        return None


# ----------------------------------------------------------------------------------------------------------------
# 直接取数的版本（第 26 条）：key 不先压实到一块连续的缓冲区，_dec_partial 按页表自己取（只在池子按 token 连续存时用）
# ----------------------------------------------------------------------------------------------------------------
FUSED_ENABLED = get_bool_env_var("SGLANG_HC_SPARSE_DECODE_FUSED", "true")


@triton.jit
def _dec_partial_paged(q, k, v, pm, pl, pacc, ti, r2t, req_idx, seq_lens, counts, scale,
                       sk, ti_stride, req_stride, topk,
                       HKV: tl.constexpr, GROUP: tl.constexpr, D: tl.constexpr,
                       NSEG: tl.constexpr, CHUNK: tl.constexpr, BLOCK_N: tl.constexpr):
    """_dec_partial 的直接取数版，算法和分段规则都一样，只差 key 从哪来：第 b 条请求的第 pos 个 key 是
    ti[b * ti_stride + pos]（token 在这条请求里的位置），经 req_to_token[req_idx[b], 位置] 换成池子里的槽位。
    位置不在 [0, seq_lens[b]) 里的（补位的 -1）按无效 key 处理，和压实内核的判法相同。"""
    pid = tl.program_id(0)
    sp = tl.program_id(1)
    b = pid // HKV
    g = pid % HKV
    n = tl.minimum(tl.load(counts + b), topk)
    start = sp * CHUNK
    if start < n:
        length = tl.load(seq_lens + b)
        row = r2t + tl.load(req_idx + b).to(tl.int64) * req_stride
        ti_row = ti + b * ti_stride
        offs_h = tl.arange(0, 16)
        offs_d = tl.arange(0, D)
        qv = tl.load(q + b * (HKV * GROUP * D) + (g * GROUP + offs_h[:, None]) * D + offs_d[None, :],
                     mask=(offs_h < GROUP)[:, None], other=0.0)
        qv = (qv * scale * LOG2E).to(qv.dtype)
        offs_n = tl.arange(0, BLOCK_N)
        mx = tl.full([16], NEGINF, tl.float32)
        ln = tl.zeros([16], tl.float32)
        acc = tl.zeros([16, D], tl.float32)
        ne = tl.minimum(n, start + CHUNK)
        nb = (ne - start + BLOCK_N - 1) // BLOCK_N
        for i in range(0, nb * BLOCK_N, BLOCK_N):
            pos = start + i + offs_n
            valid = pos < ne
            lt = tl.load(ti_row + pos, mask=valid, other=-1)
            valid = valid & (lt >= 0) & (lt < length)
            slot = tl.load(row + tl.where(valid, lt, 0), mask=valid, other=0).to(tl.int64)
            keys = tl.load(k + g * sk + slot[None, :] * D + offs_d[:, None], mask=valid[None, :], other=0.0)
            values = tl.load(v + g * sk + slot[:, None] * D + offs_d[None, :], mask=valid[:, None], other=0.0)
            sc = tl.dot(qv, keys)
            sc = tl.where(valid[None, :], sc, NEGINF)
            nmx = tl.maximum(mx, tl.max(sc, 1))
            alpha = tl.math.exp2(mx - nmx)
            p = tl.math.exp2(sc - nmx[:, None])
            acc = tl.dot(p.to(values.dtype), values, acc * alpha[:, None])
            ln = ln * alpha + tl.sum(p, 1)
            mx = nmx
        idx = (pid * NSEG + sp).to(tl.int64)
        tl.store(pm + idx * 16 + offs_h, mx)
        tl.store(pl + idx * 16 + offs_h, ln)
        rowh = tl.minimum(offs_h, GROUP - 1)
        tl.store(pacc + idx * GROUP * D + rowh[:, None] * D + offs_d[None, :], acc, mask=(offs_h < GROUP)[:, None])


def hc_sparse_decode_paged(q, k_buffer, v_buffer, req_to_token, req_indices, topk_indices,
                           sequence_lens, valid_counts, scale, topk: int):
    """解码一步的稀疏注意力，key 直接从 K/V 池子里取（省掉压实那一步）。返回 [B, H, D]（和 q 同形状、同 dtype、连续）；
    不适用返回 None（调用方走「压实 + hc_sparse_decode」）。

    只认池子按 token 连续存的排布（SGLANG_USE_HND_KVCACHE）：K、V 都是 [页, KV 头, 页内位置, 维]，一个 token 的一行是连续的。
    q：[B, H, D]；req_to_token：[请求数, 上下文长度]，int32 / int64；req_indices：[B]；topk_indices：[B, topk] int32；
    sequence_lens / valid_counts：[B] int32。K/V 是 fp8 的不接（压实时要带着反量化的系数）。"""
    try:
        if not FUSED_ENABLED:
            return None
        if (
            q.dim() != 3
            or not q.is_contiguous()
            or q.dtype not in (torch.bfloat16, torch.float16)
            or not q.is_cuda
        ):
            return None
        batch, heads, head_dim = q.shape
        if k_buffer.dim() != 4 or v_buffer.shape != k_buffer.shape:
            return None
        if k_buffer.dtype != q.dtype or v_buffer.dtype != q.dtype:
            return None
        hkv = k_buffer.shape[1]
        if k_buffer.shape[3] != head_dim:
            return None
        # 一个 token 的一行要连续，行之间等距：地址 = 槽位 * 维 + 头 * 步长
        if k_buffer.stride(3) != 1 or v_buffer.stride(3) != 1:
            return None
        if k_buffer.stride(2) != head_dim or v_buffer.stride(2) != head_dim:
            return None
        sk = k_buffer.stride(1)
        if sk <= 0 or k_buffer.stride(0) != hkv * sk or v_buffer.stride(0) != hkv * sk or v_buffer.stride(1) != sk:
            return None
        if req_to_token.dim() != 2 or req_to_token.stride(1) != 1 or req_to_token.dtype not in (torch.int32, torch.int64):
            return None
        if req_to_token.stride(0) <= 0 or req_indices.dim() != 1 or req_indices.shape[0] != batch:
            return None
        if topk_indices.dim() != 2 or topk_indices.shape[0] != batch or topk_indices.shape[1] != topk:
            return None
        if topk_indices.dtype != torch.int32 or topk_indices.stride(1) != 1 or topk_indices.stride(0) <= 0:
            return None
        if sequence_lens.dtype != torch.int32 or valid_counts.dtype != torch.int32:
            return None
        if sequence_lens.dim() != 1 or valid_counts.shape[0] != batch or sequence_lens.shape[0] < batch:
            return None
        if heads % hkv:
            return None
        cfg = decode_config(batch, hkv, int(topk), heads // hkv, head_dim)
        if cfg is None:
            return None
        nseg, chunk, block_n, stages, r, nc, dc, nsplit = cfg
        group = heads // hkv
        nprog = batch * hkv * nseg
        dev = q.device
        pm = torch.empty((nprog * 16,), dtype=torch.float32, device=dev)
        pl = torch.empty((nprog * 16,), dtype=torch.float32, device=dev)
        pacc = torch.empty((nprog * group * head_dim,), dtype=torch.float32, device=dev)
        out = torch.empty_like(q)
        _dec_partial_paged[(batch * hkv, nseg)](
            q, k_buffer, v_buffer, pm, pl, pacc, topk_indices, req_to_token, req_indices, sequence_lens, valid_counts,
            float(scale), sk, topk_indices.stride(0), req_to_token.stride(0), int(topk),
            HKV=hkv, GROUP=group, D=head_dim, NSEG=nseg, CHUNK=chunk, BLOCK_N=block_n,
            num_warps=4, num_stages=stages,
        )
        combine_warps = 4 if nc == 1 or batch * hkv < 4 else 2
        _dec_combine[(batch * hkv, nc)](
            pm, pl, pacc, out, valid_counts, int(topk),
            NH=heads, HKV=hkv, GROUP=group, R=r, D=head_dim, DC=dc, NC=nc, NSPLIT=nsplit, NSEG=nseg, CHUNK=chunk,
            num_warps=combine_warps, num_stages=1,
        )
        global _LOGGED
        if not _LOGGED:
            _LOGGED = True
            logger.info("hc_sparse_decode：第一次用上（直接取数，批 %d，KV 头 %d，每组 %d 个 q 头，head_dim %d，topk %d，分 %d 段）",
                        batch, hkv, group, head_dim, topk, nseg)
        return out
    except Exception:  # 内核启动不了也不能让服务挂：退回原路径
        logger.warning("hc_sparse_decode_paged 出错，这一步走原路径", exc_info=True)
        return None
