# -*- coding: utf-8 -*-
"""稀疏注意力的 prefill 内核（移植包加的，gfx928 用）。

全注意力层（这个模型 10 层）prefill 时，每个 query 行只在 indexer 选出的 token 上做注意力：一块 8192 行，
每行一张 2051 宽的下标表（topk_indices，请求内的 token 号，-1 是补位）。镜像里的路径
（qwen_sparse_attn_backend.py 的 HIP 分支 → flash_attn 的 sparse_gqa_attn_func）每行各读各的 key：
一行选 2051 个 key 就是 2051 × 256 × 2 字节 × 2（K、V）≈ 2.1 MB，相邻的行选中的其实差不多，各读各的把带宽花在重复上
（65k 上下文一块 8192 行一层 10～40 ms，一条 65k 请求十层合计约 1.7 s）。

这里换成「一块 16 行共享 key」的精确稀疏注意力（结果和逐行算的一样，不是近似），两个内核：
  1) _tile_prep：每 16 行一块，把这 16 行选中的 token 按 4 个一组求并集（下标表是按块构造的，kernel.py 的
     expand_qsa_block_indices：每行最多 512 个整块 + 末尾当前不满的那一块，块号来自 top-k，不重复，所以一块的并集
     最多 16 × 513 = 8208 项；没有前缀的头几行只有尾巴里的一两项，有效项是压紧放的，-1 都在每行末尾）。
     做法是每个块一块按块号的 64 位成员表（每行 4 位，对应块内 4 个 token）：
     清零 → 每个有效下标做一次 atomic_or → 顺序扫一遍，非零的块号和成员字压紧。一个程序一块，不跨请求；
  2) _tile_attn：一块一个程序，16 行 × 每卡的 q 头一起算，只在并集的 key 上过一遍在线 softmax，
     每个并集块查成员字：这一行没选的 key 不进 softmax。

和原内核的差：不是逐位相同。真实输入（65k 上下文一块 8022 行）上对纯 fp32 的均方根误差是原内核的 0.92 倍，
两者的输出相差不超过一个 bf16 台阶。重复的下标这里只算一次、原内核算两次：真实下标表没有重复项
（块号来自 top-k，不重复；尾巴只在当前块不满时才有），有重复的表结果不同。
下标表全是 -1 的行输出是 NaN（原内核也是）。
下标只在构造保证的范围内读：每条请求自己的 K/V（请求内的 token 号，expand_qsa_block_indices 把不小于序列长度的项置成 -1）；
读越界在 gfx928 上会直接 VMFault，所以下标表不是这个构造时不要走这条。

每块的工作区从一块常驻显存里切（只增不减，按 8192 行、65k 上下文约 100 MB，256k 约 320 MB，在静态显存之外），
第一次用的时候分不出来就返回 None 走原路径。工作区上限 2 GiB，超了也走原路径。

不适用时返回 None，调用方走原路径：开关关掉、不是 hcu、K/V 不是 bf16、head_dim 不是 256、缩放不是 1/16、
下标不是 int32、行数和最长序列没过阈值（见下）、下标表的宽度和 2051 对不上构造（见 ss 的算法）。
阈值：行数 ≥ MIN_ROWS，或者行数 ≥ MIN_ROWS // 2 且最长序列 ≥ MIN_SEQ。行数少的时候一块一个程序、占不满卡，
原内核更快（单条请求、合成下标表的实测，ms，原内核 → 这里）：
    行数   上下文 8192   16384    32768    65536   131072   262144
     256   0.64→1.37   0.86→2.30  1.61→3.30  2.42→4.09  2.97→4.70  3.30→5.15
     512   0.81→1.37   1.87→2.28  3.46→3.28  5.23→4.08  6.51→4.65  7.24→5.17
     768   0.86→1.37   2.60→2.27  5.20→3.28  7.76→4.09  9.69→4.73 10.81→5.29
    1024   1.48→1.38   3.74→2.29  7.19→3.29 10.60→4.13 13.18→4.83 14.62→5.62
    4096   3.94→2.49  12.46→4.80 28.56→7.47 42.59→9.86 53.26→12.02 58.91→15.82
    8192   6.93→2.91  19.89→6.80 55.00→11.55 85.50→15.78 107.01→20.31 118.98→31.57
（上下文 4096 及以下：行数 512 以上原内核 0.78 → 这里 0.78，1024 以上 1.42 → 0.80。）
真实下标表里相邻的行选中的块比合成的重合得多，这里的数对新内核是偏保守的。
SGLANG_HC_SPARSE_PREFILL=0 关掉（只作 A/B）；SGLANG_HC_SPARSE_PREFILL_CHECK=1 每次同时跑原内核并记两者的差（只做排查，很慢）。

编译的份数：Triton 按参数的「特征」各编一份（整数是不是 1、是不是 16 的整数倍；指针是不是 16 字节对齐），每种特征第一次用到时现编，
一个内核编一次 2.4 s，服务开始以后才编就会卡住引擎（日志里是 Triton kernel '_tile_prep' took … to compile after serving started）。
所以这里让两个内核各只有一份：nreq 不参与特征（do_not_specialize），nblk 向上取到 16 的整数倍（多出来的块成员字是 0，扫过去就完），
下标表和 cu_seqlens 不是 16 字节对齐时返回 None 走原路径，工作区各段的起点都是 16 字节的整数倍；hc_sparse_prefill_warmup()
在后端初始化时把它们编好（引擎启动时多几秒，换来服务开始后不卡）。
"""
from __future__ import annotations

import logging
from typing import Optional, Sequence

import torch
import triton
import triton.language as tl

from sglang.srt.utils.common import get_bool_env_var, is_hcu

HC_SPARSE_PREFILL_ENABLED = is_hcu() and get_bool_env_var("SGLANG_HC_SPARSE_PREFILL", "true")
HC_SPARSE_PREFILL_CHECK = is_hcu() and get_bool_env_var("SGLANG_HC_SPARSE_PREFILL_CHECK", "false")
R = 16  # 一块几行（成员字是 64 位：每行 4 位 × 16 行）
BU = 8  # 注意力内核一次迭代处理几个并集块（32 个 key）
CH = 4096  # 预计算内核一次清零 / 扫多少个块
MIN_ROWS = 1024  # 行数 ≥ 这个数就走这条
MIN_SEQ = 32768  # 行数 ≥ MIN_ROWS // 2 且最长序列 ≥ 这个数也走
WS_LIMIT_BYTES = 1 << 31

logger = logging.getLogger(__name__)
_WS = {}  # 显卡号 → 工作区（int32 的一维张量，只增不减）


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


@triton.jit(do_not_specialize=["nreq"])
def _tile_prep(idx_ptr, s_idx, cu_q_ptr, cu_k_ptr, nreq, nblk,
               d0_ptr, d1_ptr, ub_ptr, ss, um_ptr, cnt_ptr, ti_ptr,
               CH: tl.constexpr, R: tl.constexpr, TP: tl.constexpr, TOP: tl.constexpr, DEDUPE: tl.constexpr):
    """一块 16 行：并集块号 ub[t*ss + j]（升序）、成员字 um[t*ss + j]（int64）、项数 cnt[t]、块的信息 ti[t] = (起始行, K 起点, K 长度, 行数)。"""
    t = tl.program_id(0)
    # 这一块属于哪条请求、从请求内第几行开始（块不跨请求；请求数是运行时的量，逐个数）
    acc = 0
    rq = 0
    r0 = 0
    nr = 0
    for i in range(nreq):
        li = (tl.load(cu_q_ptr + i + 1) - tl.load(cu_q_ptr + i)).to(tl.int32)  # cu_seqlens 是 int32 或 int64 都行
        nt_i = (li + R - 1) // R
        sel = (t >= acc) & (t < acc + nt_i)
        rq = tl.where(sel, i, rq)
        r0 = tl.where(sel, (t - acc) * R, r0)
        nr = tl.where(sel, li - (t - acc) * R, nr)
        acc += nt_i
    row0 = tl.load(cu_q_ptr + rq).to(tl.int32) + r0
    kb = tl.load(cu_k_ptr + rq).to(tl.int32)
    klen = (tl.load(cu_k_ptr + rq + 1) - tl.load(cu_k_ptr + rq)).to(tl.int32)
    tl.store(ti_ptr + t * 4 + 0, row0)
    tl.store(ti_ptr + t * 4 + 1, kb)
    tl.store(ti_ptr + t * 4 + 2, klen)
    tl.store(ti_ptr + t * 4 + 3, nr)
    # 成员表清零（这个块自己的那一段：[t*nblk, (t+1)*nblk)）；清零和后面的 atomic_or 是不同的 warp 在做，中间要有一道屏障
    d0_ptr = d0_ptr + t * nblk
    d1_ptr = d1_ptr + t * nblk
    for c in range(0, nblk, CH):
        o = c + tl.arange(0, CH)
        m = o < nblk
        tl.store(d0_ptr + o, 0, mask=m)
        tl.store(d1_ptr + o, 0, mask=m)
    tl.debug_barrier()
    cols = tl.arange(0, TP)
    for r in tl.static_range(R):
        live = r < nr
        ix = tl.load(idx_ptr + (row0 + r) * s_idx + cols, mask=(cols < TOP) & live, other=-1)
        ok = ix >= 0
        bit = tl.where(ok, 1 << (4 * (r & 7) + (ix & 3)), 0)  # 成员字里这一行占的 4 位
        blk = tl.where(ok, ix >> 2, 0)
        if r < 8:
            dp = d0_ptr
        else:
            dp = d1_ptr
        if DEDUPE:
            # 下标表是按块构造的：一个块的 4 个 token 连着排、从 4 的整数倍的位置开始（见文件头），所以 4 个下标一组、
            # 一次写一个 4 位的成员组（每行 513 次而不是 2051 次）。一组里要是不止一个块（构造变了），这一组退回逐个写。
            key = tl.where(ok, blk + 1, 0).reshape(TP // 4, 4)
            top_key = tl.max(key, 1)
            mixed = tl.sum(((key != 0) & (key != top_key[:, None])).to(tl.int32), 1) > 0
            blkg = top_key - 1
            nib = tl.sum(bit.reshape(TP // 4, 4), 1)
            tl.atomic_or(dp + blkg, nib, mask=((tl.arange(0, TP // 4) * 4 < TOP) & ~mixed & (blkg < nblk)) & (nib != 0))
            bg = blk.reshape(TP // 4, 4)
            big = bit.reshape(TP // 4, 4)
            tl.atomic_or(dp + bg, big, mask=mixed[:, None] & (bg < nblk) & (big != 0))
        else:
            tl.atomic_or(dp + blk, bit, mask=(blk < nblk) & (bit != 0))
    # 读回成员表：绕开 L1（atomic 在 L2 里做，L1 里的行可能是旧的），同样先过屏障
    tl.debug_barrier()
    cnt = tl.zeros((), dtype=tl.int32)
    for c in range(0, nblk, CH):
        o = c + tl.arange(0, CH)
        m = o < nblk
        w0 = tl.load(d0_ptr + o, mask=m, other=0, cache_modifier=".cg")
        w1 = tl.load(d1_ptr + o, mask=m, other=0, cache_modifier=".cg")
        nz = (w0 | w1) != 0
        z = nz.to(tl.int32)
        pos = cnt + tl.cumsum(z, 0) - 1
        st = nz & (pos < ss)
        tl.store(ub_ptr + t * ss + pos, o, mask=st)
        tl.store(um_ptr + t * ss + pos, (w1.to(tl.int64) << 32) | (w0.to(tl.int64) & 0xFFFFFFFF), mask=st)  # 低 32 位先当无符号数看：带符号扩成 64 位会把高位全填成 1
        cnt += tl.sum(z, 0)
    tl.store(cnt_ptr + t, tl.minimum(cnt, ss))


@triton.jit
def _tile_attn(q_ptr, k_ptr, v_ptr, ub_ptr, ss, um_ptr, ti_ptr, cnt_ptr, o_ptr, scale, sq0, sq1, sk, sv,
               H: tl.constexpr, BU: tl.constexpr, D: tl.constexpr, R: tl.constexpr, MP: tl.constexpr):
    """一块 16 行 × H 个头的在线 softmax，key 是这一块的并集（ub[ss*t : ss*t + cnt[t]]）。"""
    t = tl.program_id(0)
    M: tl.constexpr = R * H
    BT: tl.constexpr = BU * 4
    m = tl.arange(0, MP)
    d = tl.arange(0, D)
    rowof = m // H
    h = m % H
    sh = 4 * (rowof % 16)
    row0 = tl.load(ti_ptr + t * 4 + 0)
    kb = tl.load(ti_ptr + t * 4 + 1)
    klen = tl.load(ti_ptr + t * 4 + 2)
    nr = tl.load(ti_ptr + t * 4 + 3)
    cnt = tl.load(cnt_ptr + t)
    rv = (m < M) & (rowof < nr)  # 补位的行（块里多出来的、头的个数不是 2 的幂多出来的）不读不写
    q = tl.load(q_ptr + (row0 + rowof)[:, None] * sq0 + h[:, None] * sq1 + d[None, :], mask=rv[:, None], other=0.0)
    acc = tl.zeros([MP, D], dtype=tl.float32)
    l_i = tl.zeros([MP], dtype=tl.float32)
    m_i = tl.full([MP], -1.0e30, dtype=tl.float32)
    c4 = tl.arange(0, BT)
    tok4 = c4 & 3
    c = c4 >> 2
    beg = t * ss
    nk = kb + klen
    for s in range(0, cnt, BU):
        cm = c < cnt - s
        e = beg + s + c
        tok = kb + tl.load(ub_ptr + e, mask=cm, other=0) * 4 + tok4
        u0 = tl.load(um_ptr + e, mask=cm, other=0)
        member = (((u0[None, :] >> (sh[:, None] + tok4[None, :])) & 1) != 0) & cm[None, :] & rv[:, None]
        ld = (cm & (tok < nk))[:, None]  # 末尾不满 4 个 token 的块，块里超出序列长度的 token 不读
        k = tl.load(k_ptr + tok[:, None] * sk + d[None, :], mask=ld, other=0.0)
        sc = tl.dot(q, tl.trans(k))
        sc = tl.where(member, sc * scale, -1.0e30)
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        alpha = tl.exp2((m_i - m_new) * 1.4426950408889634)
        p = tl.where(member, tl.exp2((sc * 1.4426950408889634 - m_new[:, None] * 1.4426950408889634)), 0.0)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(v_ptr + tok[:, None] * sv + d[None, :], mask=ld, other=0.0)
        acc = tl.dot(p.to(tl.bfloat16), v, acc)
        m_i = m_new
    acc = acc / l_i[:, None]
    tl.store(o_ptr + (row0 + rowof)[:, None] * (H * D) + h[:, None] * D + d[None, :], acc.to(tl.bfloat16), mask=rv[:, None])


def _workspace(dev, ntiles: int, nblk: int, ss: int):
    """工作区（只增不减）：[um：ntiles × ss 个 int64][d0 | d1：各 ntiles × nblk 个 int32][ub：ntiles × ss][ti：ntiles × 4][cnt：ntiles]。"""
    n32 = ntiles * (2 * nblk + ss + 5)
    need = ntiles * ss * 2 + n32
    ent = _WS.get(dev)
    if ent is None or ent.numel() < need:
        if need * 4 > WS_LIMIT_BYTES:
            return None
        try:
            ent = torch.empty(need, dtype=torch.int32, device=dev)
        except torch.cuda.OutOfMemoryError:
            logger.warning("稀疏注意力 prefill 的工作区分不出来（%d 个 int32），走原路径", need)
            return None
        _WS[dev] = ent
    o = ntiles * ss * 2
    um = ent[:o].view(torch.int64)
    d0 = ent[o:o + ntiles * nblk]
    o += ntiles * nblk
    d1 = ent[o:o + ntiles * nblk]
    o += ntiles * nblk
    ub = ent[o:o + ntiles * ss]
    o += ntiles * ss
    return um, d0, d1, ub, ent[o:o + ntiles * 4], ent[o + ntiles * 4:o + ntiles * 5]


_WARMED = set()  # 预热过的显卡号


def hc_sparse_prefill_warmup():
    """在后端初始化时把两个内核编好（服务里下标表宽 2051、cu_seqlens 是 int64 的那一份；只编译，不启动）。
    每个进程每张卡做一次；编不出来只记一条告警，留给第一次调用时再编。"""
    if not HC_SPARSE_PREFILL_ENABLED:
        return
    try:
        dev = torch.cuda.current_device()
        if dev in _WARMED:
            return
        top = 2051
        ss = R * (top // 4 + 1)
        D = 256
        _tile_prep.warmup(torch.int32, top, torch.int64, torch.int64, 2, 16, torch.int32, torch.int32, torch.int32, ss,
                          torch.int64, torch.int32, torch.int32,
                          CH=CH, R=R, TP=_next_pow2(top), TOP=top, DEDUPE=True, num_warps=16, grid=(1,))
        _tile_attn.warmup(torch.bfloat16, torch.bfloat16, torch.bfloat16, torch.int32, ss, torch.int64, torch.int32, torch.int32,
                          torch.bfloat16, 1.0 / 16, 4 * D, D, D, D,
                          H=4, BU=BU, D=D, R=R, MP=_next_pow2(R * 4), num_warps=4, num_stages=1, grid=(1,))
        _WARMED.add(dev)
    except Exception as e:  # noqa: BLE001
        logger.warning("稀疏注意力 prefill 内核预热没做成（%s），第一次用到时再编", e)


def hc_sparse_prefill(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, indices: torch.Tensor,
                      cu_seqlens_q: torch.Tensor, cu_seqlens_k: torch.Tensor, extend_lens: Sequence[int],
                      sequence_lens: Sequence[int], scale: float) -> Optional[torch.Tensor]:
    """q [行数, 每卡 q 头数, 256] bf16，k / v [总上下文, 1, 256] bf16，indices [行数, 2051] int32（请求内的 token 号，-1 补位），
    cu_seqlens_q / cu_seqlens_k（int32 或 int64 都行）在显卡上，extend_lens / sequence_lens 是同样内容的 CPU 侧整数（这里不做主机同步）。
    返回 [行数, 头数, 256] bf16（连续）；不适用时返回 None。"""
    if not HC_SPARSE_PREFILL_ENABLED:
        return None
    rows, H, D = q.shape
    nreq = len(sequence_lens)
    top = indices.shape[1]
    if (H < 1 or D != 256 or scale != 1.0 / 16 or q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16
            or v.dtype != torch.bfloat16 or indices.dtype != torch.int32 or k.shape[1] != 1 or v.shape[1] != 1
            or k.shape[2] != D or v.shape[2] != D or top < 1 or top % 4 != 3 or nreq < 1 or nreq > 64
            or len(extend_lens) != nreq or rows != sum(extend_lens) or indices.shape[0] != rows
            or indices.stride(1) != 1 or q.stride(2) != 1 or k.stride(2) != 1 or v.stride(2) != 1
            # 不是 16 字节对齐的指针会被 Triton 当成另一份内核现编（服务里这三样都是整张新分配的张量，一定对齐）
            or indices.data_ptr() % 16 or cu_seqlens_q.data_ptr() % 16 or cu_seqlens_k.data_ptr() % 16):
        return None
    longest = max(sequence_lens)
    if rows < MIN_ROWS and not (rows >= MIN_ROWS // 2 and longest >= MIN_SEQ):
        return None
    ss = R * (top // 4 + 1)  # 一块的并集最多这么多项（见文件头的构造）
    ntiles = sum((l + R - 1) // R for l in extend_lens)
    nblk = (longest + 63) // 64 * 16  # 块数向上取到 16 的整数倍：只有一份编译，工作区各段的起点也都对齐（多出来的块成员字是 0）
    ws = _workspace(q.device, ntiles, nblk, ss)
    if ws is None:
        return None
    um, d0, d1, ub, ti, cnt = ws
    _tile_prep[(ntiles,)](indices, indices.stride(0), cu_seqlens_q, cu_seqlens_k, nreq, nblk,
                          d0, d1, ub, ss, um, cnt, ti, CH=CH, R=R, TP=_next_pow2(top), TOP=top, DEDUPE=True, num_warps=16)
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    kv = k.view(-1, D)
    vv = v.view(-1, D)
    _tile_attn[(ntiles,)](q, kv, vv, ub, ss, um, ti, cnt, out, scale, q.stride(0), q.stride(1), kv.stride(0), vv.stride(0),
                          H=H, BU=BU, D=D, R=R, MP=_next_pow2(R * H), num_warps=4, num_stages=1)
    return out
