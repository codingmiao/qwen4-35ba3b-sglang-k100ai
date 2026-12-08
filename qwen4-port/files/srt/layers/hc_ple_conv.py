# -*- coding: utf-8 -*-
"""PLE 短卷积的 prefill（extend）内核（移植包加的，gfx928 用）。

镜像的路径（qwen4_exp.py 的 Qwen4ExpPLELayer._short_conv，非解码那一段）对每个 8192 token 的块是：
  取出各条请求的状态 → 建一个补齐的 [条数, 8192, 8192] 零张量 → 把输入 scatter 进去 → 转置后和状态 cat 成
  [条数, 8192, 8201] → MIOpen 的深度卷积 → 转置 → contiguous → 按行取回 → silu → 加残差 → where。
  一个块里光 cat（转置视图）14.3 ms、转置拷贝 8.4 ms，卷积本身 1.6 ms，后面的 silu / 加 / where 约 1.7 ms，
  一共约 26 ms，占一个块的 2.8%——搬数据的比算数据的多十几倍。

这里换成一个内核：每个程序负责一行（一个 token）的一段通道，输入直接按行读（x 是 [行, 8192] 行主序），
卷积的 4 个抽头是同一条请求里往前数 9 / 6 / 3 / 0 个 token；不足 9 个 token 的抽头去这条请求的状态里取
（状态 [槽位, 8192, 9]，原路径先把它转成 bf16 再卷，这里一样），乘上权重、fp32 累加、silu、加残差、
无效行置 0，直接写进输出那一行。单卡微基准：一个块 27.9 → 1.9 ms。
状态回写（每条请求取「长度」处往前的 9 列；带 track 快照的再写一份到快照槽）用一个小内核先采集到一个
临时张量，再照原路径那样 index_put 进去。

要求行的排法是「第 i 条请求的第 t 个 token 在第 sum(len[:i]) + t 行」（extend 的排法；一条请求占满一块时
req_indices / token_offsets 也是这么算的），每行按 req_indices / token_offsets 找到自己那条请求。
target-verify 的路径、行的排法不是这样、形状 / dtype 不满足时返回 None，调用方走原路径。
解码走镜像自带的融合内核，不经过这里。

和原路径逐位相同（见 tests/hc_ple_conv_test.py）：抽头按 k = 0..3 的顺序 fp32 累加，和 MIOpen 这里的结果一样；
舍入边界照原路径——卷积结果先舍到 bf16 再做 silu（少了这一步会有 9.6% 的元素差 1~2 个末位），
silu、加残差各是一次 bf16 舍入；状态回写的值和原路径的 gather 一样。
写这个内核踩过的两个坑：抽头的列号是 t + DIL * k（减 SLEN 的是 token 下标，别减两次，否则读到约 2 倍行数、
VMFault）；带快照时旧状态要从这条请求的工作槽读，快照槽只是目的地。
SGLANG_HC_PLE_CONV=0 关掉（只作 A/B）。只在 hcu 上开。
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from sglang.srt.utils.common import get_bool_env_var, is_hcu

HC_PLE_CONV_ENABLED = is_hcu() and get_bool_env_var("SGLANG_HC_PLE_CONV", "true")
BLOCK_C = 2048  # 每个程序的通道数
NUM_WARPS = 8  # 单卡微基准：8192 行 1.97 ms、5000 行 1.25 ms（4 个 warp 2.19 / 1.35；16 个 1.89 / 1.19，差别不大，取 8）


@triton.jit
def _ple_short_conv_kernel(
    x_ptr,
    w_ptr,
    state_ptr,
    res_ptr,
    out_ptr,
    req_ptr,
    off_ptr,
    len_ptr,
    slot_ptr,
    C,
    HAS_RES: tl.constexpr,
    KTAPS: tl.constexpr,
    DIL: tl.constexpr,
    SLEN: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    req = tl.load(req_ptr + row).to(tl.int32)
    t = tl.load(off_ptr + row).to(tl.int32)
    seq_len = tl.load(len_ptr + req).to(tl.int32)
    slot = tl.load(slot_ptr + req)
    x_base = x_ptr + row.to(tl.int64) * C + c
    state_base = state_ptr + slot * (C * SLEN) + c * SLEN

    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for k in tl.static_range(KTAPS):
        # 输出第 t 个 token 用的是这条请求（状态 9 列 + 本块 token）拼起来以后第 t + DIL * k 列：
        # 列号不到 SLEN 的在状态里，其余的是本块第 j - SLEN 个 token，也就是这一行往前 SLEN - DIL * k 行；
        # 行号不到这条请求开头的抽头被掩码盖住，不会读到上一条请求
        j = t + DIL * k
        w = tl.load(w_ptr + c * KTAPS + k).to(tl.float32)
        in_state = j < SLEN
        st = tl.load(state_base + tl.minimum(j, SLEN - 1), mask=in_state, other=0.0)
        st = st.to(x_ptr.dtype.element_ty).to(tl.float32)  # 原路径先把状态转成 bf16
        # 行号按 t 算 clamp，所以只有「这条请求里往前数」的行被读到，不会越过这条请求的开头
        xv = tl.load(x_base + (DIL * k - SLEN) * C, mask=(j >= SLEN), other=0.0)
        acc += tl.where(in_state, st, xv.to(tl.float32)) * w

    # 舍入边界照原路径：卷积结果 → bf16，silu → bf16，加残差 → bf16
    acc = acc.to(x_ptr.dtype.element_ty).to(tl.float32)
    y = acc * tl.sigmoid(acc)
    y = y.to(x_ptr.dtype.element_ty)
    if HAS_RES:
        y = y + tl.load(res_ptr + row.to(tl.int64) * C + c)
    y = tl.where(t < seq_len, y, y * 0)
    tl.store(out_ptr + row.to(tl.int64) * C + c, y)


@triton.jit
def _ple_state_gather_kernel(
    x_ptr,
    state_ptr,
    out_ptr,
    src_slot_ptr,
    off_ptr,
    start_ptr,
    NSEQ,
    C,
    KTAPS: tl.constexpr,
    DIL: tl.constexpr,
    SLEN: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    n = tl.program_id(0)
    seq = tl.where(n < NSEQ, n, n - NSEQ)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    m = tl.arange(0, BLOCK_S)
    # 旧状态一律从这条请求的工作槽里读（快照那条也是，原路径是从 conv_input 里取的，不是从快照槽里）
    src = tl.load(src_slot_ptr + seq)
    off = tl.load(off_ptr + n).to(tl.int32)
    start = tl.load(start_ptr + seq).to(tl.int32)
    j = off + m[None, :]  # [1, BLOCK_S]
    keep = m[None, :] < SLEN
    in_state = keep & (j < SLEN)
    st = tl.load(
        state_ptr + src * (C * SLEN) + c[:, None] * SLEN + tl.minimum(j, SLEN - 1),
        mask=in_state,
        other=0.0,
    )
    xv = tl.load(
        x_ptr + tl.maximum(start + j - SLEN, 0).to(tl.int64) * C + c[:, None],
        mask=keep & (j >= SLEN),
        other=0.0,
    )
    v = tl.where(j < SLEN, st.to(x_ptr.dtype.element_ty), xv)
    tl.store(
        out_ptr + n.to(tl.int64) * (C * SLEN) + c[:, None] * SLEN + m[None, :],
        v.to(out_ptr.dtype.element_ty),
        mask=keep,
    )


def can_fuse_ple_short_conv(
    x: torch.Tensor,
    residual: Optional[torch.Tensor],
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    state_len: int,
    dilation: int,
) -> bool:
    """形状、dtype、排法这些不用看 batch 就能判断的条件。"""

    if not HC_PLE_CONV_ENABLED:
        return False
    if x.dim() != 2 or not x.is_cuda or not x.is_contiguous():
        return False
    if x.dtype not in (torch.bfloat16, torch.float16) or x.shape[0] == 0:
        return False
    channels = x.shape[1]
    if channels % BLOCK_C != 0 or channels % 64 != 0:
        return False
    # nn.Conv1d(groups=C) 的权重是 [C, 1, 抽头数]
    if weight.dim() != 3 or not weight.is_contiguous():
        return False
    if weight.shape[0] != channels or weight.shape[1] != 1:
        return False
    if weight.dtype != x.dtype:
        return False
    taps = weight.shape[2]
    if taps < 1 or state_len != (taps - 1) * dilation or state_len < 1:
        return False
    if dilation < 1:
        return False
    if conv_state.dim() != 3 or not conv_state.is_contiguous():
        return False
    if conv_state.shape[1:] != (channels, state_len) or not conv_state.is_cuda:
        return False
    if residual is not None and (
        residual.dtype != x.dtype
        or residual.shape != x.shape
        or not residual.is_contiguous()
    ):
        return False
    return True


def hc_ple_short_conv(
    x: torch.Tensor,
    residual: Optional[torch.Tensor],
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    lengths: torch.Tensor,
    req_indices: torch.Tensor,
    token_offsets: torch.Tensor,
    state_indices: torch.Tensor,
    track: Optional[Tuple[torch.Tensor, torch.Tensor]],
    state_len: int,
    dilation: int,
) -> Optional[torch.Tensor]:
    """返回 silu(conv(x)) + residual（无效行为 0），形状同 x；同时把状态写回 conv_state。

    track 是 qwen4_exp._ple_track_targets 的返回值（快照槽位、采集偏移），None 表示没有快照要写。
    不满足条件时返回 None（调用方走原路径，这时 conv_state 没有被改动）。
    """

    if not can_fuse_ple_short_conv(x, residual, weight, conv_state, state_len, dilation):
        return None
    rows, channels = x.shape
    nseq = lengths.shape[0]
    tensors = (lengths, req_indices, token_offsets, state_indices)
    if track is not None:
        tensors = tensors + track
    if nseq < 1 or req_indices.shape[0] != rows:
        return None
    for t in tensors:
        if not t.is_cuda or t.dim() != 1 or not t.is_contiguous():
            return None
    if any(t.dtype != torch.int64 for t in (lengths, req_indices, token_offsets)):
        return None

    taps = weight.shape[2]
    out = torch.empty_like(x)
    _ple_short_conv_kernel[(rows, channels // BLOCK_C)](
        x,
        weight,
        conv_state,
        residual if residual is not None else x,
        out,
        req_indices,
        token_offsets,
        lengths,
        state_indices,
        channels,
        HAS_RES=residual is not None,
        KTAPS=taps,
        DIL=dilation,
        SLEN=state_len,
        BLOCK_C=BLOCK_C,
        num_warps=NUM_WARPS,
    )

    # 状态回写：先把要写的值采集到临时张量（这时 conv_state 还没被改），再按原路径的方式写进去
    starts = torch.cumsum(lengths, dim=0) - lengths
    offs = lengths
    dst_slots = state_indices
    nslot = nseq
    if track is not None:
        offs = torch.cat([offs, track[1]])
        dst_slots = torch.cat([dst_slots, track[0]])
        nslot = nslot + track[0].shape[0]
    starts32 = starts.to(torch.int32)
    offs32 = offs.to(torch.int32)
    src_slots = state_indices.to(torch.int64)
    dst_slots = dst_slots.to(torch.int64)
    scratch = torch.empty(
        (nslot, channels, state_len),
        dtype=conv_state.dtype,
        device=x.device,
    )
    _ple_state_gather_kernel[(nslot, channels // BLOCK_C)](
        x,
        conv_state,
        scratch,
        src_slots,
        offs32,
        starts32,
        nseq,
        channels,
        KTAPS=taps,
        DIL=dilation,
        SLEN=state_len,
        BLOCK_C=BLOCK_C,
        BLOCK_S=triton.next_power_of_2(state_len),
        num_warps=4,
    )
    conv_state[state_indices] = scratch[:nseq]
    if track is not None:
        conv_state[track[0]] = scratch[nseq:nslot]
    return out
