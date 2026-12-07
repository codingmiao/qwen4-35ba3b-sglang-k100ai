"""Fused HC low-rank mix for decode-size batches.

`GatedResidual._mix_compute` lowers to a five-kernel chain per call
(down GEMV + splitK reduce, silu, up GEMV, sigmoid-mul-mean); at bs=1
speculative decode that chain runs ~100 times per iteration on the GPU
critical path between allreduces, and at these sizes every kernel is
latency-bound, so the win comes from kernel count, not bandwidth.

The image's original implementation is one persistent kernel that
accumulates the down projection with device-scope fp32 atomics behind a
software grid barrier.  The summation order depends on CTA scheduling, so
the result is not reproducible: on K100_AI (gfx928) greedy decode of the
same prompt drifts apart after a few tokens (Qwen4-35B-A3B, 80 mix calls
per decode step).  This port replaces it with two plain kernels that
compute the same thing in a fixed order:

* kernel 1 ``_down_splitk_kernel`` — ``x @ W_down^T`` as a fixed split-K:
  ``G`` groups each own ``K / G`` k-chunks, sum them in order and write
  their fp32 partial to ``part[g, m, n]``.  No atomics, no barrier.
* kernel 2 ``_up_gate_kernel`` — sums the ``G`` partials in fixed order,
  ``t = silu(sum / hc)``, one ``tl.dot`` covering all hc groups, then
  ``out_j = mean_g(sigmoid(t @ W_up[g,j]^T) * x[g,j])``.

Both kernels are safe to capture in a CUDA graph, and unlike a
grid-barrier kernel they stay correct when another process shares the
card (a persistent grid that is not fully resident would spin forever).
``SGLANG_HC_MIX_ATOMIC=1`` selects the original atomic kernel (kept for
A/B only); ``SGLANG_HC_MIX_FUSED=0`` disables the fused path altogether.

The default (v2) is three kernels, same fixed order, measured at
28 us per call on K100_AI versus 68 us for the two-kernel v1 (the
``_down_splitk_kernel`` + ``_up_gate_kernel`` pair above, kept for A/B):

* ``_down_v2_kernel`` — the same split-K with 32 groups of 16 columns and
  2 warps (512 small CTAs instead of 128 big ones).
* ``_reduce_v2_kernel`` — one CTA per row sums the 32 partials in order
  and writes ``t = silu(sum / hc)``.
* ``_up_tail_kernel`` — gate GEMV + sigmoid + weighted mean, 8 columns per
  CTA, reading ``t`` instead of the fp32 partials.

``SGLANG_HC_MIX_V1=1`` selects the two-kernel version (A/B only).

Row counts beyond ``_FUSED_MIX_MAX_ROWS`` (prefill) keep the
torch.compile path, which uses proper GEMM kernels.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

# Rows > this use the torch.compile path.  0 disables the fused path.
_FUSED_MIX_MAX_ROWS = 16 if os.environ.get("SGLANG_HC_MIX_FUSED", "1") != "0" else 0

# Fixed split-K layout, tuned inside a CUDA graph on K100_AI for
# hc=4, hs=2048 (K=8192), lowrank=256:
#   G=16, BLOCK_J=8, BLOCK_R=256, 4 warps: 71 us (1 row) / 76 us (16 rows)
#   the atomic persistent kernel:                  80 us / 91 us
#   G=16, BLOCK_J=32, BLOCK_R=64, 8 warps:         80 us / 97 us
# These only need to fit the problem: G divides K / BLOCK_K, BLOCK_R
# fits in lowrank, BLOCK_J divides hs.
_K_GROUPS = 16
_BLOCK_J = 8
_ROWS_PAD = 16

# v2 layout, same card and shape, timed in a CUDA graph in a fresh process:
#   down: G=32, BLOCK_N=16, BLOCK_K=256, 2 warps   12.9 us   (G=64/BK=128/1 warp: 11.2)
#   reduce: BLOCK_R=256, 4 warps                    3.3 us
#   tail: BLOCK_J=8, 4 warps                       10.8 us
#   all three back to back                         28.2 us (1 row) / 30.2 (4) / 35.6 (16)
#   v1 two-kernel path                             67.4 / 70.0 / 72.5
# A process gets ~3x slower in every kernel after roughly 22-30 CUDA graph
# creations, so never time a config that was captured late in a long run.
_V2_GROUPS = 32
_V2_BLOCK_N = 16
_V2_BLOCK_K = 256


@triton.jit
def _down_splitk_kernel(
    x_ptr,
    w_down_ptr,
    part_ptr,
    K,
    LOWRANK,
    num_rows,
    G: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    g = pid % G
    nb = pid // G
    offs_m = tl.arange(0, ROWS)
    offs_k = tl.arange(0, BLOCK_K)
    offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < num_rows
    k_chunks = tl.cdiv(K, BLOCK_K)
    cpg = k_chunks // G
    acc = tl.zeros((ROWS, BLOCK_N), dtype=tl.float32)
    # Each group owns a fixed, disjoint range of k-chunks and sums them
    # in increasing order, so partial g is bit-identical on every replay.
    for c in range(g * cpg, (g + 1) * cpg):
        k = c * BLOCK_K + offs_k
        xt = tl.load(
            x_ptr + offs_m[:, None] * K + k[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        w = tl.load(w_down_ptr + offs_n[:, None] * K + k[None, :])
        acc = tl.dot(xt, tl.trans(w), acc)
    # part[g, m, n]; rows >= num_rows are zeros (x was loaded masked)
    tl.store(
        part_ptr + g * ROWS * LOWRANK + offs_m[:, None] * LOWRANK + offs_n[None, :],
        acc,
    )


@triton.jit
def _up_gate_kernel(
    x_ptr,
    w_up_ptr,
    part_ptr,
    out_ptr,
    LOWRANK,
    HS,
    num_rows,
    inv_hc,
    G: tl.constexpr,
    HC: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    jb = tl.program_id(0)
    offs_m = tl.arange(0, ROWS)
    mask_m = offs_m < num_rows
    offs_j = jb * BLOCK_J + tl.arange(0, BLOCK_J)
    offs_r = tl.arange(0, BLOCK_R)
    offs_g = tl.arange(0, HC)
    gj_flat = tl.reshape(offs_g[:, None] * HS + offs_j[None, :], (HC * BLOCK_J,))
    acc = tl.zeros((ROWS, HC * BLOCK_J), dtype=tl.float32)
    for r0 in range(0, LOWRANK, BLOCK_R):
        r = r0 + offs_r
        mask_r = r < LOWRANK
        # Fixed-order sum over the G partials (g = 0, 1, ..., G-1).
        a = tl.load(part_ptr + offs_m[:, None] * LOWRANK + r[None, :])
        for g in range(1, G):
            a += tl.load(
                part_ptr + g * ROWS * LOWRANK + offs_m[:, None] * LOWRANK + r[None, :]
            )
        a = a * inv_hc
        t = (a * tl.sigmoid(a)).to(x_ptr.dtype.element_ty)
        w = tl.load(
            w_up_ptr + gj_flat[:, None] * LOWRANK + r[None, :],
            mask=mask_r[None, :],
            other=0.0,
        )
        acc = tl.dot(t, tl.trans(w), acc)
    gate = tl.sigmoid(tl.reshape(acc, (ROWS, HC, BLOCK_J)))
    xg = tl.load(
        x_ptr
        + offs_m[:, None, None] * (HC * HS)
        + offs_g[None, :, None] * HS
        + offs_j[None, None, :],
        mask=mask_m[:, None, None],
        other=0.0,
    ).to(tl.float32)
    out = tl.sum(gate * xg, axis=1) * inv_hc
    tl.store(
        out_ptr + offs_m[:, None] * HS + offs_j[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=mask_m[:, None],
    )


# ---------------------------------------------------------------------------
# The image's original kernel.  Not deterministic (device-scope atomics +
# software grid barrier); kept only for A/B via SGLANG_HC_MIX_ATOMIC=1.
# ---------------------------------------------------------------------------


@triton.jit
def _grid_barrier(counter_ptr, num_ctas):
    tl.atomic_add(counter_ptr, 1, sem="acq_rel", scope="gpu")
    while tl.atomic_add(counter_ptr, 0, sem="acq_rel", scope="gpu") < num_ctas:
        pass


@triton.jit
def _hc_mix_persistent_kernel(
    x_ptr,
    w_down_ptr,
    w_up_ptr,
    t_raw_ptr,
    out_ptr,
    counters_ptr,
    K,
    LOWRANK,
    HS,
    num_rows,
    num_ctas,
    inv_hc,
    ROWS: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, ROWS)
    mask_m = offs_m < num_rows

    zero_span = ROWS * LOWRANK
    offs_z = tl.arange(0, 256)
    for z0 in range(pid * 256, zero_span, num_ctas * 256):
        idx = z0 + offs_z
        tl.store(t_raw_ptr + idx, 0.0, mask=idx < zero_span)
    _grid_barrier(counters_ptr + 0, num_ctas)

    offs_k = tl.arange(0, BLOCK_K)
    offs_n = tl.arange(0, BLOCK_N)
    n_blocks = tl.cdiv(LOWRANK, BLOCK_N)
    k_chunks = tl.cdiv(K, BLOCK_K)
    for tile in range(pid, n_blocks * k_chunks, num_ctas):
        nb = tile % n_blocks
        kc = tile // n_blocks
        n = nb * BLOCK_N + offs_n
        k = kc * BLOCK_K + offs_k
        mask_n = n < LOWRANK
        xt = tl.load(
            x_ptr + offs_m[:, None] * K + k[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        w = tl.load(
            w_down_ptr + n[:, None] * K + k[None, :],
            mask=mask_n[:, None],
            other=0.0,
        )
        acc = tl.dot(xt, tl.trans(w))
        tl.atomic_add(
            t_raw_ptr + offs_m[:, None] * LOWRANK + n[None, :],
            acc,
            mask=mask_n[None, :],
            sem="relaxed",
            scope="gpu",
        )
    _grid_barrier(counters_ptr + 1, num_ctas)

    offs_j = tl.arange(0, BLOCK_J)
    offs_r = tl.arange(0, BLOCK_R)
    offs_g = tl.arange(0, HC)
    j_blocks = tl.cdiv(HS, BLOCK_J)
    for jb in range(pid, j_blocks, num_ctas):
        j = jb * BLOCK_J + offs_j
        mask_j = j < HS
        gj = offs_g[:, None] * HS + j[None, :]
        gj_flat = tl.reshape(gj, (HC * BLOCK_J,))
        mask_gj = tl.reshape(
            tl.broadcast_to(mask_j[None, :], (HC, BLOCK_J)), (HC * BLOCK_J,)
        )
        acc = tl.zeros((ROWS, HC * BLOCK_J), dtype=tl.float32)
        for r0 in range(0, LOWRANK, BLOCK_R):
            r = r0 + offs_r
            mask_r = r < LOWRANK
            a = tl.load(
                t_raw_ptr + offs_m[:, None] * LOWRANK + r[None, :],
                mask=mask_r[None, :],
                other=0.0,
            )
            a = a * inv_hc
            t = (a * tl.sigmoid(a)).to(x_ptr.dtype.element_ty)
            w = tl.load(
                w_up_ptr + gj_flat[:, None] * LOWRANK + r[None, :],
                mask=mask_gj[:, None] & mask_r[None, :],
                other=0.0,
            )
            acc = tl.dot(t, tl.trans(w), acc)
        gate = tl.sigmoid(tl.reshape(acc, (ROWS, HC, BLOCK_J)))
        xg = tl.load(
            x_ptr
            + offs_m[:, None, None] * (HC * HS)
            + offs_g[None, :, None] * HS
            + j[None, None, :],
            mask=mask_m[:, None, None] & mask_j[None, None, :],
            other=0.0,
        ).to(tl.float32)
        out = tl.sum(gate * xg, axis=1) * inv_hc
        tl.store(
            out_ptr + offs_m[:, None] * HS + j[None, :],
            out.to(out_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_j[None, :],
        )

    ticket = tl.atomic_add(counters_ptr + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == num_ctas - 1:
        tl.store(counters_ptr + 0, 0)
        tl.store(counters_ptr + 1, 0)
        tl.store(counters_ptr + 2, 0)


@triton.jit
def _down_v2_kernel(
    x_ptr,
    w_down_ptr,
    part_ptr,
    K,
    LOWRANK,
    num_rows,
    G: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    g = pid % G
    nb = pid // G
    offs_m = tl.arange(0, ROWS)
    offs_k = tl.arange(0, BLOCK_K)
    offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < num_rows
    cpg = tl.cdiv(K, BLOCK_K) // G
    acc = tl.zeros((ROWS, BLOCK_N), dtype=tl.float32)
    for c in range(g * cpg, (g + 1) * cpg):
        k = c * BLOCK_K + offs_k
        xt = tl.load(
            x_ptr + offs_m[:, None] * K + k[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        w = tl.load(w_down_ptr + offs_n[:, None] * K + k[None, :])
        acc = tl.dot(xt, tl.trans(w), acc)
    tl.store(
        part_ptr + g * ROWS * LOWRANK + offs_m[:, None] * LOWRANK + offs_n[None, :],
        acc,
    )


@triton.jit
def _reduce_v2_kernel(
    part_ptr,
    t_ptr,
    LOWRANK,
    inv_hc,
    G: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    rb = tl.program_id(0)
    mr = tl.program_id(1)
    offs_r = rb * BLOCK_R + tl.arange(0, BLOCK_R)
    a = tl.zeros((BLOCK_R,), dtype=tl.float32)
    for g in range(G):
        a += tl.load(part_ptr + g * ROWS * LOWRANK + mr * LOWRANK + offs_r)
    a = a * inv_hc
    t = a * tl.sigmoid(a)
    tl.store(t_ptr + mr * LOWRANK + offs_r, t.to(t_ptr.dtype.element_ty))


@triton.jit
def _up_tail_kernel(
    x_ptr,
    w_up_ptr,
    t_ptr,
    out_ptr,
    LOWRANK,
    HS,
    num_rows,
    inv_hc,
    HC: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    jb = tl.program_id(0)
    offs_m = tl.arange(0, ROWS)
    mask_m = offs_m < num_rows
    offs_j = jb * BLOCK_J + tl.arange(0, BLOCK_J)
    offs_r = tl.arange(0, BLOCK_R)
    offs_g = tl.arange(0, HC)
    gj_flat = tl.reshape(offs_g[:, None] * HS + offs_j[None, :], (HC * BLOCK_J,))
    # rows >= num_rows are exact zeros all the way through (down loads x
    # masked), so they never contribute to anything that is stored.
    t = tl.load(t_ptr + offs_m[:, None] * LOWRANK + offs_r[None, :])
    w = tl.load(w_up_ptr + gj_flat[:, None] * LOWRANK + offs_r[None, :])
    acc = tl.dot(t, tl.trans(w))
    gate = tl.sigmoid(tl.reshape(acc, (ROWS, HC, BLOCK_J)))
    xg = tl.load(
        x_ptr + offs_m[:, None, None] * (HC * HS) + offs_g[None, :, None] * HS + offs_j[None, None, :],
        mask=mask_m[:, None, None],
        other=0.0,
    ).to(tl.float32)
    out = tl.sum(gate * xg, axis=1) * inv_hc
    tl.store(
        out_ptr + offs_m[:, None] * HS + offs_j[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=mask_m[:, None],
    )


_counters_cache = {}


def _get_counters(device: torch.device) -> torch.Tensor:
    buf = _counters_cache.get(device)
    if buf is None:
        buf = torch.zeros(3, dtype=torch.int32, device=device)
        _counters_cache[device] = buf
    return buf


_ATOMIC = os.environ.get("SGLANG_HC_MIX_ATOMIC", "0") == "1"
# 1 = the two-kernel v1 path instead of v2 (A/B only)
_MIX_V1 = os.environ.get("SGLANG_HC_MIX_V1", "0") == "1"


def fused_hc_mix_supported(
    hyper_input_normed: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor
) -> bool:
    if _FUSED_MIX_MAX_ROWS <= 0:
        return False
    k = hyper_input_normed.shape[-1] if hyper_input_normed.dim() == 2 else 0
    lowrank = w_down.shape[0]
    if not _ATOMIC:
        if lowrank % 256 != 0:
            return False
        # Which fixed split-K layout fits.  v2 needs 32 x 256 | k and the
        # 256-wide reduce / tail (lowrank 256, the only shape measured);
        # v1 needs 16 x 256 | k.
        v2 = k % (_V2_GROUPS * _V2_BLOCK_K) == 0 and lowrank == 256
        v1 = k % (_K_GROUPS * 256) == 0
        if _MIX_V1 and not v1:
            return False
        if not (v1 or v2):
            return False
    return (
        hyper_input_normed.is_cuda
        and hyper_input_normed.dtype in (torch.bfloat16, torch.float16)
        and w_down.dtype == hyper_input_normed.dtype
        and w_up.dtype == hyper_input_normed.dtype
        and hyper_input_normed.shape[0] <= _FUSED_MIX_MAX_ROWS
        and hyper_input_normed.dim() == 2
        and hyper_input_normed.shape[1] % 2048 == 0
        and hyper_input_normed.is_contiguous()
        and w_down.is_contiguous()
        and w_up.is_contiguous()
    )


def fused_hc_mix(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
) -> torch.Tensor:
    rows, k = hyper_input_normed.shape
    lowrank = w_down.shape[0]
    rows_pad = 16
    device = hyper_input_normed.device
    out = torch.empty(
        (rows, hs), dtype=hyper_input_normed.dtype, device=device
    )
    if rows == 0:
        return out
    if _ATOMIC:
        num_ctas = torch.cuda.get_device_properties(device).multi_processor_count
        t_raw = torch.empty((rows_pad, lowrank), dtype=torch.float32, device=device)
        _hc_mix_persistent_kernel[(num_ctas,)](
            hyper_input_normed,
            w_down,
            w_up,
            t_raw,
            out,
            _get_counters(device),
            k,
            lowrank,
            hs,
            rows,
            num_ctas,
            1.0 / hc,
            ROWS=rows_pad,
            HC=hc,
            BLOCK_N=32,
            BLOCK_K=256,
            BLOCK_J=32,
            BLOCK_R=64,
            num_warps=8,
        )
        return out

    if (
        not _MIX_V1
        and k % (_V2_GROUPS * _V2_BLOCK_K) == 0
        and lowrank == 256
    ):
        part = torch.empty(
            (_V2_GROUPS, rows_pad, lowrank), dtype=torch.float32, device=device
        )
        t = torch.empty((rows_pad, lowrank), dtype=hyper_input_normed.dtype, device=device)
        _down_v2_kernel[((lowrank // _V2_BLOCK_N) * _V2_GROUPS,)](
            hyper_input_normed,
            w_down,
            part,
            k,
            lowrank,
            rows,
            G=_V2_GROUPS,
            ROWS=rows_pad,
            BLOCK_N=_V2_BLOCK_N,
            BLOCK_K=_V2_BLOCK_K,
            num_warps=2,
        )
        _reduce_v2_kernel[(lowrank // 256, rows_pad)](
            part,
            t,
            lowrank,
            1.0 / hc,
            G=_V2_GROUPS,
            ROWS=rows_pad,
            BLOCK_R=256,
            num_warps=4,
        )
        _up_tail_kernel[(hs // _BLOCK_J,)](
            hyper_input_normed,
            w_up,
            t,
            out,
            lowrank,
            hs,
            rows,
            1.0 / hc,
            HC=hc,
            ROWS=rows_pad,
            BLOCK_J=_BLOCK_J,
            BLOCK_R=256,
            num_warps=4,
        )
        return out

    part = torch.empty((_K_GROUPS, rows_pad, lowrank), dtype=torch.float32, device=device)
    _down_splitk_kernel[((lowrank // 32) * _K_GROUPS,)](
        hyper_input_normed,
        w_down,
        part,
        k,
        lowrank,
        rows,
        G=_K_GROUPS,
        ROWS=rows_pad,
        BLOCK_N=32,
        BLOCK_K=256,
        num_warps=4,
    )
    _up_gate_kernel[(hs // _BLOCK_J,)](
        hyper_input_normed,
        w_up,
        part,
        out,
        lowrank,
        hs,
        rows,
        1.0 / hc,
        G=_K_GROUPS,
        HC=hc,
        ROWS=rows_pad,
        BLOCK_J=_BLOCK_J,
        BLOCK_R=256,
        num_warps=4,
    )
    return out


# ---------------------------------------------------------------------------
# 归一化 + 门控（decode 行数少时用）。
#
# GatedResidual 每个块两头的固定开销原来是：
#     mix:     grouped_gemma_rmsnorm（JIT）             ~4.7 us
#     combine: hc_combine（JIT，内部先算门控 dot 再相加）  ~10.7 us
# 这张卡上图重放时每个内核至少 5~6 us，所以除了让内核更快，还要减内核数：
#   * ``hc_combine_norm_gate``：combine 相加，同时把"下一个 mix 要做的归一化"和
#     "下一个 combine 要的门控"算掉（每个 (行, 分支) 一个程序）。下一个 mix 认出输入就是
#     这个张量（同一个对象）时直接拿来用，省掉一个内核。
#   * ``hc_norm_gate``：没有前一个 combine 可蹭的时候（第一层、PLE 改过 hidden_states、
#     最后一层的 mixer、对象没对上）用它，一个内核替掉归一化，combine 再用
#     ``hc_combine_gate``。
# 门控的 dot 用写出去的 bf16 归一化结果（和 JIT 内核、纯 torch 的实现一致）。
# 开关：``SGLANG_HC_NORM_GATE=0`` 关掉（走 JIT 的两个内核，只作 A/B）；
#        ``SGLANG_HC_NORM_GATE_ROWS`` 行数上限（默认 32，和 JIT 的 split 路径一样）。
# ---------------------------------------------------------------------------
_NORM_GATE_ENABLED = os.environ.get("SGLANG_HC_NORM_GATE", "1") not in ("0", "false", "False")
_NORM_GATE_MAX_ROWS = int(os.environ.get("SGLANG_HC_NORM_GATE_ROWS", "32"))
_NG_BLOCK_OUT = 512  # hc_combine_gate 每个程序管多少输出


def _is_pow2(n: int) -> bool:
    return n > 0 and n & (n - 1) == 0


def hc_norm_gate_supported(hc: int, hs: int, rows: int) -> bool:
    """这两个内核只管"每个分支各自归一化、权重每个分支一段"的形状（Qwen4：hc=4，hs=2048）。"""
    return (
        _NORM_GATE_ENABLED
        and torch.version.hip is not None
        and _is_pow2(hc)
        and _is_pow2(hs)
        and 0 < rows <= _NORM_GATE_MAX_ROWS
        and (hc * hs) % _NG_BLOCK_OUT == 0
    )


@triton.jit
def _norm_gate_kernel(
    x_ptr,  # [rows, hc * hs]
    w_ptr,  # [hc * hs] 归一化权重（每个分支一段，gemma 式乘 1 + w）
    wg_ptr,  # [hc, hc * hs] 门控权重
    n_ptr,  # [rows, hc * hs] 归一化结果
    a_ptr,  # [rows, hc] fp32：2 * sigmoid(dot / hc)
    eps,
    inv_hc,
    K: tl.constexpr,
    HS: tl.constexpr,
    HC: tl.constexpr,
):
    # 每个 (行, 门控分支 c) 一个程序：整行归一化并写出（同一个行的 HC 个程序写的是同一份，重复但无害），
    # 门控的 dot 是整行对 wg[c]，所以每个程序都要读整行。
    row = tl.program_id(0)
    c = tl.program_id(1)
    g = tl.arange(0, HC)
    offs_h = tl.arange(0, HS)
    offs = g[:, None] * HS + offs_h[None, :]
    x = tl.load(x_ptr + row * K + offs).to(tl.float32)
    sq = tl.sum(x * x, 1) / HS
    w = tl.load(w_ptr + offs).to(tl.float32)
    xn = (x * tl.rsqrt(sq[:, None] + eps) * (1.0 + w)).to(n_ptr.dtype.element_ty)
    tl.store(n_ptr + row * K + offs, xn)
    wg = tl.load(wg_ptr + c * K + offs).to(tl.float32)
    acc = tl.sum(xn.to(tl.float32) * wg)
    tl.store(a_ptr + row * HC + c, 2.0 * tl.sigmoid(acc * inv_hc))


@triton.jit
def _combine_gate_kernel(
    y_ptr,  # [rows, hs] 块输出
    r_ptr,  # [rows, hc * hs] 残差
    a_ptr,  # [rows, hc]
    out_ptr,  # [rows, hc * hs]
    K: tl.constexpr,
    HS: tl.constexpr,
    HC: tl.constexpr,
    BO: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.program_id(1) * BO + tl.arange(0, BO)
    c = offs // HS
    a = tl.load(a_ptr + row * HC + c)
    y = tl.load(y_ptr + row * HS + offs - c * HS).to(tl.float32)
    r = tl.load(r_ptr + row * K + offs).to(tl.float32)
    tl.store(out_ptr + row * K + offs, (r + a * y).to(out_ptr.dtype.element_ty))


@triton.jit
def _combine_norm_gate_kernel(
    y_ptr,  # [rows, hs]
    r_ptr,  # [rows, hc * hs]
    a_ptr,  # [rows, hc] 本块的门控
    w_ptr,  # [hc * hs]
    wg_ptr,  # [hc, hc * hs]
    out_ptr,  # [rows, hc * hs] 残差 + 门控 * 块输出
    n_ptr,  # [rows, hc * hs] out 的归一化结果
    na_ptr,  # [rows, hc] 下一个块的门控
    eps,
    inv_hc,
    K: tl.constexpr,
    HS: tl.constexpr,
    HC: tl.constexpr,
):
    # 每个 (行, 门控分支 c) 一个程序，和 _norm_gate_kernel 一样，只是输入换成"残差 + 门控 * 块输出"。
    # 门控的 dot 是整行对 wg[c]，拆不到分支上，所以同一个行的 HC 个程序各算一遍整行。
    row = tl.program_id(0)
    c = tl.program_id(1)
    g = tl.arange(0, HC)
    offs_h = tl.arange(0, HS)
    offs = g[:, None] * HS + offs_h[None, :]
    a = tl.load(a_ptr + row * HC + g)
    y = tl.load(y_ptr + row * HS + offs_h).to(tl.float32)[None, :]
    r = tl.load(r_ptr + row * K + offs).to(tl.float32)
    o = (r + a[:, None] * y).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * K + offs, o)
    of = o.to(tl.float32)
    sq = tl.sum(of * of, 1) / HS
    w = tl.load(w_ptr + offs).to(tl.float32)
    xn = (of * tl.rsqrt(sq[:, None] + eps) * (1.0 + w)).to(n_ptr.dtype.element_ty)
    tl.store(n_ptr + row * K + offs, xn)
    wg = tl.load(wg_ptr + c * K + offs).to(tl.float32)
    acc = tl.sum(xn.to(tl.float32) * wg)
    tl.store(na_ptr + row * HC + c, 2.0 * tl.sigmoid(acc * inv_hc))


def _ng_ok(t: torch.Tensor) -> bool:
    return t.is_cuda and t.dim() == 2 and t.is_contiguous() and t.dtype in (torch.bfloat16, torch.float16)


def hc_norm_gate(
    x: torch.Tensor, w: torch.Tensor, wg: torch.Tensor, hc: int, hs: int, eps: float
) -> tuple:
    """x 按分支归一化，顺便算出每个分支的门控系数。返回 (归一化结果, 门控 [rows, hc] fp32)。"""
    rows, k = x.shape
    n = torch.empty_like(x)
    a = torch.empty((rows, hc), dtype=torch.float32, device=x.device)
    _norm_gate_kernel[(rows, hc)](
        x, w, wg, n, a, eps, 1.0 / hc, K=k, HS=hs, HC=hc, num_warps=4
    )
    return n, a


def hc_combine_gate(
    y: torch.Tensor, r: torch.Tensor, a: torch.Tensor, hc: int, hs: int
) -> torch.Tensor:
    """残差 + 门控 * 块输出（门控已由 hc_norm_gate 算好）。"""
    rows, k = r.shape
    out = torch.empty_like(r)
    _combine_gate_kernel[(rows, k // _NG_BLOCK_OUT)](
        y, r, a, out, K=k, HS=hs, HC=hc, BO=_NG_BLOCK_OUT, num_warps=4
    )
    return out


def hc_combine_norm_gate(
    y: torch.Tensor,
    r: torch.Tensor,
    a: torch.Tensor,
    w: torch.Tensor,
    wg: torch.Tensor,
    hc: int,
    hs: int,
    eps: float,
) -> tuple:
    """combine，同时算好输出的归一化结果和下一个块的门控。返回 (输出, 归一化结果, 门控)。"""
    rows, k = r.shape
    out = torch.empty_like(r)
    n = torch.empty_like(r)
    na = torch.empty((rows, hc), dtype=torch.float32, device=r.device)
    _combine_norm_gate_kernel[(rows, hc)](
        y, r, a, w, wg, out, n, na, eps, 1.0 / hc, K=k, HS=hs, HC=hc, num_warps=4
    )
    return out, n, na
