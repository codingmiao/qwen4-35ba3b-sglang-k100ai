# -*- coding: utf-8 -*-
"""少行数（解码）MoE 整块融合，gfx928 / HIP 上用。

Qwen4-35B-A3B 的每一层 MoE（`Qwen2MoeSparseMoeBlock`）在解码时行数很少（≤16），原来的走法是：

    路由 GEMM → topk → moe_align（直方图 + 放置）→ up GEMM（补到 2048 行）→ 激活 → down GEMM → 按 topk 求和
    + 共享专家：up GEMM → 激活 → down GEMM → 门控 GEMM → 门控乘 → 相加

一共 16 个内核。这张卡上用 CUDA graph 重放时几乎每个内核都要 4.6~4.8 µs，所以省时间靠的是减内核数。

读权重的规矩（实测，gfx928）：行内连续长度要 **≥ 2KB**。"128 行 × 256B、行距 4KB"这种跨步小块，程序少
（~300 个）时还有 250 GB/s，程序一多就塌：2304 个 130 GB/s、9216 个 40 GB/s、7 万个 10 GB/s；
行内连续 2KB 以上的读法，程序数从几百到几万都是 250~500 GB/s。所以 `_BK`、`_BKL` 别改小。
这里换成 5 个 Triton 内核（没有原子加，求和顺序固定）：

    1. `_logits_kernel`   路由 logits（16 个专家 × 256 一段 K，fp32 部分和）
    2. `_topk_kernel`     每行一个程序：softmax → 取 top-k（并列取序号小的）→ 按需归一；顺带算共享专家的门控 logit
    3. `_up_kernel`       每个（行, 槽位）一个专家：gate / up 两半的 GEMM，16 个输出 × 1024 一段 K
                         槽位 0..topk-1 是路由专家，最后一个槽位是共享专家
    4. `_down_kernel`     每个（行, 槽位, 输出块）：规约 + silu(gate)*up → down GEMM，fp32 写出
    5. `_combine_kernel`  每行：Σ topk 权重 × 路由输出 + sigmoid(门控) × 共享输出 → bf16

和原路径的数值差别：路由 logits 和专家 GEMM 的累加顺序不同（都是 fp32 累加），激活值这里不先舍入到 bf16，
所以结果不是逐位相同。只在下面的条件全满足时才走这条路（见 `small_moe_block_ok`），其它情况走原路径。

开关：`SGLANG_HC_SMALL_MOE=0` 关掉（走原路径，只作 A/B）；`SGLANG_HC_SMALL_MOE_ROWS` 改行数上限（默认 16）。
"""

import os

import torch
import triton
import triton.language as tl

_ENABLED = os.environ.get("SGLANG_HC_SMALL_MOE", "1") not in ("0", "false", "False")
MAX_ROWS = int(os.environ.get("SGLANG_HC_SMALL_MOE_ROWS", "16"))
_BN_ENV = os.environ.get("SGLANG_HC_SMALL_MOE_BN")
if _BN_ENV:
    _BN = int(_BN_ENV)
_BK_ENV = os.environ.get("SGLANG_HC_SMALL_MOE_BK")
if _BK_ENV:
    _BK = int(_BK_ENV)
_BH_ENV = os.environ.get("SGLANG_HC_SMALL_MOE_BH")
if _BH_ENV:
    _BH = int(_BH_ENV)

TOPK = 8
_BE = 16  # 路由 logits 每个程序管多少个专家
_BKL = 256  # 路由 logits 每个程序管多少 K（行内连续 512B）
_BN = 16  # up GEMM 每个程序管多少输出
_BK = 1024  # up GEMM 每个程序管多少 K（行内连续 2KB：这个卡上要 ≥2KB 读带宽才不塌）
_BH = 128  # down GEMM 每个程序管多少输出（w2 一行 256B：128 行 = 32KB 连续）
_BO = 256  # combine 每个程序管多少输出
_NW = 4
_DEBUG = os.environ.get("SGLANG_HC_SMALL_MOE_DEBUG") == "1"


def small_moe_enabled() -> bool:
    return _ENABLED and torch.version.hip is not None


@triton.jit
def _pick_ptr(
    base_ptr,
    shared_ptr,
    is_sh,
    e,
    stride_bytes,
):
    """路由专家 = base + e * stride，共享专家在另一块显存里。按字节用 int64 算地址。

    不要写成 `ptr + 相对偏移`：相对偏移是负数时（共享专家的权重地址更低），这张卡上
    32 位字节偏移会回绕后被当成无符号数，直接 VMFault。
    """
    addr = tl.where(
        is_sh,
        shared_ptr.to(tl.int64, bitcast=True),
        base_ptr.to(tl.int64, bitcast=True) + e.to(tl.int64) * stride_bytes,
    )
    return addr.to(tl.pointer_type(tl.bfloat16), bitcast=True)


@triton.jit
def _logits_kernel(
    x_ptr,
    w_ptr,
    part_ptr,
    E: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    BE: tl.constexpr,
    G: tl.constexpr,
):
    row = tl.program_id(0)
    t = tl.program_id(1)
    g = t % G
    offs_k = g * BK + tl.arange(0, BK)
    offs_e = (t // G) * BE + tl.arange(0, BE)
    w = tl.load(w_ptr + offs_e[:, None] * K + offs_k[None, :]).to(tl.float32)
    x = tl.load(x_ptr + row * K + offs_k).to(tl.float32)
    acc = tl.sum(x[None, :] * w, 1)
    # part: [rows, G, E]
    tl.store(part_ptr + (row * G + g) * E + offs_e, acc)


@triton.jit
def _topk_kernel(
    part_ptr,
    x_ptr,
    g_ptr,
    tw_ptr,
    ti_ptr,
    sg_ptr,
    E: tl.constexpr,
    K: tl.constexpr,
    TOPK: tl.constexpr,
    RENORM: tl.constexpr,
    G: tl.constexpr,
):
    row = tl.program_id(0)
    e = tl.arange(0, E)
    l = tl.sum(
        tl.load(part_ptr + row * E * G + tl.arange(0, G)[:, None] * E + e[None, :]),
        0,
    )
    m = tl.max(l, 0)
    ex = tl.exp(l - m)
    pr = ex / tl.sum(ex, 0)
    s = 0.0
    for k in tl.static_range(TOPK):
        idx = tl.argmax(pr, 0)
        v = tl.max(pr, 0)
        tl.store(tw_ptr + row * TOPK + k, v)
        tl.store(ti_ptr + row * TOPK + k, idx.to(tl.int32))
        s += v
        pr = tl.where(e == idx, -1.0, pr)
    if RENORM:
        kk = tl.arange(0, TOPK)
        v = tl.load(tw_ptr + row * TOPK + kk)
        tl.store(tw_ptr + row * TOPK + kk, v / s)
    offs_k = tl.arange(0, K)
    x = tl.load(x_ptr + row * K + offs_k).to(tl.float32)
    gw = tl.load(g_ptr + offs_k).to(tl.float32)
    tl.store(sg_ptr + row, tl.sum(x * gw, 0))


@triton.jit
def _up_kernel(
    x_ptr,
    w1_ptr,
    ids_ptr,
    w1s_ptr,
    part_ptr,
    HALF: tl.constexpr,
    K: tl.constexpr,
    NS: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    G: tl.constexpr,
):
    s = tl.program_id(0)
    nb = tl.program_id(1)
    t = tl.program_id(2)
    g = t % G
    row = s // NS
    is_sh = (s % NS) == (NS - 1)
    e = tl.load(ids_ptr + tl.where(is_sh, 0, row * (NS - 1) + s % NS))
    base = _pick_ptr(w1_ptr, w1s_ptr, is_sh, e, 2 * HALF * K * 2)
    offs_m = tl.arange(0, 16)
    m0 = offs_m[:, None] == 0
    offs_k = g * BK + tl.arange(0, BK)
    offs_n = (t // G) * BN + tl.arange(0, BN)
    x = tl.load(x_ptr + row * K + offs_k[None, :], mask=m0, other=0.0)
    # 一个程序读 BN 个输出 × BK 一段 K。行内连续长度 = BK × 2 字节，不要小于 2KB：
    # 这张卡上很多程序各读"256B 一段、行距 4KB"的跨步小块时读带宽会塌（见文件头）。
    w = tl.load(base + (nb * HALF + offs_n)[:, None] * K + offs_k[None, :])
    acc = tl.dot(x, tl.trans(w))
    # part: [rows * NS, 2, G, HALF]
    tl.store(
        part_ptr + ((s * 2 + nb) * G + g) * HALF + offs_n[None, :] + offs_m[:, None] * 0,
        acc,
        mask=m0,
    )


@triton.jit
def _down_kernel(
    ids_ptr,
    w2_ptr,
    w2s_ptr,
    part_ptr,
    inter_ptr,
    HALF: tl.constexpr,
    HS: tl.constexpr,
    NS: tl.constexpr,
    BH: tl.constexpr,
    G: tl.constexpr,
):
    s = tl.program_id(0)
    ob = tl.program_id(1)
    row = s // NS
    is_sh = (s % NS) == (NS - 1)
    e = tl.load(ids_ptr + tl.where(is_sh, 0, row * (NS - 1) + s % NS))
    base = _pick_ptr(w2_ptr, w2s_ptr, is_sh, e, HS * HALF * 2)
    r = tl.arange(0, HALF)
    gg = tl.arange(0, G)
    gt = tl.sum(tl.load(part_ptr + ((s * 2 + 0) * G + gg[:, None]) * HALF + r[None, :]), 0)
    up = tl.sum(tl.load(part_ptr + ((s * 2 + 1) * G + gg[:, None]) * HALF + r[None, :]), 0)
    h = (gt * tl.sigmoid(gt) * up).to(tl.bfloat16)
    offs_o = ob * BH + tl.arange(0, BH)
    w = tl.load(base + offs_o[:, None] * HALF + r[None, :])
    hm = tl.broadcast_to(h[None, :], (16, HALF))
    acc = tl.dot(hm, tl.trans(w))
    offs_m = tl.arange(0, 16)
    # inter: [rows * NS, HS]
    tl.store(
        inter_ptr
            + s * HS
            + offs_o[None, :]
            + offs_m[:, None] * 0,
        acc,
        mask=offs_m[:, None] == 0,
    )


@triton.jit
def _combine_kernel(
    inter_ptr,
    tw_ptr,
    sg_ptr,
    out_ptr,
    HS: tl.constexpr,
    TOPK: tl.constexpr,
    NS: tl.constexpr,
    BO: tl.constexpr,
):
    row = tl.program_id(0)
    ob = tl.program_id(1)
    offs = ob * BO + tl.arange(0, BO)
    acc = tl.zeros([BO], dtype=tl.float32)
    for k in tl.static_range(TOPK):
        w = tl.load(tw_ptr + row * TOPK + k)
        acc += w * tl.load(inter_ptr + (row * NS + k) * HS + offs)
    sg = tl.sigmoid(tl.load(sg_ptr + row))
    acc += sg * tl.load(inter_ptr + (row * NS + TOPK) * HS + offs)
    tl.store(out_ptr + row * HS + offs, acc.to(tl.bfloat16))


def small_moe_block(
    x: torch.Tensor,
    gate_w: torch.Tensor,  # [E, K]
    w13: torch.Tensor,  # [E, 2 * HALF, K]
    w2: torch.Tensor,  # [E, HS, HALF]
    w13s: torch.Tensor,  # [2 * HALF, K]
    w2s: torch.Tensor,  # [HS, HALF]
    sg_w: torch.Tensor,  # [K]
    renormalize: bool,
) -> torch.Tensor:
    rows, K = x.shape
    E, two_half, _ = w13.shape
    HALF = two_half // 2
    HS, HALF2 = w2.shape[1], w2.shape[2]
    assert HALF2 == HALF and HS == K
    NS = TOPK + 1
    S = rows * NS
    dev = x.device
    f32 = torch.float32
    GL = K // _BKL
    G = K // _BK
    lpart = torch.empty((rows, GL, E), dtype=f32, device=dev)
    tw = torch.empty((rows, TOPK), dtype=f32, device=dev)
    ti = torch.empty((rows, TOPK), dtype=torch.int32, device=dev)
    sg = torch.empty((rows,), dtype=f32, device=dev)
    part = torch.empty((S, 2, G, HALF), dtype=f32, device=dev)
    inter = torch.empty((S, HS), dtype=f32, device=dev)
    out = torch.empty_like(x)
    if _DEBUG:
        print(
            "dbg rows",
            rows,
            "S",
            S,
            "x",
            hex(x.data_ptr()),
            "w13",
            hex(w13.data_ptr()),
            "w13s",
            hex(w13s.data_ptr()),
            "w2",
            hex(w2.data_ptr()),
            "w2s",
            hex(w2s.data_ptr()),
            "contig",
            w13.is_contiguous(),
            w13s.is_contiguous(),
            w2.is_contiguous(),
            w2s.is_contiguous(),
            flush=True,
        )
    _logits_kernel[(rows, GL * (E // _BE))](
        x, gate_w, lpart, E=E, K=K, BK=_BKL, BE=_BE, G=GL, num_warps=4
    )
    _topk_kernel[(rows,)](
        lpart, x, sg_w, tw, ti, sg, E=E, K=K, TOPK=TOPK, RENORM=renormalize, G=GL, num_warps=4
    )
    _up_kernel[(S, 2, G * (HALF // _BN))](
        x, w13, ti, w13s, part, HALF=HALF, K=K, NS=NS, BN=_BN, BK=_BK, G=G, num_warps=_NW
    )
    _down_kernel[(S, HS // _BH)](
        ti, w2, w2s, part, inter, HALF=HALF, HS=HS, NS=NS, BH=_BH, G=G, num_warps=_NW
    )
    _combine_kernel[(rows, HS // _BO)](
        inter, tw, sg, out, HS=HS, TOPK=TOPK, NS=NS, BO=_BO, num_warps=4
    )
    return out
