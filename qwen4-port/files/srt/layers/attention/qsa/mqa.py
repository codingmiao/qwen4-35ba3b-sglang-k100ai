"""Weight-free TileLang MQA operators for the simple QSA indexer.

The CUDA kernels are reduced versions of the previously validated Qwen MQA
kernels: the per-head weight input and all unrelated feature branches are
removed. Torch implementations are kept as the only fallback and reference.
"""

import math
import os
from typing import Optional

import torch

from sglang.srt.utils import is_hip

try:
    import flashinfer.comm  # noqa: F401
except ImportError:
    pass

try:
    import tilelang
    from tilelang import language as T

    HAS_TILELANG = True
except ImportError:
    tilelang = None
    T = None
    HAS_TILELANG = False

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover
    triton = None
    tl = None
    HAS_TRITON = False


def _validate_q(q: torch.Tensor) -> None:
    if q.ndim != 3 or q.shape[1] <= 0 or q.shape[2] <= 0:
        raise ValueError(f"QSA requires q [tokens, heads, head_dim], got {q.shape}")


def _validate_k(k: torch.Tensor) -> None:
    if k.ndim != 3 or k.shape[1] != 1 or k.shape[2] <= 0:
        raise ValueError(f"QSA MQA requires k [tokens, 1, head_dim], got {k.shape}")


def torch_qsa_mqa_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Torch reference for packed, variable-length prefill MQA."""

    _validate_q(q)
    _validate_k(k)
    if q.shape[-1] != k.shape[-1]:
        raise ValueError("QSA query and key head dimensions must match")
    scores = torch.einsum("mhd,nd->mnh", q.float(), k[:, 0].float())
    logits = torch.relu(scores).sum(dim=-1) / (score_scale or math.sqrt(q.shape[-1]))
    columns = torch.arange(k.shape[0], device=q.device).unsqueeze(0)
    valid = (columns >= row_starts.to(q.device).reshape(-1, 1)) & (
        columns < row_ends.to(q.device).reshape(-1, 1)
    )
    return logits.masked_fill(~valid, -float("inf"))


def _validate_decode_inputs(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
) -> None:
    _validate_q(q)
    if k_cache.ndim != 4 or k_cache.shape[2] != 1:
        raise ValueError(
            "QSA decode cache must be [pages, page_size, 1, head_dim], "
            f"got {tuple(k_cache.shape)}"
        )
    if k_cache.shape[-1] != q.shape[-1]:
        raise ValueError("QSA query and key head dimensions must match")
    if page_table.ndim != 2 or page_table.shape[0] != q.shape[0]:
        raise ValueError("QSA decode page table must have one row per query")
    if context_lens.numel() != q.shape[0]:
        raise ValueError("QSA decode context lengths must have one entry per query")


def torch_qsa_mqa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Torch reference for variable-length paged decode MQA."""

    _validate_decode_inputs(q, k_cache, page_table, context_lens)
    batch = q.shape[0]
    page_size = k_cache.shape[1]
    total = page_table.shape[1] * page_size
    gathered = k_cache[page_table.long().clamp_min(0).reshape(-1), :, 0].reshape(
        batch, total, q.shape[-1]
    )
    scores = torch.einsum("bhd,bnd->bnh", q.float(), gathered.float())
    scores = torch.relu(scores).sum(dim=-1) / (score_scale or math.sqrt(q.shape[-1]))
    positions = torch.arange(total, device=q.device).unsqueeze(0)
    scores.masked_fill_(
        positions >= context_lens.to(q.device).reshape(-1, 1), -float("inf")
    )
    logits = torch.full(
        (batch, max_model_len), -float("inf"), dtype=torch.float32, device=q.device
    )
    copy_len = min(total, max_model_len)
    if copy_len:
        logits[:, :copy_len] = scores[:, :copy_len]
    return logits


if HAS_TILELANG:

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        }
    )
    def _tilelang_qsa_mqa_prefill_kernel(
        heads: int,
        head_dim: int,
        block_n: int = 64,
        block_q: int = 32,
        num_stages: int = 3,
        threads: int = 512,
    ):
        rows = T.dynamic("rows")
        keys = T.dynamic("keys")

        @T.prim_func
        def kernel(
            Q: T.Tensor([rows * heads, head_dim], T.bfloat16),  # type: ignore
            K: T.Tensor([keys, head_dim], T.bfloat16),  # type: ignore
            Logits: T.Tensor([rows, keys], T.float32),  # type: ignore
            Starts: T.Tensor([rows], T.int32),  # type: ignore
            Ends: T.Tensor([rows], T.int32),  # type: ignore
        ):
            with T.Kernel(T.ceildiv(rows, block_q), threads=threads) as bx:
                q_shared = T.alloc_shared([block_q * heads, head_dim], T.bfloat16)
                k_shared = T.alloc_shared([block_n, head_dim], T.bfloat16)
                scores = T.alloc_fragment([block_n, block_q * heads], T.float32)
                scores_3d = T.reshape(scores, (block_n, block_q, heads))
                reduced = T.alloc_fragment([block_n, block_q], T.float32)
                row_base = bx * block_q
                start_min = T.alloc_var(T.int32)
                end_max = T.alloc_var(T.int32)
                start_min = 2147483647
                end_max = -2147483648
                for qi in T.serial(block_q):
                    start_min = T.min(start_min, T.min(Starts[row_base + qi], keys))
                    end_max = T.max(end_max, T.min(Ends[row_base + qi], keys))

                T.copy(Q[row_base * heads, 0], q_shared)
                for ni in T.Pipelined(
                    T.ceildiv(end_max - start_min, block_n), num_stages=num_stages
                ):
                    T.copy(K[start_min + ni * block_n, 0], k_shared)
                    T.gemm(
                        k_shared,
                        q_shared,
                        scores,
                        transpose_B=True,
                        clear_accum=True,
                        policy=T.GemmWarpPolicy.FullCol,
                    )
                    for n, qi, head in T.Parallel(block_n, block_q, heads):
                        scores_3d[n, qi, head] = T.max(scores_3d[n, qi, head], 0.0)
                    T.reduce_sum(scores_3d, reduced, dim=-1, clear=True)
                    for qi, n in T.Parallel(block_q, block_n):
                        Logits[row_base + qi, start_min + ni * block_n + n] = reduced[
                            n, qi
                        ]

        return kernel

    @tilelang.jit
    def _tilelang_qsa_mqa_mask_kernel(threads: int = 512, block_k: int = 4096):
        rows = T.dynamic("rows")
        keys = T.dynamic("keys")

        @T.prim_func
        def kernel(
            Logits: T.Tensor([rows, keys], T.float32),  # type: ignore
            Starts: T.Tensor([rows], T.int32),  # type: ignore
            Ends: T.Tensor([rows], T.int32),  # type: ignore
        ):
            with T.Kernel(rows, threads=threads) as bx:
                tx = T.thread_binding(0, threads, thread="threadIdx.x")
                for block in T.Pipelined(T.ceildiv(keys, block_k)):
                    for item in T.serial(block_k // threads):
                        column = block * block_k + item * threads + tx
                        if column < Starts[bx] or column >= Ends[bx]:
                            Logits[bx, column] = -T.infinity(T.float32)

        return kernel

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        }
    )
    def _tilelang_qsa_mqa_decode_kernel(
        heads: int,
        head_dim: int,
        page_size: int = 64,
        groups_per_cta: int = 1,
        num_stages: int = 3,
        threads: int = 128,
    ):
        # The validated MMA layout wants 64 GEMM rows; pages narrower than
        # that (full_page // ratio compressed views) are packed in sub-page
        # quadrants of one 64-row tile.
        GROUP = 64
        assert GROUP % page_size == 0, page_size
        sub_pages = GROUP // page_size
        batch = T.dynamic("batch")
        pages = T.dynamic("pages")
        max_pages = T.dynamic("max_pages")
        max_model_len = T.dynamic("max_model_len")

        @T.prim_func
        def kernel(
            Q: T.Tensor([batch, 1, heads, head_dim], T.bfloat16),  # type: ignore
            KCache: T.Tensor([pages, page_size, 1, head_dim], T.bfloat16),  # type: ignore
            PageTable: T.Tensor([batch, max_pages], T.int32),  # type: ignore
            ContextLens: T.Tensor([batch], T.int32),  # type: ignore
            Logits: T.Tensor([batch, max_model_len], T.float32),  # type: ignore
            Scale: T.float32,
        ):
            with T.Kernel(
                batch,
                T.ceildiv(T.ceildiv(max_pages, sub_pages), groups_per_cta),
                threads=threads,
            ) as (bx, group_block):
                q_shared = T.alloc_shared([heads, head_dim], T.bfloat16)
                k_shared = T.alloc_shared([GROUP, head_dim], T.bfloat16)
                scores = T.alloc_fragment([GROUP, heads], T.float32)
                reduced = T.alloc_fragment([GROUP], T.float32)
                T.copy(Q[bx, 0, :, :], q_shared)
                context_len = ContextLens[bx]

                for gi in T.Pipelined(groups_per_cta, num_stages=num_stages):
                    group = group_block * groups_per_cta + gi
                    if group * GROUP < context_len:
                        # Python-level unroll: sub_pages is a compile-time
                        # constant and TileLang's pipeliner rejects dynamic
                        # inner loops around shared-memory copies.
                        for sp in range(sub_pages):
                            if (group * sub_pages + sp) * page_size < context_len:
                                T.copy(
                                    KCache[
                                        PageTable[bx, group * sub_pages + sp],
                                        :,
                                        0,
                                        :,
                                    ],
                                    k_shared[
                                        sp * page_size : (sp + 1) * page_size, :
                                    ],
                                )
                        T.gemm(
                            k_shared,
                            q_shared,
                            scores,
                            transpose_B=True,
                            clear_accum=True,
                            policy=T.GemmWarpPolicy.FullCol,
                        )
                        for token, head in T.Parallel(GROUP, heads):
                            scores[token, head] = T.max(scores[token, head], 0.0)
                        T.reduce_sum(scores, reduced, dim=1, clear=True)
                        for token in T.Parallel(GROUP):
                            position = group * GROUP + token
                            if position < context_len:
                                Logits[bx, position] = reduced[token] / Scale

        return kernel

# ---------------------------------------------------------------------------
# Triton 打分内核（prefill，HIP / gfx928 上用）
# ---------------------------------------------------------------------------
# tilelang 版在 gfx928 上是 128 线程、1 级流水的 CTA，上下文一长就只有 4~7 TFLOPS
# （8192 行对 2048 / 8192 / 16384 键：1.05 / 9.0 / 36 ms，每层每块）。
# 这个 Triton 版算的是同一件事（每个头先 relu 再求和、除以 sqrt(head_dim)、区间外 -inf），
# 同样三个形状是 0.37 / 1.14 / 2.24 ms（约 60 TFLOPS），量过的形状上快 3~18 倍。
# 快的关键是网格顺序：一维网格按"每 8 个行块一组、组内把键走一遍"排，
# 同一时刻在跑的 CTA 读的是同一小块 Q，Q 和 K 都留在 L2 里；按行优先排（Q 的工作集 8 MB，顶满 L2）
# 同一个内核要慢 5 倍。累加顺序和 tilelang 不同，fp32 结果有 3e-7 量级的舍入差，
# 接近的并列名次可能互换。

# SGLANG_QSA_IDX_FAST=0 关掉这条路径（只作 A/B）
_QSA_IDX_FAST = os.environ.get("SGLANG_QSA_IDX_FAST", "1") != "0"

# 解码的打分内核（移植包加的，只在 HIP 上用）
# 镜像的 tilelang 版每个线程块 128 个线程、只算 64 个压缩后的 key（4 个头补零到 16 个），网格是 批 × 页数/4，
# 页数按 256k 上下文的上限定，绝大多数线程块一进来就退出。
# 这个 Triton 版每个程序算 BLOCK_N 个 key、只做一次 dot，做的事和 tilelang 版一样：
# 每个头先 relu 再对头求和、除以 sqrt(head_dim)，区间外保持 -inf。头数不到 16 的部分在这里补 0，不用在外面 torch.cat。
# SGLANG_QSA_IDX_DEC_FAST=0 走回 tilelang 版（只作 A/B）。
_QSA_IDX_DEC_FAST = os.environ.get("SGLANG_QSA_IDX_DEC_FAST", "1") != "0"
# 每条请求最多起这么多程序，每个程序算 _QSA_IDX_DEC_BLOCK_N 个 key；上下文超过两者的乘积时每个程序接着算下一个块，
# 网格大小不随上下文变。块 128 / 512 个程序 / 4 个 warp / 不分级是单卡上按形状扫出来的（批 1~16 × 16k / 64k / 256k）。
_QSA_IDX_DEC_PROGS = 512
_QSA_IDX_DEC_BLOCK_N = 128


@triton.jit(do_not_specialize=["max_pages", "max_model_len"])
def _triton_qsa_mqa_decode_kernel(
    Q, KCache, PageTable, ContextLens, Logits, scale, max_pages, max_model_len,
    REAL: tl.constexpr, HEADS: tl.constexpr, DIM: tl.constexpr, PAGE: tl.constexpr,
    BLOCK_N: tl.constexpr, PROGS: tl.constexpr,
):
    b = tl.program_id(1)
    ctx = tl.load(ContextLens + b)
    offs_d = tl.arange(0, DIM)
    offs_h = tl.arange(0, HEADS)
    # 头数不到 HEADS 的部分补 0（下面求和时正好是 0）
    q = tl.load(
        Q + (b * REAL + offs_h[None, :]) * DIM + offs_d[:, None],
        mask=(offs_h < REAL)[None, :],
        other=0.0,
    )  # [DIM, HEADS]
    for blk in range(tl.program_id(0), tl.cdiv(ctx, BLOCK_N), PROGS):
        offs_n = blk * BLOCK_N + tl.arange(0, BLOCK_N)
        tok_ok = offs_n < ctx
        page_id = tl.load(PageTable + b * max_pages + offs_n // PAGE, mask=tok_ok, other=0).to(tl.int64)
        k = tl.load(
            KCache + page_id[:, None] * (PAGE * DIM) + (offs_n % PAGE)[:, None] * DIM + offs_d[None, :],
            mask=tok_ok[:, None],
            other=0.0,
        )  # [BLOCK_N, DIM]
        scores = tl.dot(k, q)  # [BLOCK_N, HEADS]
        red = tl.sum(tl.maximum(scores, 0.0), axis=1) / scale
        tl.store(Logits + b.to(tl.int64) * max_model_len + offs_n, red, mask=tok_ok)


def _triton_qsa_mqa_decode(q, k_cache, page_table, context_lens, logits, scale, max_model_len):
    """在 tilelang_qsa_mqa_decode 里调用；做了就返回 True。有指针不是 16 字节对齐时返回 False 走原路径
    （Triton 会为它另编一份，不能等到服务开始以后现编）。"""
    page_table = page_table.to(device=q.device, dtype=torch.int32).contiguous()
    context_lens = context_lens.to(device=q.device, dtype=torch.int32).contiguous()
    q_kernel = q.to(torch.bfloat16).contiguous()
    if any(t.data_ptr() % 16 for t in (q_kernel, k_cache, page_table, context_lens, logits)):
        return False
    query_heads, head_dim = q.shape[1:]
    head_alignment = 16 if is_hip() else 8
    _triton_qsa_mqa_decode_kernel[(_QSA_IDX_DEC_PROGS, q.shape[0])](
        q_kernel,
        k_cache.to(torch.bfloat16).contiguous(),
        page_table,
        context_lens,
        logits,
        scale,
        page_table.shape[1],
        max_model_len,
        REAL=query_heads,
        HEADS=max(head_alignment, ((query_heads + head_alignment - 1) // head_alignment) * head_alignment),
        DIM=head_dim,
        PAGE=int(k_cache.shape[1]),
        BLOCK_N=_QSA_IDX_DEC_BLOCK_N,
        PROGS=_QSA_IDX_DEC_PROGS,
        num_warps=4,
        num_stages=1,
    )
    return True




@triton.jit
def _triton_qsa_mqa_prefill_kernel(
    Q,
    K,
    Logits,
    Starts,
    Ends,
    rows,
    keys,
    scale,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(rows, BLOCK_M)
    num_pid_n = tl.cdiv(keys, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, DIM)
    row_ok = offs_m < rows
    col_ok = offs_n < keys
    # 256k 上下文时 rows * keys 接近 2^31，下标一律用 int64
    k = tl.load(
        K + offs_n[:, None].to(tl.int64) * DIM + offs_k[None, :],
        mask=col_ok[:, None],
        other=0.0,
    )  # [BLOCK_N, DIM]
    red = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for h in tl.static_range(HEADS):
        q = tl.load(
            Q + (offs_m[None, :] * HEADS + h).to(tl.int64) * DIM + offs_k[:, None],
            mask=row_ok[None, :],
            other=0.0,
        )  # [DIM, BLOCK_M]
        red += tl.maximum(tl.dot(k, q), 0.0)
    red = red / scale
    st = tl.load(Starts + offs_m, mask=row_ok, other=0)
    en = tl.load(Ends + offs_m, mask=row_ok, other=0)
    valid = (
        col_ok[:, None]
        & row_ok[None, :]
        & (offs_n[:, None] >= st[None, :])
        & (offs_n[:, None] < en[None, :])
    )
    out = tl.where(valid, red, float("-inf"))
    tl.store(
        Logits + offs_m[None, :].to(tl.int64) * keys + offs_n[:, None],
        out,
        mask=row_ok[None, :] & col_ok[:, None],
    )


def triton_qsa_mqa_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    score_scale: Optional[float] = None,
    block_m: int = 64,
    block_n: int = 64,
    group_m: int = 8,
    num_warps: int = 4,
    num_stages: int = 2,
) -> torch.Tensor:
    """和 tilelang_qsa_mqa_prefill 等价（见上面的说明），logits 是 [rows, keys]。"""
    _validate_q(q)
    _validate_k(k)
    rows, keys = q.shape[0], k.shape[0]
    heads, head_dim = q.shape[1:]
    logits = torch.empty((rows, keys), dtype=torch.float32, device=q.device)
    if not rows or not keys:
        return logits.fill_(-float("inf"))
    q_bf16 = q.to(torch.bfloat16).contiguous()
    k_bf16 = k[:, 0].to(torch.bfloat16).contiguous()
    starts = row_starts.to(device=q.device, dtype=torch.int32).contiguous()
    ends = row_ends.to(device=q.device, dtype=torch.int32).contiguous()
    grid = (triton.cdiv(rows, block_m) * triton.cdiv(keys, block_n),)
    _triton_qsa_mqa_prefill_kernel[grid](
        q_bf16,
        k_bf16,
        logits,
        starts,
        ends,
        rows,
        keys,
        float(score_scale or math.sqrt(head_dim)),
        HEADS=heads,
        DIM=head_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        GROUP_M=group_m,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return logits


def _use_triton_qsa_mqa_prefill(q: torch.Tensor, k: torch.Tensor) -> bool:
    """只在 HIP 上用（别的设备没量过，保持 tilelang）。"""
    heads, head_dim = q.shape[1], q.shape[2]
    return (
        _QSA_IDX_FAST
        and HAS_TRITON
        and is_hip()
        and q.is_cuda
        and k.is_cuda
        and head_dim >= 16
        and head_dim & (head_dim - 1) == 0
        and heads <= 16
    )


def tilelang_qsa_mqa_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Validated TileLang packed prefill kernel with weights removed."""

    if not HAS_TILELANG:
        raise RuntimeError("TileLang is unavailable")
    _validate_q(q)
    _validate_k(k)
    rows, keys = q.shape[0], k.shape[0]
    if not rows or not keys:
        logits = torch.zeros((rows, keys), dtype=torch.float32, device=q.device)
        return logits.masked_fill_(
            torch.ones_like(logits, dtype=torch.bool), -float("inf")
        )
    heads, head_dim = q.shape[1:]
    # HIP/HCU LDS is 64KB. Default CUDA launch (threads=512, num_stages=3,
    # block_q=128//heads) pipelines three K tiles and overflows (~80KB).
    # Keep GEMM N = block_q * heads = 128 (MFMA-aligned) and drop pipeline
    # replicas; match the decode kernel's 128-thread CTA.
    if is_hip():
        threads = 128
        num_stages = 1
        block_q = 32
    else:
        threads = 512
        num_stages = 3
        block_q = max(1, 128 // heads)
    padding = (-rows) % block_q
    padded_rows = rows + padding
    # Allocate the padded output once. Appending even a few padding rows with
    # torch.cat would allocate and copy the entire [rows, keys] FP32 matrix,
    # temporarily doubling the dominant prefill buffer for long contexts.
    logits = torch.zeros(
        (padded_rows, keys), dtype=torch.float32, device=q.device
    )
    q_padded = q.to(torch.bfloat16).contiguous()
    starts = row_starts.to(device=q.device, dtype=torch.int32).contiguous()
    ends = row_ends.to(device=q.device, dtype=torch.int32).contiguous()
    if padding:
        q_padded = torch.cat([q_padded, q_padded.new_zeros(padding, heads, head_dim)])
        starts = torch.cat([starts, starts[-1:].expand(padding)])
        ends = torch.cat([ends, ends[-1:].expand(padding)])

    _tilelang_qsa_mqa_prefill_kernel(
        heads=heads,
        head_dim=head_dim,
        block_q=block_q,
        num_stages=num_stages,
        threads=threads,
    )(
        q_padded.reshape(-1, head_dim),
        k[:, 0].to(torch.bfloat16).contiguous(),
        logits,
        starts,
        ends,
    )
    # A leading-dimension slice that retains every column is already
    # contiguous, so do not copy this large matrix again when removing padding.
    logits = logits[:rows]
    logits.div_(score_scale or math.sqrt(head_dim))
    _tilelang_qsa_mqa_mask_kernel()(logits, starts[:rows], ends[:rows])
    return logits


def tilelang_qsa_mqa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Validated TileLang paged decode kernel with weights removed."""

    if not HAS_TILELANG:
        raise RuntimeError("TileLang is unavailable")
    _validate_decode_inputs(q, k_cache, page_table, context_lens)
    page_size = int(k_cache.shape[1])
    if page_size < 8 or 64 % page_size != 0:
        raise ValueError(
            "TileLang QSA decode requires a compressed page size of "
            f"8/16/32/64 (64-row GEMM sub-page packing), got {page_size}"
        )
    logits = torch.full(
        (q.shape[0], max_model_len),
        -float("inf"),
        dtype=torch.float32,
        device=q.device,
    )
    if not q.shape[0] or not max_model_len:
        return logits
    # The validated MMA layout requires N (the Q-head dimension) to be a
    # multiple of eight. Zero-padding preserves the weight-free head sum.
    # CUDA MMA accepts an eight-wide N dimension, while ROCm/HCU MFMA
    # requires sixteen. Zero-padding preserves the weight-free head sum.
    query_heads, head_dim = q.shape[1:]
    head_alignment = 16 if is_hip() else 8
    kernel_heads = max(
        head_alignment,
        ((query_heads + head_alignment - 1) // head_alignment) * head_alignment,
    )
    if _use_triton_qsa_mqa_decode(head_dim) and _triton_qsa_mqa_decode(
        q, k_cache, page_table, context_lens, logits, float(score_scale or math.sqrt(head_dim)), max_model_len
    ):
        return logits
    q_kernel = q.to(torch.bfloat16)
    if kernel_heads != query_heads:
        q_kernel = torch.cat(
            [
                q_kernel,
                q_kernel.new_zeros(q.shape[0], kernel_heads - query_heads, head_dim),
            ],
            dim=1,
        )
    _tilelang_qsa_mqa_decode_kernel(
        heads=kernel_heads, head_dim=head_dim, page_size=page_size
    )(
        q_kernel.unsqueeze(1).contiguous(),
        k_cache.to(torch.bfloat16).contiguous(),
        page_table.to(device=q.device, dtype=torch.int32).contiguous(),
        context_lens.to(device=q.device, dtype=torch.int32).contiguous(),
        logits,
        float(score_scale or math.sqrt(head_dim)),
    )
    return logits

def _use_triton_qsa_mqa_decode(head_dim: int) -> bool:
    """只在 HIP 上用（别的设备没量过，保持 tilelang）。"""
    return (
        _QSA_IDX_DEC_FAST
        and HAS_TRITON
        and is_hip()
        and head_dim >= 16
        and head_dim & (head_dim - 1) == 0
    )




def qsa_mqa_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    if _use_triton_qsa_mqa_prefill(q, k):
        return triton_qsa_mqa_prefill(q, k, row_starts, row_ends, score_scale)
    if q.is_cuda and HAS_TILELANG:
        return tilelang_qsa_mqa_prefill(q, k, row_starts, row_ends, score_scale)
    return torch_qsa_mqa_prefill(q, k, row_starts, row_ends, score_scale)


def qsa_mqa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    if q.is_cuda and HAS_TILELANG:
        return tilelang_qsa_mqa_decode(
            q, k_cache, page_table, context_lens, max_model_len, score_scale
        )
    return torch_qsa_mqa_decode(
        q, k_cache, page_table, context_lens, max_model_len, score_scale
    )


__all__ = [
    "HAS_TILELANG",
    "qsa_mqa_decode",
    "qsa_mqa_prefill",
    "tilelang_qsa_mqa_decode",
    "tilelang_qsa_mqa_prefill",
    "torch_qsa_mqa_decode",
    "torch_qsa_mqa_prefill",
    "triton_qsa_mqa_prefill",
]
