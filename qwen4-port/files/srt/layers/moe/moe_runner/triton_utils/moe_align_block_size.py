# Modifications Copyright 2026 Hygon Information Technology Co., Ltd.
#
# Hygon modifications to this file are licensed under the Apache License,
# Version 2.0 (the "License"); you may not use these modifications except
# in compliance with the License. You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from sglang.srt.environ import envs
from sglang.srt.utils import (
    get_bool_env_var,
    is_cuda,
    is_hcu,
    is_hip,
    is_musa,
    is_xpu,
    round_up,
)

_SGLANG_EXPERIMENTAL_LORA_OPTI = envs.SGLANG_EXPERIMENTAL_LORA_OPTI.get()

_is_cuda = is_cuda()
_is_hip = is_hip()
_is_hcu = is_hcu()
_is_xpu = is_xpu()
_is_musa = is_musa()

if _is_cuda or _is_hip or _is_xpu or _is_musa:
    from sglang.kernels.ops.moe import moe_align_block_size as sgl_moe_align_block_size

if _is_hcu:
    from lightop import op

    # New LightOp exposes the output-buffer wrapper in its public MoE API.
    # Keep the legacy binding when present; the native argument order is unchanged.
    if hasattr(op, "moe_align_block_size_out"):
        _hcu_moe_align_block_size_out = op.moe_align_block_size_out
    else:
        from lightop.moe import moe_align_block_size_out as _hcu_moe_align_block_size_out

if _is_cuda:
    from sglang.kernels.ops.moe.moe_align_small_numel import (
        SMALL_NUMEL_LIMIT,
        moe_align_small_numel,
    )

# Where the CUDA kernel's own small-batch single-block path stops: its
# per-thread histogram costs 4 * (buckets + 1) ** 2 bytes of shared memory.
_CUDA_SMALL_BATCH_MAX_BUCKETS = 64


@triton.jit
def _hcu_moe_align_stage1(
    topk_ids_ptr,
    tokens_cnts_ptr,
    num_experts: tl.constexpr,
    numel,
    tokens_per_thread,
):
    pid = tl.program_id(0)
    start_idx = pid * tokens_per_thread
    off_c = (pid + 1) * num_experts
    for i in range(tokens_per_thread):
        if start_idx + i < numel:
            expert_id = tl.load(topk_ids_ptr + start_idx + i)
            token_cnt = tl.load(tokens_cnts_ptr + off_c + expert_id)
            tl.store(tokens_cnts_ptr + off_c + expert_id, token_cnt + 1)


@triton.jit
def _hcu_moe_align_stage2(tokens_cnts_ptr, num_experts: tl.constexpr):
    expert_id = tl.program_id(0)
    last_cnt = 0
    for i in range(1, num_experts + 1):
        token_cnt = tl.load(tokens_cnts_ptr + i * num_experts + expert_id)
        last_cnt += token_cnt
        tl.store(tokens_cnts_ptr + i * num_experts + expert_id, last_cnt)


@triton.jit
def _hcu_moe_align_stage3(
    num_tokens_post_pad_ptr,
    tokens_cnts_ptr,
    cumsum_ptr,
    num_experts: tl.constexpr,
    block_size: tl.constexpr,
):
    last_cumsum = 0
    final_counts = num_experts * num_experts
    for i in range(1, num_experts + 1):
        token_cnt = tl.load(tokens_cnts_ptr + final_counts + i - 1)
        last_cumsum += tl.cdiv(token_cnt, block_size) * block_size
        tl.store(cumsum_ptr + i, last_cumsum)
    tl.store(num_tokens_post_pad_ptr, last_cumsum)


@triton.jit
def _hcu_moe_align_stage4(
    topk_ids_ptr,
    sorted_ids_ptr,
    expert_ids_ptr,
    tokens_cnts_ptr,
    cumsum_ptr,
    num_experts: tl.constexpr,
    block_size: tl.constexpr,
    numel,
    tokens_per_thread,
):
    pid = tl.program_id(0)
    expert_begin = tl.load(cumsum_ptr + pid)
    expert_end = tl.load(cumsum_ptr + pid + 1)
    for i in range(expert_begin, expert_end, block_size):
        tl.store(expert_ids_ptr + i // block_size, pid)

    token_begin = pid * tokens_per_thread
    thread_counts = pid * num_experts
    for i in range(token_begin, tl.minimum(token_begin + tokens_per_thread, numel)):
        expert_id = tl.load(topk_ids_ptr + i)
        token_cnt = tl.load(tokens_cnts_ptr + thread_counts + expert_id)
        rank_post_pad = token_cnt + tl.load(cumsum_ptr + expert_id)
        tl.store(sorted_ids_ptr + rank_post_pad, i)
        tl.store(tokens_cnts_ptr + thread_counts + expert_id, token_cnt + 1)

# ===== [qwen4-port 本地优化] 解码形状的 moe_align =====
# 上面的 stage2 / stage3 是"一个程序串行循环 256 次"的写法，在 K100_AI 上各要约 65~70µs，
# 加上十来个小内核，每层约 170µs，而且和 batch 大小无关：解码一步 40 层就是约 6.8ms
# （c1 一步的 20%）。topk_ids.numel() 很小时（解码 bs<=16 是 8~128，带投机解码也就几百）
# 改用下面三个内核：单独测 numel=8 时每层约 31µs、128 时约 44µs、512 时约 80µs（原实现都是
# 约 170~180µs；numel=1024 时反而要 500µs，所以上限设在 512）。输出和原实现逐元素相同
# （含负数专家 id / 哨兵专家）。numel 超过上限的（prefill）仍走上面的通用路径。
_HCU_MOE_ALIGN_FUSED_MAX_NUMEL = 512


@triton.jit
def _hcu_moe_align_fused_hist(
    topk_ids_ptr,
    cumsum_ptr,
    num_tokens_post_pad_ptr,
    numel,
    num_experts,
    block_size: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    # 直方图 -> 每个专家按 block_size 补齐 -> 前缀和。cumsum[e] 是专家 e 的起始块内偏移，
    # 等价于上面 stage1+stage2+stage3 写出的 cumsum。
    offs_e = tl.arange(0, BLOCK_E)
    me = offs_e < num_experts
    offs_t = tl.arange(0, BLOCK_T)
    mt = offs_t < numel
    ids = tl.load(topk_ids_ptr + offs_t, mask=mt, other=num_experts)
    eq = (ids[:, None] == offs_e[None, :]) & mt[:, None] & me[None, :]
    counts = tl.sum(eq.to(tl.int32), axis=0)
    padded = tl.where(me, ((counts + block_size - 1) // block_size) * block_size, 0)
    csum = tl.cumsum(padded, axis=0)
    tl.store(cumsum_ptr + 1 + offs_e, csum, mask=me)
    tl.store(cumsum_ptr, 0)
    tl.store(num_tokens_post_pad_ptr, tl.sum(padded, axis=0))


@triton.jit
def _hcu_moe_align_fused_tokens(
    topk_ids_ptr,
    sorted_ids_ptr,
    cumsum_ptr,
    numel,
    num_experts,
    BLOCK_T: tl.constexpr,
):
    # 每个程序放一个 token：起点 = 专家起始偏移 + 同专家里排在它前面的 token 数。
    i = tl.program_id(0)
    offs_t = tl.arange(0, BLOCK_T)
    mt = offs_t < numel
    ids = tl.load(topk_ids_ptr + offs_t, mask=mt, other=num_experts)
    mine = tl.sum(tl.where(offs_t == i, ids, 0), axis=0)
    rank = tl.sum(((ids == mine) & (offs_t < i) & mt).to(tl.int32), axis=0)
    start = tl.load(cumsum_ptr + mine)
    tl.store(sorted_ids_ptr + start + rank, i)


@triton.jit
def _hcu_moe_align_fused_blocks(
    cumsum_ptr,
    expert_ids_ptr,
    num_tokens_post_pad_ptr,
    num_experts,
    block_size: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    # 每个程序给一个块填专家号；总块数之外的和哨兵专家的块填 -1
    # （Triton MoE 内核对超出 num_tokens_post_padded 的块直接返回，不会读它们）。
    b = tl.program_id(0)
    bstart = b * block_size
    offs_e = tl.arange(0, BLOCK_E)
    me = offs_e < num_experts
    csum = tl.load(cumsum_ptr + 1 + offs_e, mask=me, other=2147483647)
    total = tl.load(num_tokens_post_pad_ptr)
    e = tl.sum((csum <= bstart).to(tl.int32), axis=0)
    eid = tl.where((bstart < total) & (e < num_experts - 1), e, -1)
    tl.store(expert_ids_ptr + b, eid)


def _hcu_moe_align_block_size_fused(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
) -> None:
    numel = topk_ids.numel()
    max_num_m_blocks = triton.cdiv(sorted_ids.shape[0], block_size)
    cumsum = torch.empty(
        (num_experts + 1,), dtype=torch.int32, device=topk_ids.device
    )
    block_e = triton.next_power_of_2(num_experts)
    block_t = max(16, triton.next_power_of_2(numel))
    _hcu_moe_align_fused_hist[(1,)](
        topk_ids,
        cumsum,
        num_tokens_post_pad,
        numel,
        num_experts,
        block_size,
        BLOCK_T=block_t,
        BLOCK_E=block_e,
    )
    _hcu_moe_align_fused_tokens[(numel,)](
        topk_ids, sorted_ids, cumsum, numel, num_experts, BLOCK_T=block_t
    )
    _hcu_moe_align_fused_blocks[(max_num_m_blocks,)](
        cumsum,
        expert_ids,
        num_tokens_post_pad,
        num_experts,
        block_size,
        BLOCK_E=block_e,
    )


# 解码精简路径（第二批）：numel <= 512 时只用 2 个内核，宿主侧不再有任何小算子。
# 和上面三个内核的版本相比：
#   * 负数专家 id（EP 下别的 rank 的专家）在内核里映射到哨兵专家，不再用 torch.where；
#   * "放 token"和"填块的专家号"并成一个内核（网格前 numel 个程序放 token，其余每个管一个块）；
#   * 块内补齐的位置由"块程序"直接写哨兵值（= topk_ids.numel()），不再整块 sorted_ids.fill_()。
#     Triton 的 MoE GEMM 内核只按 "sorted id < numel" 判断一行是不是真的，块内补齐的位置如果留着
#     上一轮的旧值（图重放时缓冲区是复用的），就会被当成真的 token 把垃圾加进输出，所以这一步不能省。
# 开关：SGLANG_MOE_ALIGN_LEAN=0 走回三个内核 + fill_ / where / masked_fill_ 的版本（只作 A/B）。
_HCU_MOE_ALIGN_LEAN = get_bool_env_var("SGLANG_MOE_ALIGN_LEAN", "true")


@triton.jit
def _hcu_moe_align_lean_hist(
    topk_ids_ptr,
    cumsum_ptr,
    num_tokens_post_pad_ptr,
    numel,
    num_experts,
    block_size: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    # 同 _hcu_moe_align_fused_hist，只是负数专家 id 在这里映射到哨兵专家（num_experts - 1）。
    # 另外把每个专家的真实 token 数存到 cumsum[num_experts + 1 + e]（缓冲区是 2 * (num_experts + 1) 长），
    # 下一个内核靠它算每个块里有几行是真的。
    offs_e = tl.arange(0, BLOCK_E)
    me = offs_e < num_experts
    offs_t = tl.arange(0, BLOCK_T)
    mt = offs_t < numel
    ids = tl.load(topk_ids_ptr + offs_t, mask=mt, other=num_experts)
    ids = tl.where(ids < 0, num_experts - 1, ids)
    eq = (ids[:, None] == offs_e[None, :]) & mt[:, None] & me[None, :]
    counts = tl.sum(eq.to(tl.int32), axis=0)
    padded = tl.where(me, ((counts + block_size - 1) // block_size) * block_size, 0)
    csum = tl.cumsum(padded, axis=0)
    tl.store(cumsum_ptr + 1 + offs_e, csum, mask=me)
    tl.store(cumsum_ptr + num_experts + 1 + offs_e, counts, mask=me)
    tl.store(cumsum_ptr, 0)
    tl.store(num_tokens_post_pad_ptr, tl.sum(padded, axis=0))


@triton.jit
def _hcu_moe_align_lean_place(
    topk_ids_ptr,
    sorted_ids_ptr,
    cumsum_ptr,
    expert_ids_ptr,
    num_tokens_post_pad_ptr,
    numel,
    num_experts,
    pad_sentinel,
    max_sorted,
    BLOCK_T: tl.constexpr,
    block_size: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    # 网格 = numel + 块数。前 numel 个程序各放一个 token，其余每个程序管一个块：
    # 写这个块的专家号，并把块里补齐的位置写成哨兵值。
    p = tl.program_id(0)
    offs_e = tl.arange(0, BLOCK_E)
    me = offs_e < num_experts
    if p < numel:
        offs_t = tl.arange(0, BLOCK_T)
        mt = offs_t < numel
        ids = tl.load(topk_ids_ptr + offs_t, mask=mt, other=num_experts)
        ids = tl.where(ids < 0, num_experts - 1, ids)
        mine = tl.sum(tl.where(offs_t == p, ids, 0), axis=0)
        rank = tl.sum(((ids == mine) & (offs_t < p) & mt).to(tl.int32), axis=0)
        start = tl.load(cumsum_ptr + mine)
        # 哨兵专家（负数 id）的 token 不写：它的块整块是哨兵值、专家号是 -1，内核里直接跳过
        tl.store(sorted_ids_ptr + start + rank, p, mask=mine < num_experts - 1)
    else:
        bstart = (p - numel) * block_size
        csum = tl.load(cumsum_ptr + 1 + offs_e, mask=me, other=2147483647)
        total = tl.load(num_tokens_post_pad_ptr)
        # e = 第一个"补齐后的结束位置 > bstart"的专家
        e = tl.sum((csum <= bstart).to(tl.int32), axis=0)
        eid = tl.where((bstart < total) & (e < num_experts - 1), e, -1)
        tl.store(expert_ids_ptr + bstart // block_size, eid)
        # 这个块里真的 token 数 = 专家 e 的真实结束位置（起始偏移 + 真实计数）减去块起点；
        # 哨兵专家的块和总块数之外的块没有真的 token，所以 e < num_experts - 1 不成立时按 0 算
        start = tl.load(cumsum_ptr + e)  # 专家 e 的起始偏移（cumsum[0] = 0）
        cnt = tl.load(cumsum_ptr + num_experts + 1 + e, mask=e < num_experts, other=0)
        raw_end = start + tl.where(e < num_experts - 1, cnt, 0)
        nvalid = tl.minimum(tl.maximum(raw_end - bstart, 0), block_size)
        offs_k = tl.arange(0, block_size)
        mask = (offs_k >= nvalid) & (bstart + offs_k < max_sorted)
        tl.store(sorted_ids_ptr + bstart + offs_k, pad_sentinel, mask=mask)


def _hcu_moe_align_block_size_lean(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
) -> bool:
    """精简路径；block_size 不是 2 的幂时做不了，返回 False 让调用方走原路径。"""
    if block_size & (block_size - 1):
        return False
    numel = topk_ids.numel()
    max_num_m_blocks = triton.cdiv(sorted_ids.shape[0], block_size)
    cumsum = torch.empty(
        (2 * (num_experts + 1),), dtype=torch.int32, device=topk_ids.device
    )
    block_e = triton.next_power_of_2(num_experts)
    block_t = max(16, triton.next_power_of_2(numel))
    _hcu_moe_align_lean_hist[(1,)](
        topk_ids,
        cumsum,
        num_tokens_post_pad,
        numel,
        num_experts,
        block_size,
        BLOCK_T=block_t,
        BLOCK_E=block_e,
    )
    _hcu_moe_align_lean_place[(numel + max_num_m_blocks,)](
        topk_ids,
        sorted_ids,
        cumsum,
        expert_ids,
        num_tokens_post_pad,
        numel,
        num_experts,
        numel,
        sorted_ids.shape[0],
        BLOCK_T=block_t,
        block_size=block_size,
        BLOCK_E=block_e,
    )
    return True


# ===== end [qwen4-port 本地优化] =====

def _hcu_moe_align_block_size_triton(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
) -> None:
    """Portable HCU align which avoids LightOp's corrupt count/sort scratch."""
    numel = topk_ids.numel()
    if numel <= _HCU_MOE_ALIGN_FUSED_MAX_NUMEL:
        _hcu_moe_align_block_size_fused(
            topk_ids,
            num_experts,
            block_size,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
        )
        return
    tokens_per_thread = triton.cdiv(numel, num_experts)
    tokens_cnts = torch.zeros(
        (num_experts + 1, num_experts),
        dtype=torch.int32,
        device=topk_ids.device,
    )
    cumsum = torch.zeros(
        (num_experts + 1,), dtype=torch.int32, device=topk_ids.device
    )
    grid = (num_experts,)
    _hcu_moe_align_stage1[grid](
        topk_ids, tokens_cnts, num_experts, numel, tokens_per_thread
    )
    _hcu_moe_align_stage2[grid](tokens_cnts, num_experts)
    _hcu_moe_align_stage3[(1,)](
        num_tokens_post_pad, tokens_cnts, cumsum, num_experts, block_size
    )
    _hcu_moe_align_stage4[grid](
        topk_ids,
        sorted_ids,
        expert_ids,
        tokens_cnts,
        cumsum,
        num_experts,
        block_size,
        numel,
        tokens_per_thread,
    )


def moe_align_block_size(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
    ignore_invalid_expert: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Aligns the token distribution across experts to be compatible with block
    size for matrix multiplication.

    Parameters:
    - topk_ids: A tensor of shape [total_tokens, top_k] representing the
        top-k expert indices for each token.
    - block_size: The block size used in block matrix multiplication.
    - num_experts: The total number of experts.

    Returns:
    - sorted_token_ids: A tensor containing the sorted token indices according
        to their allocated expert.
    - expert_ids: A tensor indicating the assigned expert index for each block.
    - num_tokens_post_padded: The total number of tokens after padding,
        ensuring divisibility by block_size.

    This function pads the number of tokens that each expert needs to process
    so that it is divisible by block_size.
    Padding ensures that during block matrix multiplication, the dimensions
    align correctly.

    Example:
    Given topk_ids = [[2, 3, 4], [1, 2, 4], [1, 3, 4], [1, 2, 3]],
    block_size = 4, and num_experts = 4:
    - We initially have 12 tokens (after repeating 'top_k' times) and 4 experts,
        with each expert needing to process 3 tokens.
    - As block_size is 4, we pad 1 token for each expert.
    - First, flatten topk_ids to [2, 3, 4, 1, 2, 4, 1, 3, 4, 1, 2, 3].
    - Then append padding tokens [12, 12, 12, 12] for each block.
    - After sorting by expert index, we obtain token_ids
        [3, 6, 9, 12, 0, 4, 10, 12, 1, 7, 11, 12, 2, 5, 8, 12].
        Tokens 12 are non-existent (padding) and are ignored in
        the subsequent matrix multiplication.
    - The padding ensures that the total number of tokens is now divisible
        by block_size for proper block matrix operations.
    """
    # ===== TO BE REFACTORED ====
    if _SGLANG_EXPERIMENTAL_LORA_OPTI:
        from sglang.srt.lora.trtllm_lora_temp.environ import lora_envs

        if lora_envs.SGLANG_OPT_USE_JIT_KERNEL_MOE_ALIGN.get() and num_experts <= 8191:
            from sglang.kernels.ops.moe.trtllm_lora_temp.virtual_experts import (
                _align_block_size_jit,
            )

            return _align_block_size_jit(topk_ids, block_size, num_experts)
    # ===== END TO BE REFACTORED ====

    if topk_ids.numel() < num_experts + 1:
        max_num_tokens_padded = topk_ids.numel() * block_size
    else:
        max_num_tokens_padded = topk_ids.numel() + (num_experts + 1) * (block_size - 1)

    sorted_ids = torch.empty(
        (max_num_tokens_padded,), dtype=torch.int32, device=topk_ids.device
    )
    max_num_m_blocks = triton.cdiv(max_num_tokens_padded, block_size)
    expert_ids = torch.empty(
        (max_num_m_blocks,), dtype=torch.int32, device=topk_ids.device
    )
    num_tokens_post_pad = torch.empty((1), dtype=torch.int32, device=topk_ids.device)

    # In EP, expert_ids for filtered experts are -1. We have num_experts + 1 ids in total.
    cumsum_buffer = torch.empty(
        (num_experts + 2,), dtype=torch.int32, device=topk_ids.device
    )

    # Tiny-batch fast path (bs=1 decode): one single-CTA triton launch replaces
    # the generic align + count_and_sort pair, covering the corner the CUDA
    # small-batch kernel cannot reach. Below that bucket limit the CUDA kernel
    # is already a single launch and does O(numel) work where this one does
    # O(numel ** 2) pairwise, so leave that side to it. ignore_invalid_expert is
    # a different contract from the "+1 offset" convention this kernel implements.
    if (
        _is_cuda
        and topk_ids.numel() <= SMALL_NUMEL_LIMIT
        and num_experts + 1 > _CUDA_SMALL_BATCH_MAX_BUCKETS
        and not ignore_invalid_expert
    ):
        moe_align_small_numel(
            topk_ids,
            num_experts + 1,
            block_size,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
        )
        return sorted_ids, expert_ids, num_tokens_post_pad

    # ===== TO BE REFACTORED ====
    use_jit_align = False
    if _SGLANG_EXPERIMENTAL_LORA_OPTI:
        from sglang.srt.lora.trtllm_lora_temp.environ import lora_envs

        use_jit_align = lora_envs.SGLANG_OPT_USE_JIT_KERNEL_MOE_ALIGN.get()
    if _is_hcu:
        if (
            _HCU_MOE_ALIGN_LEAN
            and topk_ids.numel() <= _HCU_MOE_ALIGN_FUSED_MAX_NUMEL
            and _hcu_moe_align_block_size_lean(
                topk_ids,
                num_experts + 1,
                block_size,
                sorted_ids,
                expert_ids,
                num_tokens_post_pad,
            )
        ):
            return sorted_ids, expert_ids, num_tokens_post_pad
        # The sgl-kernel small-batch implementation launches 256 token
        # threads plus one thread per expert.  With 32 EP-local experts this
        # rounds up to 320 threads on HCU, exceeding the kernel's 256-thread
        # launch bound and eventually causing a VMFault.
        #
        # StandardDispatcher represents experts owned by other EP ranks as
        # -1.  LightOp expects non-negative ids, so route them through one
        # extra sentinel expert and map the aligned sentinel blocks back to
        # -1 for the Triton MoE kernel's filter_expert path.
        invalid_expert = num_experts
        # LightOp preserves the caller-provided padding value.  Triton masks a
        # row only when its sorted token id is >= topk_ids.numel(); leaving the
        # torch.empty buffer uninitialized can turn padding into real tokens.
        sorted_ids.fill_(topk_ids.numel())
        hcu_topk_ids = torch.where(
            topk_ids < 0,
            torch.full_like(topk_ids, invalid_expert),
            topk_ids,
        )
        # LightOp's count/sort scratch overflows for batched decode shapes.
        _hcu_moe_align_block_size_triton(
            hcu_topk_ids,
            num_experts + 1,
            block_size,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
        )
        expert_ids.masked_fill_(expert_ids == invalid_expert, -1)
    elif use_jit_align:
        from sglang.kernels.ops.moe.moe_align import (
            moe_align_block_size as jit_moe_align_block_size,
        )

        jit_moe_align_block_size(
            topk_ids,
            num_experts + 1,
            block_size,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
            cumsum_buffer,
            True,
        )
    # ===== END TO BE REFACTORED ====
    else:
        sgl_moe_align_block_size(
            topk_ids,
            num_experts + 1,
            block_size,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
            cumsum_buffer,
            True,
            ignore_invalid_expert,
        )
    return sorted_ids, expert_ids, num_tokens_post_pad


def hcu_moe_align_block_size(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
    expert_map: Optional[torch.Tensor] = None,
    pad_sorted_ids: bool = False,
    num_token: Optional[int] = None,
    expert_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Aligns the token distribution across experts to be compatible with block
    size for matrix multiplication.

    Note: In the case of expert_parallel, moe_align_block_size initially
    considers all experts as valid and aligns all tokens appropriately.
    Before the function returns it marks the experts_ids that are not in
    the current GPU rank as -1 so the MoE matmuls could skip those blocks.
    This requires the num_experts input arg to be the num global experts.

    Parameters:
    - topk_ids: A tensor of shape [total_tokens, top_k] representing the
        top-k expert indices for each token.
    - block_size: The block size used in block matrix multiplication.
    - num_experts: The total number of experts.
    - expert_map: A tensor of shape [num_experts] that maps the expert index
        from the global space to the local index space of the current
        expert parallel shard. If the expert is not in the current expert
        parallel shard, the mapping is set to -1.
    - pad_sorted_ids: A flag indicating whether the sorted_token_ids length
      should be padded to a multiple of block_size,

    Returns:
    - sorted_token_ids: A tensor containing the sorted token indices according
        to their allocated expert.
    - expert_ids: A tensor indicating the assigned expert index for each block.
    - num_tokens_post_padded: The total number of tokens after padding,
        ensuring divisibility by block_size.

    This function pads the number of tokens that each expert needs to process
    so that it is divisible by block_size.
    Padding ensures that during block matrix multiplication, the dimensions
    align correctly.

    Example:
    Given topk_ids = [[2, 3, 4], [1, 2, 4], [1, 3, 4], [1, 2, 3]],
    block_size = 4, and num_experts = 4:
    - We initially have 12 tokens (after repeating 'top_k' times) and 4 experts,
        with each expert needing to process 3 tokens.
    - As block_size is 4, we pad 1 token for each expert.
    - First, flatten topk_ids to [2, 3, 4, 1, 2, 4, 1, 3, 4, 1, 2, 3].
    - Then append padding tokens [12, 12, 12, 12] for each block.
    - After sorting by expert index, we obtain token_ids
        [3, 6, 9, 12, 0, 4, 10, 12, 1, 7, 11, 12, 2, 5, 8, 12].
        Tokens 12 are non-existent (padding) and are ignored in
        the subsequent matrix multiplication.
    - The padding ensures that the total number of tokens is now divisible
        by block_size for proper block matrix operations.
    """
    if num_token:
        if num_token < block_size:
            max_num_tokens_padded = min(
                topk_ids.numel() * block_size,
                topk_ids.numel() + num_experts * (block_size - 1),
            )
        else:
            max_num_tokens_padded = topk_ids.numel() + num_experts * (block_size - 1)
        sorted_ids = torch.full(
            (max_num_tokens_padded,),
            fill_value=topk_ids.numel(),
            dtype=torch.int32,
            device=topk_ids.device,
        )
    else:
        max_num_tokens_padded = topk_ids.numel() + num_experts * (block_size - 1)
        if pad_sorted_ids:
            max_num_tokens_padded = round_up(max_num_tokens_padded, block_size)
        sorted_ids = torch.empty(
            (max_num_tokens_padded,), dtype=torch.int32, device=topk_ids.device
        )
    max_num_m_blocks = triton.cdiv(max_num_tokens_padded, block_size)
    if expert_map is not None:
        expert_ids = torch.zeros(
            (max_num_m_blocks,), dtype=torch.int32, device=topk_ids.device
        )
    else:
        expert_ids = torch.empty(
            (max_num_m_blocks,), dtype=torch.int32, device=topk_ids.device
        )
    num_tokens_post_pad = torch.empty((1), dtype=torch.int32, device=topk_ids.device)

    if expert_mask is not None:
        _hcu_moe_align_block_size_out(
            topk_ids,
            num_experts,
            block_size,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
            expert_map=expert_map,
            expert_mask=expert_mask,
            num_local_tokens=None,
            is_ep=False,
            is_fuse_fill=True,
        )
    else:
        _hcu_moe_align_block_size_out(
            topk_ids,
            num_experts,
            block_size,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
            expert_map=None,
            expert_mask=None,
            num_local_tokens=None,
            is_ep=False,
            is_fuse_fill=True,
        )
        if expert_map is not None:
            expert_ids = expert_map[expert_ids]

    return sorted_ids, expert_ids, num_tokens_post_pad
