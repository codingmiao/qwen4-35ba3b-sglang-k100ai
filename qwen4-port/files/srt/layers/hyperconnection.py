import os
from typing import Optional

import msgspec
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.srt.layers.hc_mix_triton import (
    fused_hc_mix,
    fused_hc_mix_supported,
    hc_combine_gate,
    hc_combine_norm_gate,
    hc_norm_gate,
    hc_norm_gate_supported,
)


def _hc_mix_fast_nb(hc: int, hs: int) -> int:
    """prefill 用的 mix（_mix_compute_fast）能不能用：能就返回 up 权重拆成的批数，不能返回 0。"""
    for nb in (8, 4, 2):
        if nb % hc == 0 and (hc * hs) % nb == 0 and hs % (hc * hs // nb) == 0:
            return nb
    return 0


# 行数不到这个数就走原来的 _mix_compute（解码不经过这里：16 行以内走融合内核）
_MIX_FAST_MIN_ROWS = 1024


def _mix_compute_fast(
    hyper_input_normed: torch.Tensor,
    input_mix_weight_down_t: torch.Tensor,
    input_mix_weight_up_b: torch.Tensor,
    hc: int,
    hs: int,
) -> torch.Tensor:
    """和 _mix_compute 算的是同一件事（低秩 mix + 对各分支加权平均），只换了两个 GEMM 的干法。
    gfx928 上 F.linear 的 TN 布局对 [M, 8192] x [8192, 256] 这个形状只有 23 TFLOPS（还会多出一个补拷贝内核）；
    把 down 权重预先转成连续的 [hc*hs, lowrank] 再 mm 快一倍，up 权重拆成 nb 批做 bmm 也快一倍多。
    权重是静态的，换布局只做一次（GatedResidual._build_mix_fast_weights）。"""
    nb, R, _ = input_mix_weight_up_b.shape
    h = F.silu(torch.mm(hyper_input_normed, input_mix_weight_down_t) / hc)
    g = torch.bmm(
        h.unsqueeze(0).expand(nb, -1, R), input_mix_weight_up_b
    )  # [nb, M, hc * hs / nb]
    # 拼回 [M, hc, hs]：bmm 的输出是按批摆的，转置以后不连续，reshape 会拷贝一次
    g = torch.sigmoid(g.transpose(0, 1).reshape(-1, hc, hs))
    return (g * hyper_input_normed.unflatten(-1, (hc, hs))).mean(dim=-2)



# 最近一次 combine 留下的东西：(块输出之后的残差, 当时的下一个模块是谁或 None, 归一化结果, 门控)。
# qwen4_exp.py 里 combine 的输出紧接着（相邻两行、同一个张量对象）就进下一个 mix。combine 如果已经认得
# "下一个块是谁"（_next_module），就把下一个 mix 要做的归一化和下一个 combine 要的门控一起算了；
# 下一个 mix 认出是同一个对象、而且就是当时认的那个模块，才直接用。只认对象，不认地址：
# eager 下地址会被别的张量复用，对象不会。
_pending_norm = None


def _set_pending_norm(producer, nxt, out: torch.Tensor, normed, gate) -> None:
    global _pending_norm
    _pending_norm = (producer, nxt, out, normed, gate)


def _take_pending_norm(hyper_input: torch.Tensor):
    """返回 (当时的下一个模块, 归一化结果, 门控)；不是同一个对象就返回 None。"""
    global _pending_norm
    pending = _pending_norm
    _pending_norm = None
    if pending is not None and pending[2] is hyper_input:
        return pending
    return None


def _hc_norm_gate_call_ok(self, t: torch.Tensor, width: int) -> bool:
    """逐次调用的检查：形状是 [rows, width]、行数不超上限、连续、dtype 和两个权重一致。"""
    hc, hs = self.hc_count, self.hidden_size
    return (
        hc_norm_gate_supported(hc, hs, t.shape[0])
        and t.is_cuda
        and t.dim() == 2
        and t.shape[1] == width
        and t.is_contiguous()
        and t.dtype in (torch.bfloat16, torch.float16)
        and self.hc_norm.weight.dtype == t.dtype
        and self.block_inject_weight.weight.dtype == t.dtype
    )

class HyperConnectionConfig(msgspec.Struct, frozen=True):
    hc_count: int = 4
    hidden_size: int = 64
    params_dtype: torch.dtype = torch.bfloat16
    mtp_hc: bool = False
    hc_lowrank: int = 16
    rms_norm_eps: float = 1e-6
    hc_per_branch_norm: bool = False


class GroupedGemmaRMSNorm(nn.Module):
    def __init__(
        self, hidden_size: int, eps: float = 1e-6, group_size: Optional[int] = None
    ):
        super().__init__()
        if group_size is not None and hidden_size % group_size != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by group_size ({group_size})"
            )
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps
        self.group_size = group_size
        self.weight.weight_loader = self._weight_loader
        # The JIT kernel requires group_size to be a multiple of 512; this is
        # init-static, so resolve it once here (device/dtype stay per-call).
        effective_group_size = (
            group_size if group_size is not None else hidden_size
        )
        self._jit_group_size = (
            effective_group_size if effective_group_size % 512 == 0 else None
        )

    def _weight_loader(self, param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
        assert param.size() == loaded_weight.size()
        param.data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self._jit_group_size is not None
            and x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
        ):
            from sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm import (
                grouped_gemma_rmsnorm,
            )

            return grouped_gemma_rmsnorm(
                x, self.weight, self._jit_group_size, self.variance_epsilon
            )
        input_dtype = x.dtype
        x_float = x.float()
        if self.group_size is None:
            variance = x_float.pow(2).mean(dim=-1, keepdim=True)
            x_norm = x_float * torch.rsqrt(variance + self.variance_epsilon)
        else:
            x_grouped = x_float.reshape(
                *x_float.shape[:-1],
                x_float.shape[-1] // self.group_size,
                self.group_size,
            )
            variance = x_grouped.pow(2).mean(dim=-1, keepdim=True)
            x_norm = (
                x_grouped * torch.rsqrt(variance + self.variance_epsilon)
            ).flatten(-2)
        return (x_norm * (1.0 + self.weight.float())).to(input_dtype)


class HyperConnectionBase(nn.Module):
    def __init__(
        self,
        config: HyperConnectionConfig,
        use_mix: bool = True,
        use_combine: bool = True,
        role: Optional[str] = None,
    ):
        super().__init__()

        self.config = config
        self.hc_count = config.hc_count
        if config.mtp_hc and role is not None and "mtp" in role:
            self.hc_count = self.hc_count + 1
        self.hidden_size = config.hidden_size
        self.params_dtype = config.params_dtype

    def mix(self, hyper_input: torch.Tensor):
        assert hyper_input.shape[-1] == self.hc_count * self.hidden_size
        mixed_input = hyper_input.view(
            *hyper_input.shape[:-1], self.hc_count, self.hidden_size
        ).mean(dim=-2)
        return mixed_input, hyper_input

    def combine(
        self, block_output: torch.Tensor, residual: torch.Tensor
    ) -> torch.Tensor:
        assert residual.shape[-1] == self.hc_count * self.hidden_size
        assert block_output.shape[-1] == self.hidden_size
        residual_reshaped = residual.view(
            *residual.shape[:-1], self.hc_count, self.hidden_size
        )
        combined_output = residual_reshaped + block_output.unsqueeze(-2)
        combined_output = combined_output.view(
            *residual.shape[:-1], self.hc_count * self.hidden_size
        )
        return combined_output


class GatedResidual(HyperConnectionBase):
    def __init__(
        self,
        config: HyperConnectionConfig,
        use_mix: bool = True,
        use_combine: bool = True,
        role: Optional[str] = None,
    ):
        super().__init__(config, use_mix, use_combine, role)

        norm_dim = (
            self.config.hidden_size * self.hc_count
            if self.config.hc_per_branch_norm
            else self.config.hidden_size
        )
        norm_group_size = (
            self.config.hidden_size if self.config.hc_per_branch_norm else None
        )
        self.hc_norm = GroupedGemmaRMSNorm(
            norm_dim, eps=self.config.rms_norm_eps, group_size=norm_group_size
        )

        if use_mix:
            self.input_mix_weight_down = nn.Linear(
                self.hidden_size * self.hc_count,
                self.config.hc_lowrank,
                bias=False,
                device=torch.cuda.current_device(),
                dtype=config.params_dtype,
            )
            self.input_mix_weight_up = nn.Linear(
                self.config.hc_lowrank,
                self.hc_count * self.hidden_size,
                bias=False,
                device=torch.cuda.current_device(),
                dtype=config.params_dtype,
            )
            from sglang.srt.environ import envs

            lowrank = self.config.hc_lowrank
            self._jit_mix_ok = (
                envs.SGLANG_HC_MIX_CUDA.get()
                and torch.cuda.is_available()
                # The CuTe split-K pair is tcgen05 (sm_100 family) only; the
                # default-on env must not route Hopper/Ada to it.
                and torch.cuda.get_device_capability()[0] == 10
                and (self.hc_count * self.hidden_size) % 2048 == 0
                and self.hidden_size % 8 == 0
                and lowrank > 0
                and lowrank % 8 == 0
            )
            self._mix_up_weight_padded = None
            # SGLANG_HC_MIX_FAST=0 关掉 prefill 的快速 mix（只作 A/B）
            self._mix_fast_nb = (
                0
                if os.environ.get("SGLANG_HC_MIX_FAST", "1") == "0"
                else _hc_mix_fast_nb(self.hc_count, self.hidden_size)
            )
            self._mix_fast_weights = None

        if use_combine:
            self.block_inject_weight = nn.Linear(
                self.hidden_size * self.hc_count,
                self.hc_count,
                bias=False,
                device=torch.cuda.current_device(),
                dtype=config.params_dtype,
            )
            # The JIT combine kernel requires hidden_size % 8 == 0 and
            # hc_count * hidden_size % 2048 == 0; this is init-static, so
            # resolve it once here (device/dtype stay per-call).
            self._jit_combine_ok = (
                self.hidden_size % 8 == 0
                and (self.hc_count * self.hidden_size) % 2048 == 0
            )
            from sglang.srt.environ import envs

            vecs = self.hc_count * self.hidden_size // 8
            self._split_combine_ok = (
                envs.SGLANG_HC_COMBINE_SPLIT.get()
                and self._jit_combine_ok
                and vecs % (8 * 160) == 0
                and (self.hidden_size // 8) % (vecs // 8) == 0
            )
        # 归一化 + 门控的 Triton 内核（hc_mix_triton.py 末尾）：只管"每个分支各自归一化"的形状，
        # 并且要能 combine（门控权重在这里）。SGLANG_HC_NORM_GATE=0 关掉。
        self._norm_gate_ok = (
            use_combine
            and self.config.hc_per_branch_norm
            and hc_norm_gate_supported(self.hc_count, self.hidden_size, 1)
            and self.hc_norm.weight.numel() == self.hc_count * self.hidden_size
        )
        # 吃我这个 combine 的输出的那个 GatedResidual（mix）。模型不告诉我们是谁，第一次 mix 认领以后才知道。
        # 放在列表里：直接写成属性会被 nn.Module 登记成子模块
        self._next = [None]

        def _mix_compute(
            hyper_input_normed: torch.Tensor,
            input_mix_weight_down: torch.Tensor,
            input_mix_weight_up: torch.Tensor,
            hc: int,
            hs: int,
        ) -> torch.Tensor:
            input_mix_weight = F.silu(
                F.linear(hyper_input_normed, input_mix_weight_down) / hc
            )
            input_mix_weight = F.linear(input_mix_weight, input_mix_weight_up)
            input_mix_weight = torch.sigmoid(input_mix_weight)
            input_mix_weight = input_mix_weight.unflatten(-1, (hc, hs))
            output = (
                input_mix_weight * hyper_input_normed.unflatten(-1, (hc, hs))
            ).mean(dim=-2)
            return output

        def _combine_compute(
            block_output: torch.Tensor,
            residual: torch.Tensor,
            normed_residual: torch.Tensor,
            block_inject_weight: torch.Tensor,
            hc: int,
            hs: int,
        ) -> torch.Tensor:
            R = residual.unflatten(-1, (hc, hs))
            block_inject_weight_out = 2 * torch.sigmoid(
                F.linear(normed_residual, block_inject_weight) / hc
            )
            injection = block_output.unsqueeze(-2) * block_inject_weight_out.unsqueeze(
                -1
            )
            return (R + injection).flatten(-2)

        self._mix_compute = torch.compile(_mix_compute)
        self._combine_compute = torch.compile(_combine_compute)
        self._mix_compute_fast = torch.compile(_mix_compute_fast)

    def _build_mix_fast_weights(self):
        """给 _mix_compute_fast 准备换过布局的权重（每层两份各 4 MB，卡上常驻）。
        权重加载完以后不再变才有意义：之后要是更新了权重，要先把 _mix_fast_weights 置回 None。"""
        with torch.no_grad():
            down = self.input_mix_weight_down.weight.data
            up = self.input_mix_weight_up.weight.data
            nb = self._mix_fast_nb
            down_t = down.t().contiguous()  # [hc * hs, lowrank]
            # up 是 [hc * hs, lowrank]，按输出维度拆成 nb 段：[nb, lowrank, hc * hs / nb]
            up_b = up.view(nb, up.shape[0] // nb, up.shape[1]).transpose(1, 2).contiguous()
        return down_t, up_b
        self._combine_compute = torch.compile(_combine_compute)

    def mix(self, hyper_input: torch.Tensor):
        assert hyper_input.shape[-1] == self.hc_count * self.hidden_size
        if hyper_input.shape[0] == 0:
            mixed_input = hyper_input.new_empty(
                (*hyper_input.shape[:-1], self.hidden_size), dtype=self.params_dtype
            )
            return mixed_input, (hyper_input, hyper_input)

        gate = None
        pending = _take_pending_norm(hyper_input)
        if pending is not None:
            producer, nxt, _, pending_normed, pending_gate = pending
            if nxt is self:
                # 上一个 combine 已经用我的权重把这个张量的归一化和门控算好了
                hyper_input_normed, gate = pending_normed, pending_gate
            else:
                if nxt is None:
                    # 它还不知道下一个块是谁：认领，下一次它的 combine 就一起算了
                    producer._next[0] = self
                else:
                    # 下一个块换了人（不是这个模型的走法），让它忘掉
                    producer._next[0] = None
                pending = None
        if pending is not None:
            pass
        elif self._norm_gate_ok and _hc_norm_gate_call_ok(
            self, hyper_input, self.hc_count * self.hidden_size
        ):
            hyper_input_normed, gate = hc_norm_gate(
                hyper_input,
                self.hc_norm.weight.data,
                self.block_inject_weight.weight.data,
                self.hc_count,
                self.hidden_size,
                self.hc_norm.variance_epsilon,
            )
        elif self.config.hc_per_branch_norm:
            hyper_input_normed = self.hc_norm(hyper_input)
        else:
            hyper_input_normed = self.hc_norm(
                hyper_input.unflatten(-1, (self.hc_count, self.hidden_size))
            ).flatten(-2)
        if (
            self._jit_mix_ok
            and hyper_input_normed.is_cuda
            and hyper_input_normed.dtype in (torch.bfloat16, torch.float16)
            and hyper_input_normed.shape[0] <= 24
        ):
            from sglang.kernels.ops.elementwise.hc_mix import (
                hc_mix,
                permute_pad_up_weight,
            )

            if self._mix_up_weight_padded is None:
                self._mix_up_weight_padded = permute_pad_up_weight(
                    self.input_mix_weight_up.weight, self.hc_count
                )
            mixed_input = hc_mix(
                hyper_input_normed,
                self.input_mix_weight_down.weight.data,
                self._mix_up_weight_padded,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        elif fused_hc_mix_supported(
            hyper_input_normed,
            self.input_mix_weight_down.weight,
            self.input_mix_weight_up.weight,
        ):
            mixed_input = fused_hc_mix(
                hyper_input_normed,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        elif (
            self._mix_fast_nb
            # 行数少了不划算：整条 mix（含归一化）在卡上量过，M=1024 快 15~20%、512 持平、333 慢 7%
            and hyper_input_normed.shape[0] >= _MIX_FAST_MIN_ROWS
            and hyper_input_normed.is_cuda
            and hyper_input_normed.dtype in (torch.bfloat16, torch.float16)
            # 抓解码图的时候不建权重、不走这条路径
            and not torch.cuda.is_current_stream_capturing()
        ):
            if self._mix_fast_weights is None:
                self._mix_fast_weights = self._build_mix_fast_weights()
            mixed_input = self._mix_compute_fast(
                hyper_input_normed,
                self._mix_fast_weights[0],
                self._mix_fast_weights[1],
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        else:
            mixed_input = self._mix_compute(
                hyper_input_normed,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        # 第三项是门控系数（没算就是 None，combine 走原来的路）
        return mixed_input, (hyper_input, hyper_input_normed, gate)

    def combine(self, block_output: torch.Tensor, residuals) -> torch.Tensor:
        hyper_input, hyper_input_normed = residuals[0], residuals[1]
        gate = residuals[2] if len(residuals) > 2 else None
        assert hyper_input.shape[-1] == self.hc_count * self.hidden_size
        assert block_output.shape[-1] == self.hidden_size
        if block_output.shape[0] == 0:
            return hyper_input.to(self.params_dtype)

        if (
            gate is not None
            and self._norm_gate_ok
            and hc_norm_gate_supported(
                self.hc_count, self.hidden_size, block_output.shape[0]
            )
            and _hc_norm_gate_call_ok(self, hyper_input, self.hc_count * self.hidden_size)
            and _hc_norm_gate_call_ok(self, block_output, self.hidden_size)
            and block_output.shape[0] == hyper_input.shape[0]
            and hyper_input_normed.shape == hyper_input.shape
        ):
            nxt = self._next[0]
            if (
                nxt is not None
                and getattr(nxt, "_norm_gate_ok", False)
                and nxt.hc_count == self.hc_count
                and nxt.hidden_size == self.hidden_size
                and nxt.hc_norm.weight.numel() == self.hc_count * self.hidden_size
                and nxt.hc_norm.weight.dtype == block_output.dtype
                and nxt.block_inject_weight.weight.dtype == block_output.dtype
            ):
                # 一个内核：相加 + 输出的归一化 + 下一个块的门控，用的是下一个块（nxt）的权重。
                # 归一化结果留给 nxt.mix；它不认（对象或模块对不上）会自己重算，所以这里认错人也不会算错。
                updated_residuals, normed, next_gate = hc_combine_norm_gate(
                    block_output,
                    hyper_input,
                    gate,
                    nxt.hc_norm.weight.data,
                    nxt.block_inject_weight.weight.data,
                    self.hc_count,
                    self.hidden_size,
                    nxt.hc_norm.variance_epsilon,
                )
                _set_pending_norm(self, nxt, updated_residuals, normed, next_gate)
                return updated_residuals
            # 还不知道下一个块是谁：先只做相加，等下一个 mix 来认领
            updated_residuals = hc_combine_gate(
                block_output, hyper_input, gate, self.hc_count, self.hidden_size
            )
            _set_pending_norm(self, None, updated_residuals, None, None)
            return updated_residuals

        # 门控算好了、但块输出不是内核能读的形状（不连续之类）：上面的内核不读它，走 JIT 的 combine（自己算门控）
        block_output = block_output.contiguous()
        hyper_input = hyper_input.contiguous()
        if (
            self._jit_combine_ok
            and block_output.is_cuda
            and block_output.dtype in (torch.bfloat16, torch.float16)
            and hyper_input.dtype == block_output.dtype
            and hyper_input_normed.dtype == block_output.dtype
            and self.block_inject_weight.weight.dtype == block_output.dtype
        ):
            if self._split_combine_ok and block_output.shape[0] <= 32:
                from sglang.kernels.ops.elementwise.hc_combine import (
                    hc_combine_split,
                )

                return hc_combine_split(
                    block_output,
                    hyper_input,
                    hyper_input_normed,
                    self.block_inject_weight.weight.data,
                    self.hc_count,
                    self.hidden_size,
                )
            from sglang.kernels.ops.elementwise.hc_combine import hc_combine

            return hc_combine(
                block_output,
                hyper_input,
                hyper_input_normed,
                self.block_inject_weight.weight,
                self.hc_count,
                self.hidden_size,
            )

        updated_residuals = self._combine_compute(
            block_output,
            hyper_input,
            hyper_input_normed,
            self.block_inject_weight.weight,
            self.hc_count,
            self.hidden_size,
        ).to(self.params_dtype)
        return updated_residuals


HYPERCONNECTION_CLASS_DICT = {
    "hyperconnection_average": HyperConnectionBase,
    "gated_residual_simple": GatedResidual,
}
