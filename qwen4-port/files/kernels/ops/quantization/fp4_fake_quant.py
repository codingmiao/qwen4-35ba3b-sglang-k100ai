"""Pure-torch FP4 fake quantization for DeepSeek-V4.1.

Indexer values use per-32 UE8M0 scales; compressed KV uses per-16 E4M3 scales.
Both paths round to the E2M1 grid with ties to even.

``fake_quant_compressed_kv`` has a fused Triton path (HIP + Triton, bf16 input).
It is bit-identical to the torch version, including the E4M3FN rounding of the
scale; ``SGLANG_KV_FP4_FAST=0`` selects the torch version (A/B only).
"""

from __future__ import annotations

import os

import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice as _libdevice

    _HAS_TRITON = True
except Exception:  # ImportError, or a triton without the libdevice extension
    triton = None
    tl = None
    _libdevice = None
    _HAS_TRITON = False

FP8_MAX = 448.0
FP4_MAX = 6.0
FP8_BLOCK_SIZE = 32
FP4_BLOCK_SIZE = 32
FP4_AMAX_FLOOR = 6 * 2.0**-126


def ceil_pow2(x: torch.Tensor) -> torch.Tensor:
    """2 ** ceil(log2(x)) for positive fp32 x, computed on the IEEE bits so the
    result is exact at powers of two."""
    bits = x.contiguous().view(torch.int32)
    exponent = ((bits >> 23) & 0xFF) - 127
    has_mantissa = (bits & 0x7FFFFF) != 0
    exponent = exponent + has_mantissa.to(torch.int32)
    return ((exponent + 127) << 23).view(torch.float32)


def block_scale(x: torch.Tensor, block_size: int, fmax: float, amax_floor: float):
    """Per-block ue8m0 scale, as fp32 powers of two, shape [..., N // block_size]."""
    amax = x.float().unflatten(-1, (-1, block_size)).abs().amax(dim=-1)
    amax = amax.clamp_min(amax_floor)
    # The kernel multiplies by the fp32 reciprocal rather than dividing. A Python
    # scalar keeps this free of host tensors, so it can run under CUDA graph capture.
    return ceil_pow2(amax * (1.0 / fmax))


def round_fp4(x: torch.Tensor) -> torch.Tensor:
    """Round fp32 values in [-6, 6] onto the e2m1 grid with round-to-nearest-even."""
    magnitude = x.abs()
    step = torch.where(magnitude < 2.0, 0.5, torch.where(magnitude < 4.0, 1.0, 2.0))
    return torch.round(magnitude / step) * step * torch.sign(x)


def fake_quant_fp4(x: torch.Tensor, block_size: int = FP4_BLOCK_SIZE) -> torch.Tensor:
    """Quantize to fp4 (per-block ue8m0 scale) and back, in x's dtype."""
    scale = block_scale(x, block_size, FP4_MAX, FP4_AMAX_FLOOR)
    scaled = x.float().unflatten(-1, (-1, block_size)) / scale.unsqueeze(-1)
    deq = round_fp4(scaled.clamp(-FP4_MAX, FP4_MAX)) * scale.unsqueeze(-1)
    return deq.flatten(-2).to(x.dtype)


def fake_quant_compressed_kv(x: torch.Tensor) -> torch.Tensor:
    """FP4 round-trip with one E4M3FN scale per 16 compressed-KV elements.

    Round amax / 6 to E4M3 with ties to even, clamping the scale to its
    positive finite range [2**-9, 448]. Zero blocks remain zero.
    """
    if _use_triton_kv_fp4(x):
        return _triton_fake_quant_compressed_kv(x)
    return fake_quant_compressed_kv_torch(x)


_KV_FP4_MIN_SCALE = 2.0**-9
# float32 bits of the constants in torch's fp32 -> e4m3fn conversion (Float8_e4m3fn.h)
_E4M3_DENORM_MAGIC = 141 << 23  # 2**14, added to round the subnormal e4m3 range
_E4M3_NORMAL_MIN = 121 << 23  # float32 bits of 2**-6, the smallest normal e4m3


def _use_triton_kv_fp4(x: torch.Tensor) -> bool:
    """Only the shape Qwen4's compressed K / V has: a 2-D bf16 row-major tensor
    whose last dim is a multiple of 16, on a HIP device. Anything else (and
    ``SGLANG_KV_FP4_FAST=0``) goes through the torch version."""
    return (
        _HAS_TRITON
        and os.environ.get("SGLANG_KV_FP4_FAST", "1") != "0"
        and torch.version.hip is not None
        and x.dim() == 2
        and x.dtype == torch.bfloat16
        and x.is_cuda
        and x.shape[-1] % 16 == 0
        and x.shape[-1] > 0
        and x.stride(1) == 1
    )


@triton.jit
def _fp4_kv_kernel(x_ptr, out_ptr, n_rows, stride_row, D: tl.constexpr, R: tl.constexpr):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    rmask = rows < n_rows
    NB: tl.constexpr = D // 16
    offs = rows[:, None, None] * stride_row + tl.arange(0, NB)[None, :, None] * 16 + tl.arange(0, 16)[None, None, :]
    m = rmask[:, None, None]
    b = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)

    # scale = clamp(amax / 6, 2**-9, 448), rounded to e4m3fn and back to fp32
    amax = tl.max(tl.abs(b), axis=2)
    s = tl.maximum(tl.minimum(amax * 0.16666667163372039794921875, 448.0), 0.001953125)
    sb = s.to(tl.int32, bitcast=True)
    small = sb < (121 << 23)
    # below 2**-6 the e4m3 value is code * 2**-9; adding 2**14 in fp32 rounds s to the
    # nearest multiple of 2**-9 (ties to even), which is the same as rint(s * 512)
    code_small = _libdevice.rint(s * 512.0).to(tl.int32)
    mant_odd = (sb >> 20) & 1
    sb_norm = sb + ((7 - 127) << 23) + 0x7FFFF + mant_odd
    code = tl.where(small, code_small, sb_norm >> 20)
    code = tl.where(code == 0x7F, 0x7E, code)
    # e4m3fn code (no sign bit here: 4 exponent bits then 3 mantissa bits) -> fp32 value, exactly representable
    val_norm = ((((code >> 3) + 120) << 23) | ((code & 7) << 20)).to(tl.float32, bitcast=True)
    scale = tl.where(code < 0x08, code.to(tl.float32) * 0.001953125, val_norm)[:, :, None]

    scaled = tl.minimum(tl.maximum(tl.math.div_rn(b, scale), -6.0), 6.0)
    mag = tl.abs(scaled)
    step = tl.where(mag < 2.0, 0.5, tl.where(mag < 4.0, 1.0, 2.0))
    t = _libdevice.rint(mag / step) * step
    # negative inputs that round to zero come out as -0.0 (round(...) * torch.sign(x)),
    # but an input of -0.0 itself comes out as +0.0 (torch.sign(-0.0) is +0.0)
    sign_bit = tl.where(b < 0.0, -2147483648, 0)
    ts = (t.to(tl.int32, bitcast=True) | sign_bit).to(tl.float32, bitcast=True)
    deq = ts * scale
    tl.store(out_ptr + offs, deq.to(tl.bfloat16), mask=m)


def _triton_fake_quant_compressed_kv(x: torch.Tensor) -> torch.Tensor:
    n_rows, d = x.shape
    x = x.contiguous()
    out = torch.empty_like(x)
    if n_rows == 0:
        return out
    if n_rows <= 64:
        rows_per_program, num_warps = 1, 4
    else:
        rows_per_program, num_warps = 8, 4
    grid = (triton.cdiv(n_rows, rows_per_program),)
    _fp4_kv_kernel[grid](x, out, n_rows, x.stride(0), D=d, R=rows_per_program, num_warps=num_warps)
    return out


def fake_quant_compressed_kv_torch(x: torch.Tensor) -> torch.Tensor:
    """The reference: about fifteen small torch ops per call."""
    blocks = x.float().unflatten(-1, (-1, 16))
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    scale = (amax * (1.0 / FP4_MAX)).clamp(min=2**-9, max=FP8_MAX)
    scale = scale.to(torch.float8_e4m3fn).float()
    scaled = (blocks / scale).clamp(-FP4_MAX, FP4_MAX)
    deq = round_fp4(scaled) * scale
    return deq.flatten(-2).to(x.dtype)
