from __future__ import annotations

from typing import Optional, TYPE_CHECKING

import os
import sys

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_FAST_TOPK_SUPPORTED_K = (512, 2048)

# 移植包加的（SGLANG_HC_TOPK_SORT=0 关掉，走原来的路）：top-k 的输出按块下标排成升序。
# 内核在 length > kTopK 时用 atomicAdd 抢位置写结果，同一份输入每跑一遍输出顺序都不一样（fast_topk.cuh
# 的注释写的是 "Output order within a row is unspecified"）。选中的块集合不变，但后面的稀疏注意力是按这个
# 顺序逐个 key 累加的，顺序一变浮点舍入就变：序列超过 512 块（约 2052 个 token）以后，贪心解码每次的结果
# 都不一样，近并列的 token 会翻面（2026-12-07 实测：2049 个 token 以内全命中连发 8 遍逐位相同，2052 起
# 8 遍 8 种；从 2040 起解码，6 遍都在序列长度到 2054 的那一步开始分叉）。
# 每行 k 个 int32 排一个序。不足 k 个时补的 -1 排在最后，和内核在 length <= kTopK 时的输出
# （0..length-1 再补 -1）一致。
# 还有一种顺序管不到的情况（2026-12-07 实测，就是排序以后剩下的那点不可复现）：门槛分数上有并列时，内核从并列的里面
# 随手拿够 k 个（fast_topk.cuh 最后一轮对并列的用 atomicAdd 抢名额）。索引器的分数是 relu 以后的和，短序列（514 块里挑
# 512 块这类）每行有一大堆恰好是 0 的块，门槛正好落在 0 上：2100 个 token 的同一条请求连发 6 遍，第 2 个注意力层有一行
# 6 遍里选到 4 种块，分数逐位相同、后面 42 行和后面所有层跟着变。所以排序这一步顺带把选择也定下来：比门槛高的全要，
# 和门槛相等的按下标从小到大取够 k 个。输出仍然是升序。
_TOPK_SORT = os.environ.get("SGLANG_HC_TOPK_SORT", "1") not in ("0", "false", "False")

# 排查用（SGLANG_HC_TOPK_LOG=1）：行数不超过 16 的调用（单条请求的 extend、解码）每行往 stderr 打一行，
# 看分数、门槛上的并列数、选中的下标。解码在图里跑时 Python 这段不会执行，要看得配 --disable-cuda-graph。
_TOPK_LOG = os.environ.get("SGLANG_HC_TOPK_LOG", "") not in ("", "0", "false", "False")
# 日志管到多少行（默认 16；多行请求的 extend 是几十上百行，要看它就把这个数调大）。
_TOPK_LOG_ROWS = int(os.environ.get("SGLANG_HC_TOPK_LOG_ROWS", "16"))
# 排查用（SGLANG_HC_TOPK_DUMP=<目录>，要和 SGLANG_HC_TOPK_LOG=1 一起用）：同样这些调用把分数整行存成
# <目录>/<序号>.pt（L、sel 选中的下标、sc 分数），逐个对两遍的分数看到底差多少、差在哪一层。
_TOPK_DUMP = os.environ.get("SGLANG_HC_TOPK_DUMP", "")
_dump_n = [0]


def _hc_topk_log(score, row_starts, lengths, indices):
    if score.shape[0] > _TOPK_LOG_ROWS or torch.cuda.is_current_stream_capturing() or torch.cuda.current_device() != 0:
        return
    sc, ix = score.cpu(), indices.cpu().to(torch.int64)
    rs, ls = row_starts.cpu().tolist(), lengths.cpu().tolist()
    for b in range(sc.shape[0]):
        seg, sel = sc[b, rs[b]:rs[b] + ls[b]], ix[b]
        sel = sel[sel >= 0]
        if sel.numel() == 0:
            continue
        thr = seg[sel].min().item()
        print("HC_TOPK R=%d L=%d nsel=%d c=%d t=%d thr=%.9g sc=%.12g ih=%d" % (
            score.shape[0], ls[b], sel.numel(), int((seg > thr).sum()), int((seg == thr).sum()), thr, float(seg.double().sum()),
            int((sel * 131071 % 2147483629).sum() % 2147483629)), file=sys.stderr, flush=True)
        if _TOPK_DUMP:
            torch.save({"R": int(score.shape[0]), "L": int(ls[b]), "sel": sel.clone(), "sc": seg.clone()}, "%s/%06d.pt" % (_TOPK_DUMP, _dump_n[0]))
            _dump_n[0] += 1


@triton.jit
def _hc_topk_fix_kernel(Score, Starts, Lengths, Indices, stride_s, K: tl.constexpr, T: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    st = tl.load(Starts + row).to(tl.int64)
    ln = tl.load(Lengths + row)
    base = Score + row * stride_s + st
    out = Indices + row * K
    cols = tl.arange(0, K)
    ix = tl.load(out + cols)
    # 内核选出来的最低分就是第 k 大的分数（门槛）
    thr = tl.load(base + ix, mask=ix >= 0, other=float("inf"))
    thr = tl.min(thr, axis=0)
    gt = tl.zeros((), dtype=tl.int32)
    eq = tl.zeros((), dtype=tl.int32)
    for off in range(0, ln, T):
        o = off + tl.arange(0, T)
        s = tl.load(base + o, mask=o < ln, other=float("-inf"))
        gt += tl.sum((s > thr).to(tl.int32), axis=0)
        eq += tl.sum((s == thr).to(tl.int32), axis=0)
    need = K - gt
    if (need <= 0) | (eq == need):
        # 门槛上没有要挑的（并列的要么全选、要么全不选）：选中的集合已经是定的，只把下标排成升序
        key = tl.sort(tl.where(ix < 0, 2147483647, ix), dim=0)
        tl.store(out + cols, tl.where(key == 2147483647, -1, key))
    else:
        # 门槛上有并列：重新选一遍——比门槛高的全要，和门槛相等的按下标从小到大取够 k 个，结果天然是升序
        r = tl.zeros((), dtype=tl.int32)
        c = tl.zeros((), dtype=tl.int32)
        for off in range(0, ln, T):
            o = off + tl.arange(0, T)
            s = tl.load(base + o, mask=o < ln, other=float("-inf"))
            iseq = s == thr
            tie = iseq.to(tl.int32)
            ch = ((s > thr) | (iseq & (r + tl.cumsum(tie, axis=0) <= need))).to(tl.int32)
            pos = c + tl.cumsum(ch, axis=0) - 1
            tl.store(out + pos, o, mask=(ch > 0) & (pos < K))
            r += tl.sum(tie, axis=0)
            c += tl.sum(ch, axis=0)


def _hc_sort_rows(score, row_starts, lengths, indices: torch.Tensor) -> torch.Tensor:
    """把 fast_topk 的结果定成一种：每行是 [row_start, row_start + length) 里分数最大的 k 个（分数并列时下标小的优先），
    下标排成升序、-1 排最后。原地改，k 必须是 2 的幂。"""
    k = indices.shape[1]
    if indices.shape[0] == 0:
        return indices
    if k & (k - 1):
        raise ValueError(f"top-k 下标排序要求 k 是 2 的幂，现在是 {k}")
    # 扫分数的分块按长度挑（容器里抓图计时的结果，us / 次调用：短序列 T=1024 是 9，2048 是 11；
    # 64k 上下文 T=4096 / 8 warp 是 16，2048 / 4 warp 是 19）。只看形状，不同步，图里也能用。
    width = score.shape[1]
    blk, warps = (1024, 4) if width <= 1024 else ((2048, 4) if width <= 8192 else (4096, 8))
    _hc_topk_fix_kernel[(indices.shape[0],)](
        score, row_starts, lengths, indices, score.stride(0), K=k, T=blk, num_warps=warps)
    return indices


# ---------------------------------------------------------------------------
# 排查用（SGLANG_HC_OPTRACE=<目录>，默认不开）：给 0 号卡的调度进程挂一个算子级追踪，找"同一个请求跑两遍，
# 第一个输出不一样的算子"。<目录>/on 这个文件存在时开始记；on 文件删掉以后再有调用（或者记满 6 万个调用）就存成
# <目录>/trace_<序号>.pt 然后停，要再记就再建一次 on 文件。记的是每个 aten 算子和每个 Triton 内核调用时，进出张量的指纹
# （把 bit 模式当整数求和，结果和归约顺序无关）。只适合调试启动（关图），每个算子多一次同步，很慢。
# ---------------------------------------------------------------------------
_OPTRACE = os.environ.get("SGLANG_HC_OPTRACE", "")


def _hc_tensor_fp(t):
    x = t.detach()
    n = x.numel()
    if n == 0 or n > (1 << 24):
        return n
    if x.dtype in (torch.bfloat16, torch.float16):
        v = x.view(torch.int16).to(torch.int64) & 65535
    elif x.dtype == torch.float32:
        v = x.view(torch.int32).to(torch.int64) & 4294967295
    elif x.dtype in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64, torch.bool):
        v = x.reshape(-1).to(torch.int64) & 4294967295
    else:
        return n
    v = v.reshape(-1)
    return (n, int(v.sum()), int((v * 1000003 + 7).sum()))


def _hc_flat(o, acc):
    if torch.is_tensor(o):
        acc.append(_hc_tensor_fp(o))
    elif isinstance(o, (list, tuple)):
        for e in o:
            _hc_flat(e, acc)
    elif isinstance(o, dict):
        for k in o:
            _hc_flat(o[k], acc)
    return acc


def _hc_install_optrace():
    try:
        from torch.utils._python_dispatch import TorchDispatchMode
    except Exception as e:  # pragma: no cover
        print("HC_OPTRACE 装不上：%r" % (e,), file=sys.stderr, flush=True)
        return

    class _Trace(TorchDispatchMode):
        def __init__(self):
            self.n = 0
            self.rec = None
            self.k = 0

        def add(self, name, fin, fout):
            if self.rec is not None:
                self.rec.append((name, tuple(fin), tuple(fout)))
                if len(self.rec) >= 60000:
                    self.dump()

        def arm(self):
            self.n += 1
            if self.n & 255 == 0:
                on = os.path.exists(os.path.join(_OPTRACE, "on"))
                if self.rec is None and on:
                    self.rec = []
                    print("HC_OPTRACE 开始记", file=sys.stderr, flush=True)
                elif self.rec is not None and not on:
                    self.dump()
            return self.rec is not None

        def dump(self):
            if self.rec:
                torch.save(self.rec, os.path.join(_OPTRACE, "trace_%d.pt" % self.k))
                print("HC_OPTRACE 存了 %d 条 → trace_%d.pt" % (len(self.rec), self.k), file=sys.stderr, flush=True)
                self.k += 1
            self.rec = None

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            on = self.arm()
            if not on:
                return func(*args, **kwargs)
            fin = _hc_flat(args, []) + _hc_flat(kwargs, [])
            out = func(*args, **kwargs)
            self.add(str(func), fin, _hc_flat(out, []))
            return out

    tr = _Trace()
    tr.__enter__()
    try:
        from triton.runtime.jit import JITFunction
        _run = JITFunction.run

        def run(self, *args, **kwargs):
            on = tr.arm()
            if not on:
                return _run(self, *args, **kwargs)
            fin = _hc_flat(args, []) + _hc_flat(kwargs, [])
            out = _run(self, *args, **kwargs)
            tr.add("T:" + self.fn.__name__, fin, _hc_flat(out, []))
            return out

        JITFunction.run = run
    except Exception as e:  # pragma: no cover
        print("HC_OPTRACE Triton 钩子装不上：%r" % (e,), file=sys.stderr, flush=True)
    print("HC_OPTRACE 已装", file=sys.stderr, flush=True)


if _OPTRACE and torch.cuda.is_available() and torch.cuda.current_device() == 0:
    _hc_install_optrace()


@cache_once
def _jit_fast_topk_module(topk: int) -> Module:
    """Compile and cache the JIT fast top-k module for a given k."""
    # Checks on the compile key live here, not in `fast_topk`: `cache_once`
    # keys on `topk`, so this runs once per specialisation.
    if topk not in _FAST_TOPK_SUPPORTED_K:
        raise RuntimeError(
            f"Unsupported topk {topk}. Supported: {_FAST_TOPK_SUPPORTED_K}"
        )
    args = make_cpp_args(topk, is_arch_support_pdl())
    return load_jit(
        "fast_topk",
        *args,
        cuda_files=["elementwise/fast_topk.cuh"],
        cuda_wrappers=[("fast_topk", f"FastTopKKernel<{args}>::run")],
    )


def fast_topk(
    score: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    row_starts: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Per-row top-k selection over a fp32 score matrix.

    Row b selects the `topk` largest values in
    ``score[b, row_starts[b] : row_starts[b] + lengths[b]]`` and returns their
    indices relative to ``row_starts[b]``. Slots beyond ``lengths[b]`` are -1.
    Output order within a row is unspecified (atomic collection order),
    unless ``SGLANG_HC_TOPK_SORT`` is on (default): then each row is sorted
    ascending with the -1 padding last; ties at the k-th value are broken
    by lowest index.

    Parameters
    ----------
    score      : CUDA fp32 tensor [B, L]
    lengths    : CUDA int32 tensor [B]
    topk       : number of indices per row; 512 or 2048
    row_starts : optional CUDA int32 tensor [B]; defaults to zeros

    Returns
    -------
    CUDA int32 tensor [B, topk]
    """
    batch = score.shape[0]
    if row_starts is None:
        row_starts = torch.zeros(batch, dtype=torch.int32, device=score.device)
    indices = score.new_empty((batch, topk), dtype=torch.int32)

    module = _jit_fast_topk_module(topk)
    module.fast_topk(score, row_starts, indices, lengths)
    if _TOPK_SORT:
        indices = _hc_sort_rows(score, row_starts, lengths, indices)
    if _TOPK_LOG:
        _hc_topk_log(score, row_starts, lengths, indices)
    return indices
