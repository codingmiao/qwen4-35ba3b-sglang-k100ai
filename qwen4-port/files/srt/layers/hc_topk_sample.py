# -*- coding: utf-8 -*-
"""top-k / top-p / min-p 采样融合内核（移植包加的，gfx928 用）。

采样不在 cuda graph 里，每步由 Sampler.forward 在 eager 下做。这个模型自带 generation_config.json
（temperature 1.0、top_k 20、top_p 0.95），所以请求不带采样参数时也走 top-k / top-p 那条路：
sampler.py 里是「除温度 → softmax → 整行排序（62080 个）→ 累加 → 掩码 → multinomial」，
c1 一步大约 0.63 ms、四十来个内核，全是小内核，耗的是启动开销。

这里换成两个 Triton 内核，和原路径的保留集合逐个相同（概率差在 1e-7 量级），随机数是自己的：
  1) _cand_kernel：每行每块（CH 个词）先找块内前 KC 个，记下块内最大值和块内 exp 的和；
  2) _pick_kernel：每行一个程序，在全部候选里按原路径的规则依次取（先 top-k、再 top-p、再 min-p），
     再按逆累积分布抽一个。
原路径的规则是：按概率从大到小排，下标 ≥ top_k 的丢掉；(前缀和 - 本项) > top_p 的丢掉；
概率 < 最大概率 × min_p 的丢掉。所以保留的一定是排序后的前 max(top_k) + 1 个里的前缀，
候选数够 top_k ≤ KC 时结果和原路径相同。

抽样用的随机数来自 tl.rand(seed, ...)，每步的 seed 由「固定基数 + 步数」得到，不用 torch 的随机数
生成器；基数是固定的（SGLANG_HC_TOPK_SAMPLE_SEED 可以改），相当于服务带着一个固定的随机种子在跑。
定了 sampling_seed（确定性推理）、带语法约束、要 logprob 或 sampling mask 的请求照旧走原路径。

微基准（gfx928 单卡，cuda graph 里的 GPU 耗时，V = 62080，top_k 20）：见 tests/topk_sample_test.py 的参考一节。
SGLANG_HC_TOPK_SAMPLE=0 关掉（只作 A/B）。只在 hcu 上开。
"""
from __future__ import annotations

import logging
import os
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.srt.utils.common import get_bool_env_var, is_hcu

HC_TOPK_SAMPLE_ENABLED = is_hcu() and get_bool_env_var("SGLANG_HC_TOPK_SAMPLE", "true")
MAX_ROWS = 64  # 缓冲区按 64 行准备；批比这大走原路径
MAX_KEEP = 64  # 保留集合最多记这么多（top_k 上限）
KC_SMALL = 20  # 这批最大的 top_k 不超过它时用 20 个候选的内核（64 个的慢 3 倍）
CHUNK = int(os.environ.get("SGLANG_HC_TOPK_SAMPLE_CH", "1024"))  # 每块的词数

logger = logging.getLogger(__name__)
NEGINF = tl.constexpr(float("-inf"))


@triton.jit(do_not_specialize=["V"])
def _cand_kernel(lg_ptr, tp_ptr, cv_ptr, ci_ptr, cm_ptr, cs_ptr, cn_ptr, V, NC: tl.constexpr,
                 CH: tl.constexpr, KC: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // NC
    c = pid % NC
    off = c * CH + tl.arange(0, CH)
    msk = off < V
    x = tl.load(lg_ptr + row.to(tl.int64) * V + off, mask=msk, other=NEGINF).to(tl.float32)
    t = tl.load(tp_ptr + row)
    x = tl.where(t > 0, x / tl.where(t > 0, t, 1.0), x)
    x = tl.where(msk, x, NEGINF)
    mc = tl.max(x, 0)
    sc = tl.sum(tl.where(x == NEGINF, 0.0, tl.exp(x - mc)), 0)
    tl.store(cm_ptr + row * NC + c, mc)
    tl.store(cs_ptr + row * NC + c, sc)
    base = (row * NC + c) * KC
    ar = tl.arange(0, CH)
    it = 0
    top = mc
    while (it < KC) & (top > NEGINF):
        m = tl.max(x, 0)
        j = tl.min(tl.where(x == m, ar, 1 << 30), 0)
        top = m
        tl.store(cv_ptr + base + it, top)
        tl.store(ci_ptr + base + it, (c * CH + j).to(tl.int32))
        x = tl.where(ar == j, NEGINF, x)
        it += 1
    tl.store(cn_ptr + row * NC + c, it)


@triton.jit(do_not_specialize=["seed"])
def _pick_kernel(cv_ptr, ci_ptr, cm_ptr, cs_ptr, cn_ptr, tk_ptr, tp_ptr, mp_ptr, out_ptr,
                 kv_ptr, ki_ptr, seed, NCK: tl.constexpr, NC: tl.constexpr, KC: tl.constexpr,
                 NEED_MINP: tl.constexpr):
    row = tl.program_id(0)
    ar = tl.arange(0, NCK)
    NCK0: tl.constexpr = NC * KC
    inr = ar < NCK0
    v = tl.load(cv_ptr + row * NCK0 + ar, mask=inr, other=NEGINF)
    idx = tl.load(ci_ptr + row * NCK0 + ar, mask=inr, other=0)
    cn = tl.load(cn_ptr + row * NC + ar // KC, mask=inr, other=0)
    v = tl.where((ar % KC) < cn, v, NEGINF)
    arc = tl.arange(0, NC)
    cm = tl.load(cm_ptr + row * NC + arc)
    cs = tl.load(cs_ptr + row * NC + arc)
    m = tl.max(cm, 0)
    S = tl.sum(tl.where(cm == NEGINF, 0.0, tl.exp(cm - m) * cs), 0)
    k = tl.minimum(tl.load(tk_ptr + row).to(tl.int32), KC)
    top_p = tl.load(tp_ptr + row)
    min_p = tl.load(mp_ptr + row)
    kr = tl.arange(0, 64)
    thr = tl.zeros((), dtype=tl.float32) + NEGINF
    keep_v = tl.zeros((64,), dtype=tl.float32)
    keep_i = tl.zeros((64,), dtype=tl.int32)
    cnt = tl.zeros((), dtype=tl.int32)
    cum = tl.zeros((), dtype=tl.float32)
    run = k > 0
    it = 0
    while (it < KC) & run:
        top = tl.max(v, 0)
        j = tl.min(tl.where(v == top, ar, 1 << 30), 0)
        e = tl.where(top == NEGINF, 0.0, tl.exp(top - m))
        thr = tl.where(it == 0, tl.where(NEED_MINP, top + tl.log(min_p), NEGINF), thr)
        add = (top > NEGINF) & (top >= thr)
        addf = add.to(tl.float32)
        keep_v = tl.where((kr == cnt) & add, e, keep_v)
        keep_i = tl.where((kr == cnt) & add, tl.sum(tl.where(ar == j, idx, 0)), keep_i)
        cnt = cnt + add.to(tl.int32)
        cum = cum + e * addf
        run = (cnt < k) & (cum <= top_p * S)
        v = tl.where(ar == j, NEGINF, v)
        it += 1
    # 两个 24 位的随机数拼成一个 48 位的，落在 [0, 1)
    r1 = tl.rand(seed, row * 2)
    r2 = tl.rand(seed, row * 2 + 1)
    u = (r1 + r2 * (2.0**-24)).to(tl.float64)
    u = tl.where(u >= 1.0, u - (2.0**-24), u)
    ck = tl.cumsum(keep_v, 0).to(tl.float64)
    pos = tl.sum(((ck <= u * tl.sum(keep_v, 0).to(tl.float64)) & (kr < cnt)).to(tl.int32), 0)
    pos = tl.minimum(pos, tl.maximum(cnt - 1, 0))
    tok = tl.sum(tl.where(kr == pos, keep_i, 0), 0)
    tl.store(out_ptr + row, tok.to(tl.int64))  # 和原路径一样出 int64
    tl.store(kv_ptr + row * 64 + kr, keep_v)
    tl.store(ki_ptr + row * 64 + kr, keep_i)


class _Buf:
    """一行候选的缓冲区，按 MAX_ROWS 行准备，第一次用到时再分配。"""

    def __init__(self, device, NC, KC):
        self.NC, self.KC = NC, KC
        self.device = device
        self.nck = {kc: triton.next_power_of_2(NC * kc) for kc in (KC_SMALL, MAX_KEEP)}
        self.cv = torch.empty((MAX_ROWS, NC, KC), dtype=torch.float32, device=device)
        self.ci = torch.empty((MAX_ROWS, NC, KC), dtype=torch.int32, device=device)
        self.cm = torch.empty((MAX_ROWS, NC), dtype=torch.float32, device=device)
        self.cs = torch.empty((MAX_ROWS, NC), dtype=torch.float32, device=device)
        self.cn = torch.empty((MAX_ROWS, NC), dtype=torch.int32, device=device)
        self.kv = torch.empty((MAX_ROWS, MAX_KEEP), dtype=torch.float32, device=device)
        self.ki = torch.empty((MAX_ROWS, MAX_KEEP), dtype=torch.int32, device=device)


_BUFS = {}  # (device.index, V, KC) → _Buf
_LAUNCHER = {}  # (内核, 词表, KC, NC, 各指针是否对齐, ...) → (run, function, packed_metadata) 或 False
_DIRECT_OK = True  # 直接启动报过错以后一直是 False
_SEED_BASE = int(os.environ.get("SGLANG_HC_TOPK_SAMPLE_SEED", str(0x5EED)), 0)
_NCALL = 0


def _buf_for(device, V: int, KC: int) -> _Buf:
    key = (device.index, V, KC)
    b = _BUFS.get(key)
    if b is None:
        NC = triton.next_power_of_2(triton.cdiv(V, CHUNK))
        b = _BUFS[key] = _Buf(device, NC, KC)
    return b


def _launch(jitfn, grid0, args, num_warps, key, stream):
    """启动内核。第一次走 Triton 的包装（要编译），同时把它编好的内核记下来；
    以后直接调它底下的启动函数，省掉包装里绑定参数的那几十微秒。直接启动要是报错，就一直退回包装。"""
    global _DIRECT_OK
    ent = _LAUNCHER.get(key)
    if ent is None or not _DIRECT_OK or ent is False:
        k = jitfn[(grid0,)](*args, num_warps=num_warps)
        if ent is None:
            # 这版 Triton 的 hcu 启动器：run(gridX, gridY, gridZ, stream, function, packed_metadata,
            # launch_metadata, enter_hook, exit_hook, *全部参数（constexpr 的也要按位置带上））
            try:
                _LAUNCHER[key] = (k.run, k.function, k.packed_metadata)
            except AttributeError:
                _LAUNCHER[key] = False
        return
    try:
        ent[0](grid0, 1, 1, stream, ent[1], ent[2], None, None, None, *args)
    except (TypeError, AttributeError):
        _DIRECT_OK = False
        logger.warning("hc_topk_sample：直接启动不行，退回 Triton 的包装", exc_info=True)
        jitfn[(grid0,)](*args, num_warps=num_warps)


def hc_topk_sample(logits, temperatures, top_ks, top_ps, min_ps, need_min_p: bool, kc: int):
    """返回这一步每行抽到的 token id（int64，和原路径一样，[B]）；kc 是 20 或 64（不小于这批里最大的 top_k）。"""
    global _NCALL
    B, V = logits.shape
    buf = _BUFS.get((logits.device.index, V, kc))
    if buf is None:
        buf = _buf_for(logits.device, V, kc)
    stream = torch.cuda.current_stream(logits.device).cuda_stream
    need_min_p = bool(need_min_p)
    align = (V, kc, buf.NC) + tuple(int(t.data_ptr() % 16 == 0) for t in (logits, temperatures, top_ks, top_ps, min_ps))
    _launch(_cand_kernel, B * buf.NC,
            (logits, temperatures, buf.cv, buf.ci, buf.cm, buf.cs, buf.cn, V, buf.NC, CHUNK, kc), 1, align, stream)
    out = torch.empty((B,), dtype=torch.int64, device=logits.device)
    _NCALL = (_NCALL + 1) & 0x7FFFFFFF
    _launch(_pick_kernel, B,
            (buf.cv, buf.ci, buf.cm, buf.cs, buf.cn, top_ks, top_ps, min_ps, out, buf.kv, buf.ki,
             (_SEED_BASE + _NCALL) & 0x7FFFFFFF, buf.nck[kc], buf.NC, kc, need_min_p),
            2, align + (int(out.data_ptr() % 16 == 0), need_min_p), stream)
    return out


def hc_sample_supported(logits, sampling_info) -> bool:
    """这一步能不能走融合内核：看批大小、形状、这批里最大的 top_k（≤ 64）。
    这批全是 top_k ≤ 20 的话用 20 个候选的内核，否则用 64 个的。"""
    if not HC_TOPK_SAMPLE_ENABLED:
        return False
    if sampling_info.sampling_seed is not None or sampling_info.grammars is not None:
        return False
    if logits.dim() != 2 or logits.dtype != torch.float32 or not logits.is_contiguous():
        return False
    B, V = logits.shape
    sdev = sampling_info.device
    if isinstance(sdev, str):  # 这个字段有时是字符串 "cuda"，有时是 torch.device
        sdev = torch.device(sdev)
    if sdev.type != logits.device.type or sdev.index not in (None, logits.device.index):
        return False
    if not 0 < B <= MAX_ROWS:
        return False
    ks = sampling_info.top_ks_cpu
    return ks is not None and len(ks) == B and 1 < max(ks) <= MAX_KEEP


def hc_sample(logits, sampling_info) -> Optional[torch.Tensor]:
    """Sampler.forward 里调：返回 int64 [B] 的 token id（和原路径同 dtype）；不适用时返回 None（调用方走原路径）。"""
    try:
        kmax = max(sampling_info.top_ks_cpu)
        return hc_topk_sample(logits, sampling_info.temperatures, sampling_info.top_ks,
                              sampling_info.top_ps, sampling_info.min_ps,
                              sampling_info.need_min_p_sampling, KC_SMALL if kmax <= KC_SMALL else MAX_KEEP)
    except Exception:  # 内核启动不了也不能让服务挂：退回原路径
        logger.warning("hc_topk_sample 出错，这一步走原路径", exc_info=True)
        return None
