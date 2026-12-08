#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PLE 短卷积的 prefill 内核（layers/hc_ple_conv.py + models/qwen4_exp.py 的接线）的自检。

镜像的 extend 路径是「取状态 → 补齐 → scatter → cat → MIOpen 深度卷积 → 转置 → 按行取回 → silu → 加残差 → where」，
移植包换成一个 Triton 内核（外加一个回写状态的小内核）。这里验：
  1) 各种批次（一条占满一块、几条拼成一块、长短差很多、长度不到状态长度 9、夹着长度 0 的请求、
     带不带快照、快照的目的地里有补位的 0 号槽、快照的目的地和工作槽撞上）下，输出和回写以后的状态
     都和原路径的算子**逐位相同**；输出缓冲区先填 NaN，证明每一行都写到了；
  2) 对 fp32 的参照，两边和参照的差相同；
  3) 不该接的情形（开关关掉、权重不是 [C, 1, 抽头数]、权重和输入 dtype 不同、输入是 fp32、输入不连续、残差形状不同、
     残差不连续、状态长度和抽头数 / 膨胀对不上、状态形状不同、通道数不是分块的整数倍、下标是 int32、
     下标条数和行数对不上、状态不在显卡上）返回 None，状态没有被改动；
  4) 接线：qwen4_exp.py 里 forward 先试融合内核、不接再走原路径，解码快路径和 target-verify 不进来；
     开关在子进程里生效；
  5) 参考：一个 8192 token 的块，原路径和融合内核的 GPU 耗时。

容器内跑；--expect-sha 是 files/srt/layers/hc_ple_conv.py 的 sha256，用来确认加载的是包里这一份：
    PYTHONPATH=<overlay> python3 hc_ple_conv_test.py --expect-sha <sha256>
退出码：0 = 通过（没有可用显卡时跳过）；1 = 不过；2 = 用法 / 环境错误。
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys

import torch
import torch.nn.functional as F

C, KTAPS, DIL = 8192, 4, 3
SLEN = (KTAPS - 1) * DIL
NSLOT = 64


def gput(fn, iters=20, reps=5):
    """fn 的 GPU 耗时（cuda event，取 reps 次里最小的）。"""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    best = 1e9
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        best = min(best, s.elapsed_time(e) / iters)
    return best


def orig(x, res, weight, conv_state, lengths, req, off, valid, state_indices, track):
    """qwen4_exp.py 的 Qwen4ExpPLELayer._short_conv（非解码那一段）和 forward 里后面三步，算子照抄。"""
    state = conv_state.index_select(0, state_indices).to(dtype=x.dtype)
    nseq = lengths.shape[0]
    row_width = int(lengths.max())
    padded_seq = x.new_zeros((nseq, row_width, C))
    if nseq == 1 and row_width == x.shape[0]:
        padded_seq[0].copy_(x)
    else:
        padded_seq[req, off] = x
    conv_input = torch.cat([state, padded_seq.transpose(1, 2)], dim=-1)
    conv_output = F.conv1d(conv_input, weight.to(dtype=x.dtype), bias=None, dilation=DIL, groups=C).transpose(1, 2)
    cols = torch.arange(SLEN, device=x.device, dtype=torch.long)

    def gather_at(offsets):
        return conv_input.gather(2, (offsets.unsqueeze(1) + cols.unsqueeze(0)).unsqueeze(1).expand(-1, C, -1))

    conv_state[state_indices] = gather_at(lengths).to(dtype=conv_state.dtype)
    if track is not None:
        conv_state[track[0]] = gather_at(track[1]).to(dtype=conv_state.dtype)
    out = x.new_empty((x.shape[0], C))
    start = 0
    for i, n in enumerate(lengths.tolist()):
        out[start : start + n].copy_(conv_output[i, :n])
        start += n
    out = res + F.silu(out)
    return torch.where(valid.unsqueeze(-1), out, torch.zeros_like(out))


def make_batch(lens, dev):
    """_prepare_ple_batch 的 extend 分支：行按请求依次排，req / token_offsets 用 searchsorted 求。"""
    lengths = torch.tensor(lens, dtype=torch.int64, device=dev)
    pos = torch.arange(sum(lens), device=dev, dtype=torch.long)
    qsl = torch.cat([lengths.new_zeros(1), torch.cumsum(lengths, 0)])
    req = torch.clamp(torch.searchsorted(qsl, pos, right=True) - 1, 0, len(lens) - 1)
    off = pos - qsl.index_select(0, req)
    valid = off < lengths.index_select(0, req)
    return lengths, req, off, valid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expect-sha", default=None)
    a = ap.parse_args()
    if not torch.cuda.is_available():
        print("没有可用的显卡，跳过")
        return 0
    try:
        import sglang.srt.layers.hc_ple_conv as hpc
    except ImportError as e:
        print("环境不对：导入不了 sglang.srt.layers.hc_ple_conv（要在容器里、PYTHONPATH 指向覆盖层）：%s" % e)
        return 2
    path = hpc.__file__
    if a.expect_sha:
        got = hashlib.sha256(open(path, "rb").read()).hexdigest()
        if got != a.expect_sha:
            print("FAIL：加载的 %s 不是包里这一份（sha256 %s…，期望 %s…）" % (path, got[:12], a.expect_sha[:12]))
            return 1
    q4_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "files", "srt", "models", "qwen4_exp.py")
    q4_src = open(q4_path, encoding="utf-8").read()
    import sglang.srt.models.qwen4_exp  # noqa: F401  (接线以后模块要还能导入)
    dev = "cuda"
    failed = []

    def check(name, ok, detail=""):
        print(("  ok   " if ok else "  FAIL ") + "  " + name + (("  " + detail) if detail and not ok else ""), flush=True)
        if not ok:
            failed.append(name)

    print("== 1) 输出和状态回写对原路径逐位相同")
    torch.manual_seed(11)
    weight = torch.randn(C, 1, KTAPS, device=dev, dtype=torch.bfloat16) * 0.3
    # (各条长度, 快照的目的地或 None)
    cases = [
        ([8192], None), ([8192], [17]), ([5000], [17]),
        ([4096, 4096], None), ([4096, 4096], [17, 18]),
        ([1000, 5000, 2192], [17, 18, 19]),
        ([1, 8191], [17, 18]),                 # 长度不到状态长度
        ([4, 0, 8188], [0, 17, 18]),           # 夹着长度 0 的请求（工作槽、快照槽都是 0 号）
        ([3, 5, 9, 8175], [17, 0, 5, 6]),      # 快照目的地里有 0 号槽、也有一条和工作槽撞上
        ([300, 700, 1100, 1512, 2000, 2580], None),
    ]
    for lens, dst in cases:
        rows = sum(lens)
        g = torch.Generator(device=dev).manual_seed(rows * 100 + len(lens))
        x = torch.randn(rows, C, device=dev, dtype=torch.bfloat16, generator=g) * 0.5
        res = torch.randn(rows, C, device=dev, dtype=torch.bfloat16, generator=g) * 0.5
        cs0 = torch.randn(NSLOT, C, SLEN, device=dev, dtype=torch.float32, generator=g)
        cs0[0] = 0  # 0 号槽是补位用的，实际是空的
        lengths, req, off, valid = make_batch(lens, dev)
        # 工作槽：长度 0 的请求映射到 0 号（_prepare_ple_batch 的做法）
        si = torch.randperm(NSLOT - 1, device=dev, generator=g)[: len(lens)] + 1
        si = torch.where(lengths.ne(0), si, torch.zeros_like(si))
        track = None
        if dst is not None:
            # _ple_track_targets：偏移是对齐到块边界以后的长度，再和长度取小
            aligned = torch.tensor([max(0, n - 3) for n in lens], device=dev)
            track = (torch.tensor(dst, device=dev), aligned.clamp(min=0).minimum(lengths))
        cs_a, cs_b = cs0.clone(), cs0.clone()
        ref = orig(x, res, weight, cs_a, lengths, req, off, valid, si, track)
        # 输出缓冲区先填 NaN：有哪一行没写到，和原路径比的时候就会露出来
        real_empty_like = torch.empty_like

        def nan_empty_like(t, **kw):
            o = real_empty_like(t, **kw)
            o.fill_(float("nan"))
            return o

        torch.empty_like = nan_empty_like
        try:
            got = hpc.hc_ple_short_conv(x, res, weight, cs_b, lengths, req, off, si, track, SLEN, DIL)
        finally:
            torch.empty_like = real_empty_like
        torch.cuda.synchronize()
        tag = "lens %-36s 快照 %s" % (str(lens), dst)
        if got is None:
            check(tag + "：融合路径接了", False)
            continue
        same_out = torch.equal(got, ref)
        same_state = torch.equal(cs_a, cs_b)
        check(tag + "：输出逐位相同", same_out, "不同 %d 个，其中 NaN %d 个" % (
            int((got != ref).sum()), int(torch.isnan(got.float()).sum())))
        check(tag + "：回写以后的状态逐位相同", same_state,
              "" if same_state else "不同的槽：%s" % sorted(set((cs_a != cs_b).any(dim=(1, 2)).nonzero().flatten().tolist())))

    print("== 2) 对 fp32 的参照")
    for lens in ([8192], [5000]):
        rows = sum(lens)
        g = torch.Generator(device=dev).manual_seed(rows)
        x = torch.randn(rows, C, device=dev, dtype=torch.bfloat16, generator=g) * 0.5
        res = torch.randn(rows, C, device=dev, dtype=torch.bfloat16, generator=g) * 0.5
        cs0 = torch.randn(NSLOT, C, SLEN, device=dev, dtype=torch.float32, generator=g)
        lengths, req, off, valid = make_batch(lens, dev)
        si = torch.tensor([5], device=dev)
        w32 = weight.to(torch.float32)
        cf = F.conv1d(torch.cat([cs0[5:6], x[None].transpose(1, 2).to(torch.float32)], dim=-1), w32, dilation=DIL, groups=C)
        cf = cf.transpose(1, 2)[0].to(torch.bfloat16).to(torch.float32)
        s32 = (cf * torch.sigmoid(cf)).to(torch.bfloat16).to(torch.float32)
        r32 = (s32 + res.to(torch.float32)).to(torch.bfloat16)
        cs_a, cs_b = cs0.clone(), cs0.clone()
        ref = orig(x, res, weight, cs_a, lengths, req, off, valid, si, None)
        got = hpc.hc_ple_short_conv(x, res, weight, cs_b, lengths, req, off, si, None, SLEN, DIL)
        torch.cuda.synchronize()
        e_ref, e_got = (ref != r32).sum().item(), (got != r32).sum().item()
        check("lens %s：原路径和融合内核对 fp32 参照的差相同（各 %d 个元素，约占 %.2f%%）" % (lens, e_ref, 100.0 * e_ref / r32.numel()),
              e_ref == e_got and torch.equal(ref, got) and 0 < e_ref < 0.001 * r32.numel())

    print("== 3) 不该接的情形返回 None，状态没被改动")
    lens = [3000, 2000]
    rows = sum(lens)
    x = torch.randn(rows, C, device=dev, dtype=torch.bfloat16)
    res = torch.randn_like(x)
    cs = torch.randn(NSLOT, C, SLEN, device=dev)
    snap = cs.clone()
    lengths, req, off, valid = make_batch(lens, dev)
    si = torch.tensor([5, 9], device=dev)
    bad = [
        ("权重是 [C, 抽头数]（二维）", (x, res, weight.view(C, KTAPS), cs, lengths, req, off, si, None, SLEN, DIL)),
        ("权重是 fp32", (x, res, weight.to(torch.float32), cs, lengths, req, off, si, None, SLEN, DIL)),
        ("输入是 fp32", (x.to(torch.float32), res.to(torch.float32), weight.to(torch.float32), cs, lengths, req, off, si, None, SLEN, DIL)),
        ("通道数是 64 的倍数但不是 2048 的倍数", (x[:, :1088].contiguous(), res[:, :1088].contiguous(), weight[:1088], cs[:, :1088].contiguous(), lengths, req, off, si, None, SLEN, DIL)),
        ("输入不连续", (x.t().contiguous().t(), res, weight, cs, lengths, req, off, si, None, SLEN, DIL)),
        ("残差形状不同", (x, res[:100], weight, cs, lengths, req, off, si, None, SLEN, DIL)),
        ("残差不连续", (x, res.t().contiguous().t(), weight, cs, lengths, req, off, si, None, SLEN, DIL)),
        ("状态长度和抽头数对不上", (x, res, weight, cs, lengths, req, off, si, None, SLEN + 1, DIL)),
        ("状态形状不同", (x, res, weight, cs[:, :, :8].contiguous(), lengths, req, off, si, None, 8, DIL)),
        ("下标是 int32", (x, res, weight, cs, lengths, req.to(torch.int32), off, si, None, SLEN, DIL)),
        ("下标条数和行数对不上", (x, res, weight, cs, lengths, req[:-1], off[:-1], si, None, SLEN, DIL)),
        ("状态在 cpu 上", (x, res, weight, cs.cpu(), lengths, req, off, si, None, SLEN, DIL)),
    ]
    for name, args in bad:
        r = hpc.hc_ple_short_conv(*args)
        check(name + "：返回 None", r is None)
    torch.cuda.synchronize()
    check("这些情形下状态都没被改动", torch.equal(cs, snap))
    enabled = hpc.HC_PLE_CONV_ENABLED
    hpc.HC_PLE_CONV_ENABLED = False
    r = hpc.hc_ple_short_conv(x, res, weight, cs, lengths, req, off, si, None, SLEN, DIL)
    check("开关关掉：返回 None", r is None)
    hpc.HC_PLE_CONV_ENABLED = enabled

    print("== 4) 接线")
    check("qwen4_exp.py 里从 hc_ple_conv 导入 hc_ple_short_conv", "from sglang.srt.layers.hc_ple_conv import hc_ple_short_conv" in q4_src)
    i_f = q4_src.index("output = self._fused_short_conv(gated_value, gated_value_normed, forward_batch, batch)")
    i_o = q4_src.index("conv_output = self._short_conv(", i_f)
    i_w = q4_src.index("output = torch.where(", i_o)
    check("forward 里先试融合内核，返回 None 才走原来的 _short_conv → 加残差 → where",
          "if output is None:" in q4_src[i_f:i_o] and i_o - i_f < 140 and i_w - i_o < 500)
    fn = q4_src[q4_src.index("def _fused_short_conv("):]
    fn = fn[: fn.index("\n    def ") if "\n    def " in fn else len(fn)]
    check("_fused_short_conv 里解码快路径、非 extend、行数和长度之和对不上都返回 None，状态回写用 _ple_track_targets",
          "if batch.use_decode_fast_path or not batch.mode.is_extend():" in fn and "if total != x.shape[0]:" in fn
          and "_ple_track_targets(forward_batch, batch)" in fn and "get_req_to_token_pool().short_conv_layer_cache(self.layer_id)" in fn)
    code = ("import sglang.srt.layers.hc_ple_conv as m\n"
            "print(m.HC_PLE_CONV_ENABLED, m.BLOCK_C, m.NUM_WARPS)\n")
    env = dict(os.environ)
    for v, want in (("1", "True"), ("0", "False")):
        e2 = dict(env, SGLANG_HC_PLE_CONV=v)
        p = subprocess.run([sys.executable, "-c", code], env=e2, capture_output=True, text=True)
        out = [l for l in p.stdout.splitlines() if l.strip()]
        check("子进程里 SGLANG_HC_PLE_CONV=%s → 开关 %s" % (v, want), p.returncode == 0 and out and out[0].split()[0] == want,
              (p.stderr or "")[-200:])

    print("== 5) 参考：一个 8192 token 的块（单卡）")
    for lens in ([8192], [1000, 5000, 2192]):
        rows = sum(lens)
        x = torch.randn(rows, C, device=dev, dtype=torch.bfloat16)
        res = torch.randn_like(x)
        cs = torch.randn(NSLOT, C, SLEN, device=dev)
        lengths, req, off, valid = make_batch(lens, dev)
        si = torch.arange(len(lens), device=dev) + 1
        t_o = gput(lambda: orig(x, res, weight, cs, lengths, req, off, valid, si, None), iters=5)
        t_n = gput(lambda: hpc.hc_ple_short_conv(x, res, weight, cs, lengths, req, off, si, None, SLEN, DIL))
        print("  lens %-18s 原路径 %.2f ms → 融合内核 %.2f ms" % (str(lens), t_o, t_n), flush=True)

    print("结果：", "FAIL（%d 项）" % len(failed) if failed else "全部通过")
    for n in failed:
        print("  - " + n)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
