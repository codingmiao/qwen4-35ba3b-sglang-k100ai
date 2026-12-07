#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""归一化 + 门控内核（hc_mix_triton.py 末尾，hyperconnection.py 里接线）的自检：结果对、接得上、图里一样。

解码时每个 hyper-connection 块两头原来是 JIT 的 grouped_gemma_rmsnorm + hc_combine。移植包换成：
  hc_norm_gate          归一化 + 本块的门控（一个内核）
  hc_combine_gate       相加（门控已经算好）
  hc_combine_norm_gate  相加 + 输出的归一化 + 下一个块的门控（一个内核），用的是**下一个块**的权重，
                       结果留给下一个 mix
combine 自己不知道下一个块是谁：第一次只做相加，下一个 mix 看见是同一个张量对象就来认领，从下一次起
combine 才把归一化和门控一起算了。下一个 mix 每次都核对"是不是当时认的那个模块"，不是就自己重算。
这里验：
  1) 三个内核各自对 fp32 参考；
  2) GatedResidual 接成 attn → mlp → 下一层 attn 的链，对纯 torch 的参考链，并且和原来的 JIT 路径对得上；
  3) 第一个 mix 和"对象没对上"的 mix 走 hc_norm_gate + hc_combine_gate，结果一样；行数超过上限走原路径；
  4) cuda graph：抓进去的链和 eager 逐位相同，重放之间也相同；
  5) 开关：SGLANG_HC_NORM_GATE=0 时回到原路径。

容器内跑；--expect-sha 是 files/srt/layers/hc_mix_triton.py 的 sha256，--expect-sha-hc 是
files/srt/layers/hyperconnection.py 的，用来确认加载的是包里这一份：
    PYTHONPATH=<overlay> python3 hc_norm_gate_test.py --expect-sha <sha256> --expect-sha-hc <sha256>
退出码：0 = 通过（没有可用显卡时跳过）；1 = 不过；2 = 用法 / 环境错误。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import sys
import time

import torch
import torch.nn.functional as F

TOL_ABS = 0.02  # bf16 输出，实测最大偏差 0.004~0.016
TOL_GATE = 1e-3  # 门控在 0~2 之间，实测最大偏差 7e-7（偶尔一个归一化值差一个 bf16 末位时 1.5e-4）
W_SCALE = 0.02  # 归一化权重、门控权重的幅值（真实权重也是这个量级）


def ref_norm_gate(x, w, wg, hc):
    """x [rows, hc*hs] bf16 → (归一化结果 bf16, 门控 fp32 [rows, hc])。和 GatedResidual 的算法一致。"""
    hs = x.shape[-1] // hc
    xg = x.float().unflatten(-1, (hc, hs))
    n = xg * torch.rsqrt(xg.pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + w.float().unflatten(-1, (hc, hs)))
    n = n.flatten(-2).to(x.dtype)
    a = 2.0 * torch.sigmoid((n.float() @ wg.float().T) / hc)
    return n, a


def ref_combine(y, r, a):
    hc, hs = a.shape[-1], y.shape[-1]
    return (r.float().unflatten(-1, (hc, hs)) + a.float()[:, :, None] * y.float()[:, None, :]).flatten(-2).to(r.dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expect-sha")
    ap.add_argument("--expect-sha-hc")
    args = ap.parse_args()
    mod = importlib.import_module("sglang.srt.layers.hc_mix_triton")
    hcm = importlib.import_module("sglang.srt.layers.hyperconnection")
    for name, m, sha in (("hc_mix_triton.py", mod, args.expect_sha), ("hyperconnection.py", hcm, args.expect_sha_hc)):
        got = hashlib.sha256(open(m.__file__, "rb").read()).hexdigest()
        print(f"加载的 {name}：{m.__file__}\n  sha256 {got}")
        if sha and sha != got:
            print("结果： FAIL（加载的不是包里这一份）")
            return 1
    if not torch.cuda.is_available() or torch.version.hip is None:
        print("没有可用的 HIP 显卡，跳过")
        return 0
    failed = False

    def check(ok, msg):
        nonlocal failed
        failed |= not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {msg}")

    dev = torch.device("cuda")
    hc, hs = 4, 2048
    k = hc * hs
    torch.manual_seed(0)
    w = (torch.randn(k, device=dev) * W_SCALE).to(torch.bfloat16)
    wg = (torch.randn(hc, k, device=dev) * W_SCALE).to(torch.bfloat16)

    # 1) 三个内核对 fp32 参考
    for rows in (1, 4, 16, 32):
        x = (torch.randn(rows, k, device=dev)).to(torch.bfloat16)
        y = (torch.randn(rows, hs, device=dev)).to(torch.bfloat16)
        rn, ra = ref_norm_gate(x, w, wg, hc)
        n, a = mod.hc_norm_gate(x, w, wg, hc, hs, 1e-6)
        out = mod.hc_combine_gate(y, x, a, hc, hs)
        check((n.float() - rn.float()).abs().max().item() <= 0.02, f"rows {rows:2d} hc_norm_gate 归一化 max|d| {(n.float() - rn.float()).abs().max().item():.4f}")
        check((a - ra).abs().max().item() <= TOL_GATE, f"rows {rows:2d} hc_norm_gate 门控   max|d| {(a - ra).abs().max().item():.2e}")
        check((out.float() - ref_combine(y, x, ra).float()).abs().max().item() <= TOL_ABS, f"rows {rows:2d} hc_combine_gate        max|d| {(out.float() - ref_combine(y, x, ra).float()).abs().max().item():.4f}")
        o2, n2, a2 = mod.hc_combine_norm_gate(y, x, a, w, wg, hc, hs, 1e-6)
        rn2, ra2 = ref_norm_gate(out, w, wg, hc)
        check(torch.equal(o2, out), f"rows {rows:2d} hc_combine_norm_gate 输出和 hc_combine_gate 逐位相同")
        check((n2.float() - rn2.float()).abs().max().item() <= 0.02, f"rows {rows:2d} hc_combine_norm_gate 归一化 max|d| {(n2.float() - rn2.float()).abs().max().item():.4f}")
        check((a2 - ra2).abs().max().item() <= TOL_GATE, f"rows {rows:2d} hc_combine_norm_gate 门控   max|d| {(a2 - ra2).abs().max().item():.2e}")

    # 2)~5) GatedResidual 接成链：a(attn) → b(mlp) → c(下一层 attn) → d(下一层 mlp)
    cfg = hcm.HyperConnectionConfig(hc_count=hc, hidden_size=hs, hc_lowrank=256, hc_per_branch_norm=True)
    torch.manual_seed(1)
    a, b, c, d = [hcm.GatedResidual(cfg) for _ in range(4)]
    for m in (a, b, c, d):
        m.hc_norm.weight.data = (torch.randn(k, device=dev) * W_SCALE).to(torch.bfloat16)
        m.block_inject_weight.weight.data = (torch.randn(hc, k, device=dev) * W_SCALE).to(torch.bfloat16)
    check(bool(a._norm_gate_ok), "GatedResidual._norm_gate_ok 为真（新路径启用）")

    def chain(x, mods):
        """和 qwen4_exp.py 一样的调用顺序：mix → 块 → combine → 下一个块的 mix → …。块输出用固定函数代替。"""
        h, res = x, None
        h, res = mods[0].mix(x)
        h = mods[0].combine(blk(h, 0), res)
        for i, m in enumerate(mods[1:], 1):
            h, res = m.mix(h)
            h = m.combine(blk(h, i), res)
        return h

    def blk(h, i):
        return torch.tanh(h.float() * (0.5 + 0.1 * i)).to(h.dtype)

    def ref_chain(x, mods):
        h = x
        for i, m in enumerate(mods):
            n, g = ref_norm_gate(h, m.hc_norm.weight, m.block_inject_weight.weight, hc)
            mixed = torch.sigmoid(F.linear(F.silu(F.linear(n, m.input_mix_weight_down.weight) / hc), m.input_mix_weight_up.weight))
            mixed = ((mixed.unflatten(-1, (hc, hs)) * n.unflatten(-1, (hc, hs))).mean(-2)).to(n.dtype)
            y = blk(mixed, i)
            h = ref_combine(y, h, g)
        return h

    def old_chain(x, mods):
        saved = mod._NORM_GATE_ENABLED
        mod._NORM_GATE_ENABLED = False
        try:
            return chain(x, mods)
        finally:
            mod._NORM_GATE_ENABLED = saved

    for m in (a, b, c, d):
        m._next[0] = None
    for rows in (1, 4, 16, 32):
        x = (torch.randn(rows, k, device=dev)).to(torch.bfloat16)
        hcm._pending_norm = None
        # 第一遍：每个块都还不知道下一个是谁，走 hc_norm_gate + hc_combine_gate
        first = chain(x, (a, b, c, d))
        check([m._next[0] is n for m, n in ((a, b), (b, c), (c, d))] == [True, True, True], f"rows {rows:2d} 第一遍链跑完：a、b、c 各自认下了下一个块（b、c、d）")
        # 第二遍起：combine 用下一个块的权重把归一化和门控一起算了
        hcm._pending_norm = None
        new = chain(x, (a, b, c, d))
        check(hcm._pending_norm is not None and hcm._pending_norm[0] is d and hcm._pending_norm[3] is None, f"rows {rows:2d} 第二遍：a、b、c 的 combine 各是一个内核，d 没有下一个块，只做相加")
        hcm._pending_norm = None
        ref = ref_chain(x, (a, b, c, d))
        dn = (new.float() - ref.float()).abs().max().item()
        df = (first.float() - ref.float()).abs().max().item()
        do = (old_chain(x, (a, b, c, d)).float() - ref.float()).abs().max().item()
        check(dn <= max(TOL_ABS, do * 1.5) and df <= max(TOL_ABS, do * 1.5), f"rows {rows:2d} 4 个块的链对参考 max|d|：一个内核 {dn:.4f}，第一次 {df:.4f}，原 JIT 路径 {do:.4f}")
        hcm._pending_norm = None

    # 3) 认领的规矩
    rows = 4
    x = (torch.randn(rows, k, device=dev)).to(torch.bfloat16)
    for m in (a, b, c, d):
        m._next[0] = None
    hcm._pending_norm = None
    h1, res1 = a.mix(x)
    check(len(res1) == 3 and res1[2] is not None and hcm._pending_norm is None, "第一个 mix：残差元组带门控，没有待拿的归一化结果")
    y1 = a.combine(blk(h1, 0), res1)
    pend = hcm._pending_norm
    check(a._next[0] is None and pend is not None and pend[2] is y1 and pend[3] is None, "还不知道下一个块是谁时 combine 只做相加，留下 (…, 输出, None, None)")
    h2, res2 = b.mix(y1)
    check(a._next[0] is b and hcm._pending_norm is None and res2[1] is not None, "下一个 mix（b）认下自己：这次它自己算归一化和门控，a 记住了下一个是 b")
    n_b, g_b = ref_norm_gate(y1, b.hc_norm.weight, b.block_inject_weight.weight, hc)
    check(torch.equal(res2[1], n_b) and (res2[2] - g_b).abs().max().item() <= TOL_GATE, "b 自己算的归一化逐位等于参考、门控对得上")
    y1b = a.combine(blk(h1, 0), res1)
    pend = hcm._pending_norm
    check(pend is not None and pend[1] is b and torch.equal(pend[2], y1), "认领之后的 combine：一个内核，用 b 的权重把归一化和门控一起算了")
    check(torch.equal(pend[3], n_b) and (pend[4] - g_b).abs().max().item() <= TOL_GATE, "留下的归一化和 b 自己算的逐位相同、门控相同")
    h2b, res2b = b.mix(y1b)
    check(hcm._pending_norm is None and res2b[1] is pend[3] and res2b[2] is pend[4] and torch.equal(h2b, h2), "b.mix 认出是同一个对象、而且 a 认的就是自己：直接用，mix 的输出和它自己算时逐位相同")
    # 对象不一样（PLE 那种 combine 之后又生成了新张量）：b 自己算，结果逐位相同
    y1c = a.combine(blk(h1, 0), res1)
    y1d = y1c + 0
    h2d, res2d = b.mix(y1d)
    check(hcm._pending_norm is None and res2d[1] is not None and res2d[1] is not pend[3], "对象不一样（combine 的输出 + 0）：b 不认留下的结果，自己算")
    check(torch.equal(res2d[1], n_b) and torch.equal(h2d, h2), "自己算的归一化、mix 输出都和上面逐位相同")
    # 换了人：a 认的是 b，这次来吃的是 c（中间没有别的 mix）。留下的归一化是按 b 的权重算的，c 不能用：
    # c 自己算，a 忘掉 b。认错人只会慢一步，不会算错
    y1e0 = a.combine(blk(h1, 0), res1)
    check(a._next[0] is b and hcm._pending_norm is not None, "（准备）a 认的是 b，刚留下了一份")
    h2c, res2c = c.mix(y1e0)
    check(a._next[0] is None and res2c[1] is not None and torch.equal(y1e0, y1), "换了人（c 来吃 a 的输出）：c 自己算，a 忘掉了 b")
    n_c, _ = ref_norm_gate(y1c, c.hc_norm.weight, c.block_inject_weight.weight, hc)
    check(torch.equal(res2c[1], n_c), "c 算的是它自己的归一化")
    # a 忘掉 b 之后再 combine：只做相加，留下的没有归一化结果
    y1e = a.combine(blk(h1, 0), res1)
    check(hcm._pending_norm is not None and hcm._pending_norm[3] is None, "a 忘掉 b 之后又只做相加")
    # 连续两次 combine（中间没有 mix）：前一次留的被覆盖，后一次的能被用
    _ = a.combine(blk(h1, 0), res1)
    y1f = a.combine(blk(h1, 0), res1)
    h2f, res2f = b.mix(y1f)
    check(a._next[0] is b and torch.equal(h2f, h2), "连续两次 combine：前一次留的被覆盖，不留旧对象")
    check(torch.equal(chain(x, (a, b, c, d)), chain(x, (a, b, c, d))), "同一个输入跑两遍链，结果逐位相同")
    # 行数超过上限：门控是 None，combine 走原来的路
    x33 = (torch.randn(mod._NORM_GATE_MAX_ROWS + 1, k, device=dev)).to(torch.bfloat16)
    hcm._pending_norm = None
    _, res33 = a.mix(x33)
    check(len(res33) == 3 and res33[2] is None, f"rows {x33.shape[0]}（超过上限 {mod._NORM_GATE_MAX_ROWS}）：门控为 None，combine 走原路径")
    # 块输出不连续：内核不读它，走 JIT 的 combine，结果对得上
    y1nc = torch.empty(rows, hs * 2, dtype=torch.bfloat16, device=dev)[:, ::2]
    y1nc.copy_(blk(h1, 0))
    check(not y1nc.is_contiguous(), "（准备）块输出是隔列取的，不连续")
    hcm._pending_norm = None
    o_nc = a.combine(y1nc, res1)
    o_ref = ref_combine(blk(h1, 0), res1[0], res1[2])
    check(hcm._pending_norm is None and (o_nc.float() - o_ref.float()).abs().max().item() <= TOL_ABS, f"块输出不连续时 combine 走 JIT，对参考 max|d| {(o_nc.float() - o_ref.float()).abs().max().item():.4f}")

    # 4) cuda graph
    x = (torch.randn(4, k, device=dev)).to(torch.bfloat16)
    hcm._pending_norm = None
    eager = chain(x, (a, b, c, d)).clone()
    # 图是在"还没认人"的状态下抓的（和 server 第一次抓解码图一样）：抓图的过程中认下来，抓完的图里每个块两头是 2 个内核
    for m in (a, b, c, d):
        m._next[0] = None
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        hcm._pending_norm = None
        chain(x, (a, b, c, d))
    for m in (a, b, c, d):
        m._next[0] = None
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        hcm._pending_norm = None
        go = chain(x, (a, b, c, d))
    # 认人以后抓的图
    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g2):
        hcm._pending_norm = None
        go2 = chain(x, (a, b, c, d))
    torch.cuda.synchronize()
    reps = []
    for _ in range(3):
        g.replay()
        reps.append(go.clone())
        g2.replay()
        reps.append(go2.clone())
    check(torch.equal(go, eager) and torch.equal(go2, eager) and all(torch.equal(r, eager) for r in reps), "cuda graph：抓图时认人的图、认完人抓的图，都和 eager 逐位相同，三次重放也相同")

    # 参考：一个块两头（mix 的归一化 + combine）在图里的耗时，新路径对 JIT 路径
    def us(fn, n=20):
        with torch.cuda.stream(s):
            fn()
        torch.cuda.synchronize()
        gg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gg):
            for _ in range(n):
                fn()
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(20):
            gg.replay()
        torch.cuda.synchronize()
        return (time.perf_counter() - t) / (20 * n) * 1e6

    x1 = (torch.randn(1, k, device=dev)).to(torch.bfloat16)

    a._next[0] = b

    def ends_new():
        _, r = a.mix(x1)
        return a.combine(x1[:, :hs], r)

    def old_ends():
        saved = mod._NORM_GATE_ENABLED
        mod._NORM_GATE_ENABLED = False
        try:
            return ends_new()
        finally:
            mod._NORM_GATE_ENABLED = saved

    t_new, t_old = us(ends_new), us(old_ends)
    print(f"  参考：rows 1，一个块两头的归一化 + combine 在 cuda graph 里：新 {t_new:.1f} us，原 JIT 路径 {t_old:.1f} us（每步解码 82 个块）")

    # 5) 开关
    saved = mod._NORM_GATE_ENABLED
    mod._NORM_GATE_ENABLED = False
    off = not mod.hc_norm_gate_supported(hc, hs, 1)
    mod._NORM_GATE_ENABLED = saved
    check(off, "SGLANG_HC_NORM_GATE=0 时 hc_norm_gate_supported() 返回 False")
    print("结果：", "FAIL" if failed else "全部通过")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
