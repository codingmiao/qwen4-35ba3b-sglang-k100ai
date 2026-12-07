#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""prefill 快速 mix（GatedResidual._mix_compute_fast）的自检：数值对得上原路径，而且更快。

移植包把 prefill 路径里 mix 的两个低秩 GEMM 换了干法（down 权重预转成连续的 [hc*hs, lowrank] 再 mm，
up 权重拆成 nb 批做 bmm）。这里拿和真实模型一样的形状（hc=4、hs=2048、lowrank=256），对每个 M 比：
  1) mix() 走快速路径的结果，和原路径（_mix_compute）各自对 fp32 参考的误差在同一水平（bf16 舍入）；
  2) 该走快速路径的行数（≥1024）确实在用（_mix_fast_weights 建出来了），小行数还是走原路径；
  3) 耗时：走快速路径的时候不慢于原路径。
容器内跑：
    PYTHONPATH=<overlay> python3 hc_mix_fast_test.py
退出码：0 = 通过（没有可用显卡时跳过）；1 = 不过；2 = 环境错误。
"""
from __future__ import annotations

import sys
import time

import torch
import torch.nn.functional as F


def ref_mix(x, w_down, w_up, hc):
    hs = x.shape[-1] // hc
    g = torch.sigmoid(F.linear(F.silu(F.linear(x, w_down) / hc), w_up)).unflatten(-1, (hc, hs))
    return (g * x.unflatten(-1, (hc, hs))).mean(-2)


def bench(f, n=40):
    for _ in range(5):
        f()
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(n):
        f()
    torch.cuda.synchronize()
    return (time.time() - t) / n * 1000


def main():
    if not torch.cuda.is_available():
        print("跳过：没有可用的卡")
        return 0
    from sglang.srt.layers import hyperconnection as hc

    if "_mix_compute_fast" not in open(hc.__file__, encoding="utf-8").read():
        print("不过：加载到的 %s 不是移植包里的版本" % hc.__file__)
        return 1
    cfg = hc.HyperConnectionConfig(
        hc_count=4, hidden_size=2048, hc_lowrank=256, hc_per_branch_norm=True
    )
    torch.manual_seed(0)
    mod = hc.GatedResidual(cfg).cuda().to(torch.bfloat16)
    with torch.no_grad():
        for p in mod.parameters():
            p.mul_(0.02)
    x = torch.randn(8192, cfg.hc_count * cfg.hidden_size, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        xf = x.float()
        xn = mod.hc_norm(x).float()
        ref = ref_mix(xn, mod.input_mix_weight_down.weight.float(), mod.input_mix_weight_up.weight.float(), 4)
    print("批数 nb = %d，起用行数 %d" % (mod._mix_fast_nb, hc._MIX_FAST_MIN_ROWS))
    ok = True
    for m, want_fast in ((8192, True), (4096, True), (1024, True), (333, False), (64, False)):
        with torch.no_grad():
            mod._mix_fast_weights = None
            got = mod.mix(x[:m])[0].float()
            built = mod._mix_fast_weights is not None and mod._mix_fast_weights[1].shape[0] == mod._mix_fast_nb
            built = built == want_fast
            old = mod._mix_compute(mod.hc_norm(x[:m]), mod.input_mix_weight_down.weight, mod.input_mix_weight_up.weight, 4, 2048).float()
            t_new = bench(lambda: mod.mix(x[:m]))
            t_old = bench(lambda: mod._mix_compute(mod.hc_norm(x[:m]), mod.input_mix_weight_down.weight, mod.input_mix_weight_up.weight, 4, 2048))
        graphs = torch._dynamo.utils.counters["stats"]["unique_graphs"]
        e_new = (got - ref[:m]).abs().mean().item()
        e_old = (old - ref[:m]).abs().mean().item()
        good = built and graphs > 0 and e_new <= e_old * 1.5 + 1e-4 and (t_new <= t_old * 1.05 or not want_fast)
        ok &= good
        print("M=%5d  mix() %.3f ms（均绝差 %.2e，编译图累计 %d 个）  原路径 %.3f ms（%.2e）  %s" % (
            m, t_new, e_new, graphs, t_old, e_old, "过" if good else "不过"))
    # combine 的兜底路径（不走融合内核时用的 _combine_compute）也得是活的：2026-12-06 出过一次
    # 生成脚本把 self._combine_compute = torch.compile(...) 挪到了 return 后面，这个模型走不到兜底，服务里没暴露
    with torch.no_grad():
        has_cb = hasattr(mod, "_combine_compute")
        if has_cb:
            bo = torch.randn(64, 2048, device="cuda", dtype=torch.bfloat16)
            hi, hin = mod.hc_norm(x[:64]), mod.hc_norm(x[:64])
            cb = mod._combine_compute(bo, hi, hin, mod.block_inject_weight.weight, 4, 2048).float()
            R = hi.float().unflatten(-1, (4, 2048))
            w = 2 * torch.sigmoid(hin.float() @ mod.block_inject_weight.weight.float().t() / 4)
            ref_cb = (R + bo.float().unsqueeze(-2) * w.float().unsqueeze(-1)).flatten(-2)
            e_cb = (cb - ref_cb).abs().mean().item()
            jit = mod.combine(bo, (hi, hin)).float()
            e_jit = (jit - ref_cb).abs().mean().item()
    good = has_cb and e_cb <= e_jit * 1.5 + 1e-4
    ok &= good
    print("combine 兜底 %s（均绝差 %.2e，融合内核 %.2e）" % ("过" if good else "不过", e_cb, e_jit))
    print("hc_mix_fast_test：" + ("通过" if ok else "没过"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
