#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""少行数 MoE 整块融合（layers/hcu_small_moe.py）的自检：结果对、抓进 cuda graph 也一样、重放可复现。

5 个 Triton 内核（路由 logits → top-k → up → down → 合并）对纯 torch 的 fp32 参考对拍，
行数 1 / 4 / 16、归一 / 不归一都验；再检查抓进 cuda graph 的调用和 eager 逐位相同、图重放之间也逐位相同。
容器内跑；--expect-sha 是 files/srt/layers/hcu_small_moe.py 的 sha256，用来确认加载的是包里这一份：
    PYTHONPATH=<overlay> python3 hcu_small_moe_test.py --expect-sha <sha256>
退出码：0 = 通过（没有可用显卡时跳过）；1 = 不过；2 = 用法 / 环境错误。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import sys

import torch
import torch.nn.functional as F

TOL_ABS = 0.02  # 输出幅值 ~2，bf16 权重的舍入量级；实测最大偏差 0.003~0.007


def ref(x, gate_w, w13, w2, w13s, w2s, sg_w, topk, renorm):
    xf = x.float()
    p = torch.softmax(xf @ gate_w.float().T, -1)
    v, i = torch.topk(p, topk, dim=-1)
    w = v / v.sum(-1, keepdim=True) if renorm else v
    out = torch.zeros_like(xf)
    for r in range(x.shape[0]):
        for k in range(topk):
            e = int(i[r, k])
            gu = w13[e].float() @ xf[r]
            h = F.silu(gu[: gu.shape[0] // 2]) * gu[gu.shape[0] // 2 :]
            out[r] += float(w[r, k]) * (w2[e].float() @ h)
    gus = w13s.float() @ xf.T
    hs = (F.silu(gus[: gus.shape[0] // 2]).T * gus[gus.shape[0] // 2 :].T) @ w2s.float().T
    sg = torch.sigmoid(xf @ sg_w.float())
    return out + sg[:, None] * hs, i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expect-sha")
    args = ap.parse_args()
    mod = importlib.import_module("sglang.srt.layers.hcu_small_moe")
    sha = hashlib.sha256(open(mod.__file__, "rb").read()).hexdigest()
    print(f"加载的 hcu_small_moe.py：{mod.__file__}\n  sha256 {sha}")
    if args.expect_sha and sha != args.expect_sha:
        print("结果： FAIL（加载的不是包里这一份）")
        return 1
    if not torch.cuda.is_available() or torch.version.hip is None:
        print("没有可用的 HIP 显卡，跳过")
        return 0

    dev = torch.device("cuda")
    E, K, HALF, TOPK = 256, 2048, 128, mod.TOPK
    g = torch.Generator(device=dev).manual_seed(7)
    rnd = lambda *s: (torch.randn(*s, generator=g, device=dev) * 0.03).to(torch.bfloat16)
    w13, w2, w13s, w2s = rnd(E, 2 * HALF, K), rnd(E, K, HALF), rnd(2 * HALF, K), rnd(K, HALF)
    gate_w, sg_w = rnd(E, K), rnd(K)
    failed = False

    def run(x, renorm):
        return mod.small_moe_block(x, gate_w, w13, w2, w13s, w2s, sg_w, renorm)

    for renorm in (True, False):
        for rows in (1, 4, 16):
            x = (torch.randn(rows, K, generator=g, device=dev) * 1.0).to(torch.bfloat16)
            rf, ri = ref(x, gate_w, w13, w2, w13s, w2s, sg_w, TOPK, renorm)
            y = run(x, renorm)
            d = (y.float() - rf).abs().max().item()
            amp = rf.abs().max().item()
            ok = d <= TOL_ABS
            failed |= not ok
            print(f"rows {rows:2d} renorm {int(renorm)}: 对 fp32 参考 max|d| {d:.4f}（幅值 {amp:.3f}）{'ok' if ok else 'FAIL'}")

    # cuda graph：抓进去的调用和 eager 逐位相同，重放之间也相同（没有原子加，求和顺序固定）
    x = (torch.randn(16, K, generator=g, device=dev)).to(torch.bfloat16)
    y_eager = run(x, True).clone()
    torch.cuda.synchronize()
    gg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gg):
        y_graph = run(x, True)
    outs = []
    for _ in range(3):
        gg.replay()
        torch.cuda.synchronize()
        outs.append(y_graph.clone())
    same_graph = torch.equal(outs[0], y_eager)
    same_replay = all(torch.equal(o, outs[0]) for o in outs[1:])
    failed |= not (same_graph and same_replay)
    print(f"cuda graph：图内 == eager {'ok' if same_graph else 'FAIL'}；三次重放逐位相同 {'ok' if same_replay else 'FAIL'}")
    print("结果：", "FAIL" if failed else "PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
