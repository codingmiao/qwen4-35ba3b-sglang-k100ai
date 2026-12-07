#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MoE 解码路径两个本地优化的自检（K100_AI / gfx928）：
  1) 精简版 moe_align（moe_align_block_size.py，SGLANG_MOE_ALIGN_LEAN）：每层 9 个内核 -> 2 个；
  2) 激活内核换成 Triton（fused_moe.py，SGLANG_MOE_ACT_TRITON）：sgl_kernel.silu_and_mul 一行一个线程块，
     2048 行 x 128 列要 12 us，换成 16 行一块的 Triton 内核 3.9 us。

检查：
  A) 精简版 moe_align 对原实现逐元素比较（专家数 256、topk 8、块 16 / 64，各种行数、集中路由、负数专家 id，
     sorted_ids 里铺着旧数据），以及抓进 cuda graph 以后换路由重放；
  B) 整层 MoE（outplace_fused_experts，fp32 循环做参考）：两个优化都开 / 都关，各自对参考的误差，
     开着的时候抓进 cuda graph 换路由重放，误差不能变大。

容器内跑；模型目录默认取环境变量 Q4_MODEL_PATH，没有就是 /mydata/models/Qwen4-35B-A3B（只读它的 config.json）。
--expect-sha 是 files/ 里对应文件的 sha256，用来确认测的是包里的版本：
    PYTHONPATH=<overlay> python3 moe_dec_fast_test.py --expect-sha-align <sha> --expect-sha-fm <sha>
退出码：0 = 通过（或在非 HIP 设备上跳过）；1 = 不过；2 = 用法 / 环境错误。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import random
import sys

PKG = "sglang.srt.layers.moe.moe_runner.triton_utils"
REL_ALIGN = "srt/layers/moe/moe_runner/triton_utils/moe_align_block_size.py"
REL_FM = "srt/layers/moe/moe_runner/triton_utils/fused_moe.py"


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(PKG + "." + name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def die_env(msg):
    print("环境错误：" + msg)
    sys.exit(2)


def check(name, ok, detail=""):
    print(("  通过  " if ok else "  没过  ") + name + ("：" + detail if detail else ""))
    return bool(ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expect-sha-align")
    ap.add_argument("--expect-sha-fm")
    ap.add_argument("--kit-dir", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    # 第 B 部分要读模型的 config.json（专家数、中间维），不读权重。目录用 Q4_MODEL_PATH 指定
    ap.add_argument("--model-path", default=os.environ.get("Q4_MODEL_PATH") or "/mydata/models/Qwen4-35B-A3B")
    args = ap.parse_args()
    p_align = os.path.join(args.kit_dir, "files", REL_ALIGN)
    p_fm = os.path.join(args.kit_dir, "files", REL_FM)
    for p, want in ((p_align, args.expect_sha_align), (p_fm, args.expect_sha_fm)):
        got = sha256(p)
        if want and got != want:
            die_env(f"{os.path.basename(p)} 的 sha256 和包里的对不上（{got[:12]} != {want[:12]}）")

    import torch

    if not torch.version.hip:
        print("不是 HIP 设备，跳过")
        return 0
    dev = "cuda"
    torch.manual_seed(0)
    random.seed(0)
    ok_all = True

    # ---------- A) moe_align ----------
    print("[A] 精简版 moe_align 对原实现")
    os.environ["SGLANG_MOE_ALIGN_LEAN"] = "1"
    new = load("mabs_lean_on", p_align)
    os.environ["SGLANG_MOE_ALIGN_LEAN"] = "0"
    old = load("mabs_lean_off", p_align)
    os.environ["SGLANG_MOE_ALIGN_LEAN"] = "1"
    if not (getattr(new, "_HCU_MOE_ALIGN_LEAN", False) and not getattr(old, "_HCU_MOE_ALIGN_LEAN", True)):
        die_env("开关没生效：这张卡不是 HCU，或者 is_hcu() 认不出来")
    E, topk = 256, 8
    st = {"bs": 16, "sent": 0}

    def gen(M, mode, neg_frac):
        if mode == "rand":
            ids = torch.randint(0, E, (M, topk), device=dev, dtype=torch.int32)
        elif mode == "one":
            ids = torch.full((M, topk), random.randrange(E), device=dev, dtype=torch.int32)
        else:  # 只用 3 个专家
            ids = torch.randint(0, 3, (M, topk), device=dev, dtype=torch.int32) * (E // 3)
        if neg_frac:
            m = torch.rand(M, topk, device=dev) < neg_frac
            ids[m] = -random.randrange(1, 100)
        return ids

    def dirty(numel, kind, n):
        # 0 = 旧的合法下标（图重放时真实会这样）1 = 哨兵值 2 = 随机大数 3 = 全 0
        if kind == 0:
            return torch.randint(0, numel, (n,), device=dev, dtype=torch.int32)
        if kind == 1:
            return torch.full((n,), numel, device=dev, dtype=torch.int32)
        if kind == 2:
            return torch.randint(0, 2**31 - 1, (n,), device=dev, dtype=torch.int32)
        return torch.zeros((n,), device=dev, dtype=torch.int32)

    def cmp_sorted(s_ids, e_ids, r):
        # 负数专家 id（哨兵专家）的块：原版把这些 token 的下标留在块里、块标 -1；精简版整块写哨兵值。
        # 所以只在专家号 != -1 的块上比 sorted_ids；另外要求精简版所有 -1 的块整块都是哨兵值。
        bs = st["bs"]
        n = min(s_ids.numel(), r[0].numel())
        nb = min(e_ids.numel(), r[1].numel())
        live = e_ids[torch.arange(n, device=dev) // bs] != -1
        ok_live = torch.equal(s_ids[:n][live], r[0][:n][live])
        ok_dead = bool((s_ids[:n][~live] == st["sent"]).all().item()) if (~live).any() else True
        return ok_live and ok_dead and torch.equal(e_ids[:nb], r[1][:nb])

    cases = bad = 0
    for bs in (16, 64):
        st["bs"] = bs
        for M in (1, 2, 3, 4, 8, 16, 64, 50):
            for mode in ("rand", "one", "few"):
                for neg in (0.0, 0.3, 1.0):
                    if M == 64 and mode != "rand":
                        continue
                    ids = gen(M, mode, neg)
                    numel = ids.numel()
                    st["sent"] = numel
                    r = old.moe_align_block_size(ids, bs, E)
                    for kind in range(4):
                        s_ids = dirty(numel, kind, numel + 300 * 64 + 1024)[: r[0].numel()].clone()
                        e_ids = torch.full_like(r[1], -7)
                        ntp = torch.full_like(r[2], -7)
                        cases += 1
                        if not new._hcu_moe_align_block_size_lean(ids, E + 1, bs, s_ids, e_ids, ntp):
                            bad += 1
                            continue
                        torch.cuda.synchronize()
                        if not (cmp_sorted(s_ids, e_ids, r) and int(ntp.item()) == int(r[2].item())):
                            bad += 1
    ok_all &= check(f"eager {cases} 组逐元素比较", bad == 0, f"不一致 {bad} 组")
    gbad = gcase = 0
    for bs, M in ((16, 1), (16, 4), (16, 16), (64, 1), (64, 16)):
        st["bs"] = bs
        ids = torch.full((M, topk), 7, device=dev, dtype=torch.int32)
        numel = M * topk
        st["sent"] = numel
        r = old.moe_align_block_size(ids, bs, E)
        s_ids = torch.zeros_like(r[0])
        e_ids = torch.full_like(r[1], -7)
        ntp = torch.full_like(r[2], -7)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                s_ids.fill_(0)
                new._hcu_moe_align_block_size_lean(ids, E + 1, bs, s_ids, e_ids, ntp)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            s_ids.fill_(0)
            new._hcu_moe_align_block_size_lean(ids, E + 1, bs, s_ids, e_ids, ntp)
        for _ in range(50):
            ids.copy_(gen(M, "rand", random.choice((0.0, 0.3))))
            rr = old.moe_align_block_size(ids, bs, E)
            g.replay()
            torch.cuda.synchronize()
            gcase += 1
            if not (cmp_sorted(s_ids, e_ids, rr) and int(ntp.item()) == int(rr[2].item())):
                gbad += 1
    ok_all &= check("cuda graph 里换路由重放", gbad == 0, f"{gcase} 次里不一致 {gbad} 次")

    # ---------- B) 整层 MoE ----------
    print("[B] 整层 MoE（fused_experts_impl，Qwen4-35B-A3B TP=4 的形状）对 fp32 参考")
    if not os.path.isdir(args.model_path):
        die_env(f"找不到模型目录 {args.model_path}（--model-path）")
    os.environ["SGLANG_MOE_ALIGN_LEAN"] = "1"
    os.environ["SGLANG_MOE_ACT_TRITON"] = "1"
    fm = load("fused_moe_kit", p_fm)
    if not fm._HCU_ACT_TRITON:
        die_env("激活内核的开关没生效：这张卡不是 HCU，或者 is_hcu() 认不出来")
    if os.path.realpath(fm.fused_experts_impl.__code__.co_filename) != os.path.realpath(p_fm):
        die_env("fused_experts_impl 不是包里 files/ 的那份（被已安装的同名模块抢了先）")
    fm.get_tp_group = lambda: None
    fm.is_allocation_symmetric = lambda: False
    from sglang.srt.runtime_context import publish
    from sglang.srt.server_args import ServerArgs

    publish(ServerArgs(model_path=args.model_path, trust_remote_code=True), role="scheduler")

    state = {"on": True}

    def run(x, tw, ti, on=True):
        # 两个开关都是调用时读的模块级变量，所以同一个模块就能做开 / 关
        state["on"] = on
        fm._HCU_ACT_TRITON = bool(on)
        fm.moe_align_block_size = new.moe_align_block_size if on else old.moe_align_block_size
        return fm.fused_experts_impl(
            x, w1, w2, tw, ti, None, None, False, "silu", True, filter_expert=False
        )

    import torch.nn.functional as F

    K, N = 2048, 128  # Qwen4-35B-A3B 在 TP=4 下的形状：K=隐层，N=每个专家中间维的 1/4
    w1 = (torch.randn(E, 2 * N, K, device=dev) * 0.02).to(torch.bfloat16)
    w2 = (torch.randn(E, K, N, device=dev) * 0.02).to(torch.bfloat16)

    def ref(x, tw, ti):
        xs = x.float()
        out = torch.zeros(xs.shape[0], K, device=dev)
        for m in range(xs.shape[0]):
            for j in range(topk):
                e = int(ti[m, j])
                h = xs[m] @ w1[e, :N].float().t()
                u = xs[m] @ w1[e, N:].float().t()
                out[m] += float(tw[m, j]) * ((F.silu(h) * u) @ w2[e].float().t())
        return out

    def routing(M):
        a, b = torch.topk(torch.softmax(torch.randn(M, E, device=dev), -1), topk, dim=-1)
        return a.to(torch.bfloat16), b.to(torch.int32)

    err_on = err_off = 0.0
    same = 0
    for M in (1, 2, 4, 8, 16):
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        tw, ti = routing(M)
        r = ref(x, tw, ti)
        # 先关后开：关着的时候走的是镜像原样的两个内核
        o_off = run(x, tw, ti, on=False)
        o_on = run(x, tw, ti, on=True)
        torch.cuda.synchronize()
        eo = (o_off.float() - r).abs().max().item()
        en = (o_on.float() - r).abs().max().item()
        err_off = max(err_off, eo)
        err_on = max(err_on, en)
        same += int(torch.equal(o_off, o_on))
    print(f"  （两个优化开 / 关的输出逐位相同的有 {same}/5 组；routing 相同、算式相同，逐位相同是正常的）")

    # 激活内核本身：对 fp32 参考，各种行数、列数不是 2 的幂、抓进 cuda graph
    print("[C] Triton 激活内核（_hcu_silu_and_mul）对 fp32 参考")
    aerr = 0.0
    xbuf = []
    def relerr(o, r):
        # 相对误差：分母取两边绝对值较大的那个（结果在 fp32 里算好才转 bf16，所以只差最后一次舍入）
        d = (o.float() - r).abs()
        return (d / torch.maximum(r.abs(), o.float().abs()).clamp(min=1e-30)).max().item()

    for rows, n in ((1, 128), (8, 128), (2048, 128), (4360, 128), (7, 96), (300, 7), (1, 512)):
        x = torch.randn(rows, 2 * n, device=dev) * 4.0
        xb = x.to(torch.bfloat16)
        o = torch.empty(rows, n, device=dev, dtype=torch.bfloat16)
        o.fill_(123.0)
        fm._hcu_silu_and_mul(xb, o)
        torch.cuda.synchronize()
        r = F.silu(xb[:, :n].float()) * xb[:, n:].float()
        aerr = max(aerr, relerr(o, r))
        xbuf.append((xb, o))
    ok_all &= check("各种形状（行数 1 ~ 4360，列数 7 / 96 / 128 / 512）", aerr <= 2**-7, f"max 相对误差 = {aerr:.2e}（只差最后一次舍入，上限 2^-7 = {2**-7:.2e}）")
    xb, o = xbuf[2]
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fm._hcu_silu_and_mul(xb, o)
    gerr = 0.0
    for _ in range(5):
        o.fill_(123.0)
        xb.copy_((torch.randn_like(xb) * 4.0).to(torch.bfloat16))
        g.replay()
        torch.cuda.synchronize()
        rr = F.silu(xb[:, :128].float()) * xb[:, 128:].float()
        gerr = max(gerr, relerr(o, rr))
    ok_all &= check("cuda graph 里重放（换输入 5 次）", gerr <= 2**-7, f"max 相对误差 = {gerr:.2e}")
    ok_all &= check("两个都关：对 fp32 参考的误差", err_off < 2e-2, f"max|diff| = {err_off:.2e}")
    ok_all &= check("两个都开：误差不变大", err_on <= max(2 * err_off, 1e-3), f"max|diff| 开 {err_on:.2e} / 关 {err_off:.2e}")

    gerr = 0.0
    for M in (1, 4, 16):
        x = torch.zeros(M, K, device=dev, dtype=torch.bfloat16)
        tw = torch.zeros(M, topk, device=dev, dtype=torch.bfloat16)
        ti = torch.zeros(M, topk, device=dev, dtype=torch.int32)
        x.normal_(); a, b = routing(M); tw.copy_(a); ti.copy_(b)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                run(x, tw, ti, on=True)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = run(x, tw, ti, on=True)
        g.replay()
        torch.cuda.synchronize()
        for _ in range(20):
            x.normal_(); a, b = routing(M); tw.copy_(a); ti.copy_(b)
            torch.cuda.synchronize()
            r = ref(x, a, b)
            g.replay()
            torch.cuda.synchronize()
            gerr = max(gerr, (out.float() - r).abs().max().item())
    ok_all &= check("两个都开 + cuda graph 换路由重放", gerr <= max(2 * err_off, 1e-3), f"max|diff| = {gerr:.2e}")

    print("moe_dec_fast_test " + ("通过" if ok_all else "没过"))
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
