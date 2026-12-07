#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""top-k / top-p / min-p 采样融合内核（layers/hc_topk_sample.py + sampler.py + sampling_batch_info.py）的自检。

这个模型的请求默认带 top_k 20 / top_p 0.95，采样每步在 eager 下走「排序 62080 → 累加 → 掩码 → multinomial」。
移植包把它换成两个 Triton 内核。这里验：
  1) 各种 top_k / top_p / min_p / 温度下，保留的 token 和原路径逐个相同，概率差很小；
     带 -inf（语法掩码）的行、整行都是 -inf 的行不挂；每块的前 KC 个等于 torch.topk；
  2) 抽 20000 次，各 token 的频率对得上保留分布；
  3) 直接启动（绕过 Triton 的包装）和走包装的结果逐位相同，换了 seed 结果不同；
  4) 接上了：Sampler.forward 非贪心的一步出 int64 的 token id（和原路径同 dtype），在保留集合里；要 logprob、
     sampling mask、确定性推理、sampling_seed、语法约束、top_k > 64、批太大、别的 dtype 时都走原路径；
  5) 主机侧的 top_k 列表 top_ks_cpu：from_schedule_batch 建得对，filter_batch / merge_batch 跟着变；
  6) 开关 SGLANG_HC_TOPK_SAMPLE=0 的子进程里是不开；
  7) 参考：每步的 CPU 耗时，融合内核对原路径。

容器内跑；--expect-sha 是 files/srt/layers/hc_topk_sample.py 的 sha256，用来确认加载的是包里这一份：
    PYTHONPATH=<overlay> python3 topk_sample_test.py --expect-sha <sha256>
退出码：0 = 通过（没有可用显卡时跳过）；1 = 不过；2 = 用法 / 环境错误。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import os
import subprocess
import sys
import time

import torch

V = 62080  # TP=4 时每卡的词表


def torch_support(lg, temps, ks, ps, mps):
    """和 sglang top_k_top_p_min_p_sampling_from_probs_torch 相同的步骤，返回 (下标, 留下的概率)。"""
    x = lg / temps.view(-1, 1)
    probs = torch.softmax(x, dim=-1)
    probs_sort, probs_idx = probs.sort(dim=-1, descending=True)
    probs_sum = torch.cumsum(probs_sort, dim=-1)
    ar = torch.arange(0, probs.shape[-1], device=probs.device).view(1, -1)
    probs_sort[ar >= ks.view(-1, 1)] = 0.0
    probs_sort[(probs_sum - probs_sort) > ps.view(-1, 1)] = 0.0
    if bool((mps > 0).any()):
        thr = probs_sort[:, 0:1] * mps.view(-1, 1)
        probs_sort[probs_sort < thr] = 0.0
    return probs_idx, probs_sort


def kept_ref(ids, w, row):
    """原路径第 row 行留下的 (token id, 归一化概率，在 cpu 上)。"""
    n = int((w[row] > 0).sum())
    p = w[row, :n]
    return ids[row, :n].tolist(), (p / p.sum()).cpu()


def kept_buf(b, row):
    """缓冲区里第 row 行留下的 (token id, 归一化概率，在 cpu 上)。"""
    n = int((b.kv[row] > 0).sum())
    p = b.kv[row, :n]
    return b.ki[row, :n].tolist(), (p / p.sum()).cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expect-sha")
    args = ap.parse_args()
    hts = importlib.import_module("sglang.srt.layers.hc_topk_sample")
    smod = importlib.import_module("sglang.srt.layers.sampler")
    bmod = importlib.import_module("sglang.srt.sampling.sampling_batch_info")
    got = hashlib.sha256(open(hts.__file__, "rb").read()).hexdigest()
    print(f"加载的 hc_topk_sample.py：{hts.__file__}\n  sha256 {got}")
    if args.expect_sha and args.expect_sha != got:
        print("结果： FAIL（加载的不是包里这一份）")
        return 1
    if not torch.cuda.is_available() or torch.version.hip is None:
        print("没有可用的 HIP 显卡，跳过")
        return 0
    failed = False

    def check(ok, msg):
        nonlocal failed
        failed |= not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {msg}", flush=True)

    if not hts.HC_TOPK_SAMPLE_ENABLED:
        print("这台机器上开关是关的（不是 hcu，或 SGLANG_HC_TOPK_SAMPLE=0），跳过")
        return 0
    dev = torch.device("cuda")
    torch.cuda.set_device(0)
    g = torch.Generator(device=dev).manual_seed(1)

    def one(lg, t, k, p, mp, kc=None):
        """一行：融合内核的保留集合对原路径。返回 (是否逐个相同, 归一化概率的最大差)。"""
        ks = torch.tensor([k], dtype=torch.int32, device=dev)
        ps = torch.tensor([p], dtype=torch.float32, device=dev)
        mps = torch.tensor([mp], dtype=torch.float32, device=dev)
        ts = torch.tensor([t], dtype=torch.float32, device=dev).view(-1, 1)
        ref_ids, ref_p = kept_ref(*torch_support(lg, ts, ks, ps, mps), 0)
        kc = kc or (hts.KC_SMALL if k <= hts.KC_SMALL else hts.MAX_KEEP)
        hts.hc_topk_sample(lg, ts, ks, ps, mps, mp > 0, kc)
        my_ids, my_p = kept_buf(buf_for(kc), 0)
        same = my_ids == ref_ids
        return same, (float((my_p - ref_p).abs().max()) if same else 9.0)

    def buf_for(kc):
        """刚用过的那个 KC 的缓冲区（缓冲区按 (卡号, 词表, KC) 记）。"""
        return next(b for key, b in hts._BUFS.items() if key[1:] == (V, kc))

    # 1) 正确性
    lg = torch.randn(1, V, generator=g, device=dev) * 2.0
    cases = [
        (20, 0.95, 0.0, 1.0), (20, 0.95, 0.0, 0.7), (20, 0.95, 0.0, 1.5),
        (5, 1.0, 0.0, 1.0), (1, 1.0, 0.0, 1.0), (20, 0.5, 0.0, 1.0), (20, 1.0, 0.0, 0.2),
        (20, 0.95, 0.05, 1.0), (20, 0.95, 0.3, 1.0), (3, 0.9, 0.2, 1.3), (20, 0.0, 0.0, 1.0),
        (21, 0.95, 0.0, 1.0), (40, 0.9, 0.0, 1.0), (64, 0.99, 0.0, 1.0), (64, 0.95, 0.0, 2.5),
        (64, 1.0, 0.1, 1.0), (20, 1.0, 0.0, 1.0),
    ]
    bad = 0
    dwmax = 0.0
    for k, p, mp, t in cases:
        same, dw = one(lg, t, k, p, mp)
        bad += not same
        dwmax = max(dwmax, dw) if same else dwmax
    check(bad == 0, f"{len(cases)} 组 top_k / top_p / min_p / 温度：保留的 token 和原路径逐个相同，概率最大差 {dwmax:.1e}")
    same, _ = one(lg, 1.0, 20, 0.95, 0.0, kc=hts.MAX_KEEP)
    check(same, "top_k 20 用 64 个候选的内核：结果也相同")
    lgm = lg.clone()
    lgm[0, ::3] = float("-inf")
    same, _ = one(lgm, 1.0, 20, 0.95, 0.0)
    check(same, "带 -inf（语法掩码）的行：保留集合相同")
    lga = torch.full((1, V), float("-inf"), device=dev)
    ts = torch.ones((1, 1), device=dev)
    ks = torch.tensor([20], dtype=torch.int32, device=dev)
    ps = torch.tensor([0.95], device=dev)
    mps = torch.zeros(1, device=dev)
    out = hts.hc_topk_sample(lga, ts, ks, ps, mps, False, hts.KC_SMALL)
    check(int(out[0]) == 0, f"整行都是 -inf：不挂，输出 {int(out[0])}")

    # 每块的前 KC 个 = torch.topk
    ok = True
    for kc in (hts.KC_SMALL, hts.MAX_KEEP):
        hts.hc_topk_sample(lg, ts, torch.tensor([kc], dtype=torch.int32, device=dev), torch.ones(1, device=dev),
                           mps, False, kc)
        b = buf_for(kc)
        for c in range(4):
            seg = lg[0, c * hts.CHUNK:(c + 1) * hts.CHUNK]
            tv, ti = torch.topk(seg, kc)
            ok &= torch.equal(b.cv[0, c], tv) and torch.equal(b.ci[0, c].to(torch.int64), ti + c * hts.CHUNK)
    check(ok, "每块的前 KC 个和 torch.topk 的值、下标都相同（KC=20 / 64，各看前 4 块）")

    # 2) 抽样频率
    N = 20000
    ids, wp = kept_ref(*torch_support(lg, ts, ks, ps, mps), 0)
    hist = {}
    for _ in range(N):
        t_ = int(hts.hc_topk_sample(lg, ts, ks, ps, mps, False, hts.KC_SMALL)[0])
        hist[t_] = hist.get(t_, 0) + 1
    badn = 0
    z = 0.0
    outside = sum(c for t_, c in hist.items() if t_ not in set(ids))
    for tid, wi in zip(ids, wp.tolist()):
        e = wi * N
        d = abs(hist.get(tid, 0) - e)
        z = max(z, d / max(1.0, e ** 0.5))
        badn += d > 6 * max(1.0, e ** 0.5)
    check(badn == 0 and outside == 0, f"抽 {N} 次：{len(ids)} 个 token，频率对保留分布的最大偏离 {z:.1f} 个标准差，集合外 {outside} 次")

    # 3) 直接启动对包装
    def run(seed0):
        hts._NCALL = seed0
        return hts.hc_topk_sample(lg, ts, ks, ps, mps, False, hts.KC_SMALL).clone()

    hts._LAUNCHER.clear()
    hts._DIRECT_OK = True
    a = run(1000)
    direct_used = hts._DIRECT_OK and len(hts._LAUNCHER) == 2 and all(v not in (False, None) for v in hts._LAUNCHER.values())
    hts._DIRECT_OK = False
    b = run(1000)
    hts._DIRECT_OK = True
    check(direct_used, "直接启动用上了（两个内核都记下了启动函数）")
    check(torch.equal(a, b), "同一个 seed：直接启动和走包装的结果相同")
    check(not torch.equal(run(1001), a), "换了 seed 结果不同")

    # 4) 接上了
    SBI = bmod.SamplingBatchInfo
    try:
        from sglang.srt.runtime_context import get_context, get_exec
        from sglang.srt.server_args import ServerArgs

        # 服务是用 sampling_backend=pytorch 起的（见 dcu/start_qwen4.sh），这里照它发布
        get_context().set_server_args(ServerArgs(model_path="dummy", sampling_backend="pytorch"))
        ctx_ok = True
        print(f"  （运行上下文已发布，采样后端 {get_exec().kernel.sampling_backend}）")
    except Exception as ex:  # 发布不了运行上下文：采样后端只能当成 pytorch（下面会说）
        ctx_ok = False
        print(f"  （发布不了运行上下文：{ex!r}）")

    def mkinfo(n, k=20, seed=None, grammars=None, cpu_ks=None):
        return SBI(
            temperatures=torch.ones((n, 1), device=dev),
            top_ps=torch.full((n,), 0.95, device=dev),
            top_ks=torch.full((n,), k, dtype=torch.int32, device=dev),
            min_ps=torch.zeros(n, device=dev),
            is_all_greedy=False,
            is_any_greedy=False,
            need_top_p_sampling=True,
            need_top_k_sampling=True,
            need_min_p_sampling=False,
            vocab_size=V,
            top_ks_cpu=list(cpu_ks) if cpu_ks is not None else [k] * n,
            sampling_seed=seed,
            grammars=grammars,
            device=dev,
        )

    lgb = torch.randn(2, V, generator=g, device=dev) * 2.0
    info = mkinfo(2, 20, cpu_ks=[20, 40])
    info.temperatures = torch.tensor([[1.0], [0.7]], device=dev)
    info.top_ps = torch.tensor([0.95, 0.9], device=dev)
    info.top_ks = torch.tensor([20, 40], dtype=torch.int32, device=dev)
    check(hts.hc_sample_supported(lgb, info), "两条请求（top_k 20 / 40）：supported 为 True")
    info_s = mkinfo(2)
    info_s.device = "cuda"
    check(hts.hc_sample_supported(lgb, info_s), "设备字段是字符串 'cuda'：也认")
    out = hts.hc_sample(lgb, info)
    ref_ids, ref_w = torch_support(lgb, info.temperatures, info.top_ks, info.top_ps, info.min_ps)
    in_set = all(int(out[r]) in kept_ref(ref_ids, ref_w, r)[0] for r in range(2))
    check(out.dtype == torch.int64 and out.shape == (2,) and in_set, "hc_sample：出 int64 [2]，抽到的 token 都在各自的保留集合里")

    class LO:
        pass

    lo = LO()
    lo.next_token_logits = lgb.clone()
    sampler = smod.Sampler.__new__(smod.Sampler)
    sampler._hc_sample_backend_ok = None
    sampler.enable_deterministic = False
    sampler.rl_on_policy_target = None
    sampler.use_ascend_backend = False
    r = sampler.forward(lo, info, False, [], [], None)
    check(r.dtype == torch.int64 and r.shape == (2,), "Sampler.forward：出了 int32 [2]（走的是融合内核）")
    check(sampler._hc_sample_backend_ok is True, "采样后端是 pytorch：_hc_sample_backend_ok 为 True")
    check(sampler._hc_sample(lgb, info, True, False) is None, "要 logprob：走原路径")
    check(sampler._hc_sample(lgb, info, False, True) is None, "要 sampling mask：走原路径")
    check(sampler._hc_sample(lgb, mkinfo(2, seed=torch.tensor([7, 7], device=dev)), False, False) is None, "定了 sampling_seed：走原路径")
    check(sampler._hc_sample(lgb, mkinfo(2, grammars=[None, None]), False, False) is None, "带语法约束：走原路径")
    check(not hts.hc_sample_supported(lgb, mkinfo(65)), "65 行：supported 为 False")
    check(not hts.hc_sample_supported(lgb, mkinfo(2, k=1000)), "top_k 1000：supported 为 False")
    check(not hts.hc_sample_supported(lgb, mkinfo(2, k=-1)), "top_k 是 TOP_K_ALL（-1）：supported 为 False")
    check(not hts.hc_sample_supported(lgb, mkinfo(2, k=1)), "整批都是 top_k 1（贪心）：supported 为 False")
    check(not hts.hc_sample_supported(lgb, mkinfo(4, cpu_ks=[20, 40, 64, 100])), "批里有一条 top_k 100：supported 为 False")
    info_nc = mkinfo(2)
    info_nc.top_ks_cpu = None
    check(not hts.hc_sample_supported(lgb, info_nc), "没有主机侧 top_k 列表（别的代码自己建的 SamplingBatchInfo）：走原路径")
    check(not hts.hc_sample_supported(lgb.float().half(), info), "fp16 的 logits：走原路径")
    check(not hts.hc_sample_supported(lgb[:, :1000], info), "不连续的 logits：走原路径")
    sampler.enable_deterministic = True
    check(sampler._hc_sample(lgb, info, False, False) is None, "确定性推理：走原路径")
    sampler.enable_deterministic = False
    sampler.rl_on_policy_target = "x"
    check(sampler._hc_sample(lgb, info, False, False) is None, "RL on-policy：走原路径")
    sampler.rl_on_policy_target = None
    saved = hts.HC_TOPK_SAMPLE_ENABLED
    hts.HC_TOPK_SAMPLE_ENABLED = False
    check(sampler._hc_sample(lgb, info, False, False) is None, "开关关掉（进程内改）：走原路径")
    hts.HC_TOPK_SAMPLE_ENABLED = saved
    sampler._hc_sample_backend_ok = False
    check(sampler._hc_sample(lgb, info, False, False) is None, "采样后端不是 pytorch：走原路径")
    sampler._hc_sample_backend_ok = None
    check(sampler._hc_sample(lgb, info, False, False) is not None, "都恢复以后：又能走融合内核")

    # 5) top_ks_cpu 的维护
    from sglang.srt.sampling.sampling_params import TOP_K_ALL, SamplingParams

    class Req:
        def __init__(self, k):
            self.sampling_params = SamplingParams(top_k=k, top_p=0.9, temperature=0.7)
            self.custom_logit_processor = None
            self.return_sampling_mask = False
            self.rid = f"r{k}"

    class Batch:
        device = dev

    ba = Batch()
    ba.reqs = [Req(20), Req(40), Req(64), Req(TOP_K_ALL)]
    try:
        x = SBI.from_schedule_batch(ba, V)
        check(x.top_ks_cpu == [20, 40, 64, TOP_K_ALL], "from_schedule_batch：top_ks_cpu = [20, 40, 64, TOP_K_ALL]")
        check(not hts.hc_sample_supported(lgb[:1].expand(4, V).contiguous(), x), "这批里有一条没定 top_k：supported 为 False")
        x.filter_batch([0, 3], torch.tensor([0, 3], device=dev))
        check(x.top_ks_cpu == [20, TOP_K_ALL] and x.top_ks.tolist() == [20, TOP_K_ALL], "filter_batch：列表和 top_ks 一起变")
        y = SBI.from_schedule_batch(ba, V)
        x.merge_batch(y)
        check(x.top_ks_cpu == [20, TOP_K_ALL, 20, 40, 64, TOP_K_ALL], "merge_batch：列表接上了")
        check(x.top_ks.tolist() == x.top_ks_cpu, "merge_batch：列表和 top_ks 逐项相同")
        x.top_ks_cpu = None
        x.merge_batch(y)
        check(x.top_ks_cpu is None, "一边没有列表：合并后也没有")
    except Exception as ex:
        if ctx_ok:
            check(False, f"from_schedule_batch / filter_batch / merge_batch 抛了异常：{ex!r}")
        else:
            check(False, f"from_schedule_batch 抛了异常（没有运行上下文）：{ex!r}")

    # 6) 开关（子进程）
    code = "import sglang.srt.layers.hc_topk_sample as m; print(m.HC_TOPK_SAMPLE_ENABLED)"
    for val, want in (("0", "False"), ("1", "True")):
        env = dict(os.environ, SGLANG_HC_TOPK_SAMPLE=val, PYTHONWARNINGS="ignore")
        p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=600)
        check(p.returncode == 0 and p.stdout.strip().endswith(want), f"SGLANG_HC_TOPK_SAMPLE={val} 的子进程：开关为 {want}")

    sampler.use_ascend_backend = False

    # 7) 参考：每步的 CPU 耗时
    def cpu_us(fn, n=200):
        fn()
        torch.cuda.synchronize()
        best = 1e9
        for _ in range(4):
            t0 = time.perf_counter()
            for _ in range(n):
                fn()
            best = min(best, (time.perf_counter() - t0) / n * 1e6)
            torch.cuda.synchronize()
        return best

    for rows in (1, 4, 8):
        inf = mkinfo(rows)
        lgr = torch.randn(rows, V, generator=g, device=dev) * 2.0
        fused = cpu_us(lambda: hts.hc_sample(lgr, inf))

        def tpath():
            probs = torch.softmax(lgr / inf.temperatures, dim=-1)
            return smod.Sampler._sample_from_probs(sampler, probs, inf, None, False)

        try:
            orig = cpu_us(tpath)
            print(f"  参考：B={rows} 每步的 CPU 耗时，融合内核 {fused:.1f} us，原路径 {orig:.1f} us")
        except Exception as ex:
            print(f"  参考：B={rows} 每步的 CPU 耗时，融合内核 {fused:.1f} us；原路径在这个测试进程里跑不了（{ex!r}）")

    print("结果：", "FAIL" if failed else "全部通过")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
