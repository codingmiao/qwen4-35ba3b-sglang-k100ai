#!/usr/bin/env python3
"""给 Qwen4-35B-A3B 的 fused_moe_kernel（bf16，E=256，topk=8）在 K100_AI 上扫 Triton 配置。
容器内跑（服务空闲时，单卡）：python3 moe_tune.py <up|down> <out_json> [M 列表，逗号分隔]
只计时两个 GEMM 内核本身（和 fused_moe.py 里的调用参数一致），不改任何已安装文件。"""
import itertools, json, sys, time
import torch, triton, triton.language as tl
from sglang.kernels.ops.moe.fused_moe_triton_kernels import invoke_fused_moe_kernel
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import moe_align_block_size

which, out = sys.argv[1], sys.argv[2]
Ms = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "8192,4096,2048,512,16,4").split(",")]
E, K, NI, TOPK = 256, 2048, 128, 8   # TP=4 后每卡的专家形状: gate_up [E,2*NI,K], down [E,K,NI]
dev = torch.device("cuda")
torch.manual_seed(0)
w1 = (torch.randn(E, 2 * NI, K, device=dev, dtype=torch.bfloat16) * 0.02)
w2 = (torch.randn(E, K, NI, device=dev, dtype=torch.bfloat16) * 0.02)

def setup(M):
    g = torch.Generator(device="cuda"); g.manual_seed(1234 + M)
    # 均匀路由；另留一个偏斜路由（少数专家吃掉大头）看结论是否一致
    ids = torch.rand(M, E, device=dev, generator=g).topk(TOPK, dim=1).indices.to(torch.int32)
    wts = torch.rand(M, TOPK, device=dev, generator=g, dtype=torch.float32)
    c1 = torch.empty(M * TOPK, 2 * NI, device=dev, dtype=torch.bfloat16)
    c2 = torch.empty(M * TOPK, NI, device=dev, dtype=torch.bfloat16)
    c3 = torch.empty(M, TOPK, K, device=dev, dtype=torch.bfloat16)
    return ids, wts, c1, c2, c3

def run(M, cfg, ids, wts, c1, c2, c3):
    s, e, n = moe_align_block_size(ids, cfg["BLOCK_SIZE_M"], E)
    kw = dict(compute_type=tl.bfloat16, use_fp8_w8a8=False, use_int8_w8a8=False, use_int8_w8a16=False,
              use_int4_w4a16=False, per_channel_quant=False, filter_expert=False)
    if which == "up":
        invoke_fused_moe_kernel(torch.empty(M, K, device=dev, dtype=torch.bfloat16), w1, None, c1, None, None, None,
                                wts, ids, s, e, n, False, TOPK, cfg, **kw)
    else:
        invoke_fused_moe_kernel(c2, w2, None, c3, None, None, None, wts, ids, s, e, n, True, 1, cfg, router_topk=TOPK, **kw)

def timeit(M, cfg):
    ids, wts, c1, c2, c3 = setup(M)
    try:
        for _ in range(3): run(M, cfg, ids, wts, c1, c2, c3)
        torch.cuda.synchronize()
    except Exception as ex:
        return None
    ts = []
    for _ in range(3):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(10): run(M, cfg, ids, wts, c1, c2, c3)
        b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b) / 10)
    return sorted(ts)[1]

grid = dict(BLOCK_SIZE_M=[16, 32, 64, 128], BLOCK_SIZE_N=[32, 64, 128, 256], BLOCK_SIZE_K=[32, 64, 128],
            GROUP_SIZE_M=[1, 16, 64], num_warps=[4, 8], num_stages=[2, 3, 4])
keys = list(grid)
res = {}
combos = list(itertools.product(*grid.values()))
t0 = time.time()
default = {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 8}
print("默认配置", {M: round(timeit(M, default) or -1, 3) for M in Ms}, "ms", flush=True)
small = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 1}
print("默认配置(M<=E)", {M: round(timeit(M, small) or -1, 3) for M in Ms}, "ms", flush=True)
for i, c in enumerate(combos):
    cfg = dict(zip(keys, c))
    try:
        ts = {M: timeit(M, cfg) for M in Ms}
    except Exception as ex:
        ts = None
    if ts is None or any(v is None for v in ts.values()):
        continue
    res[json.dumps(cfg)] = ts
    if (i + 1) % 50 == 0:
        print("%d/%d  %.0fs" % (i + 1, len(combos), time.time() - t0), flush=True)
        json.dump(res, open(out, "w"))
json.dump(res, open(out, "w"))
for M in Ms:
    best = sorted(res.items(), key=lambda kv: kv[1][M])[:5]
    print("M=%d 最佳:" % M)
    for k, v in best: print("   %.3f ms  %s" % (v[M], k))
print("done %.0fs" % (time.time() - t0))
