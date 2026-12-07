#!/usr/bin/env python3
"""从调参结果里选配置，写出 sglang 能读的配置文件。
用法: python3 -I moe_pick.py <up.json> <down.json> <输出目录> <device_name> [N=128]
规则：每个 M 选 up 最快的配置；down 在 BLOCK_SIZE_M 相同的配置里选最快的（sglang 要求两者一致）。
小 M（16）在调参器里量不准（对齐开销占主导），保持 sglang 内置的小 M 默认配置，decode 走的就是它。"""
import json, os, sys
up, down, outdir, dev = sys.argv[1:5]
N = sys.argv[5] if len(sys.argv) > 5 else "128"
U = {json.dumps(json.loads(k), sort_keys=True): v for k, v in json.load(open(up)).items()}
D = {json.dumps(json.loads(k), sort_keys=True): v for k, v in json.load(open(down)).items()}
def log_default(path):
    """调参日志第一行"默认配置 {M: ms}"是 sglang 内置默认配置的耗时"""
    import re
    ln = [l for l in open(path) if l.startswith("默认配置 {")][0]
    return {k: float(v) for k, v in re.findall(r"(\d+): ([\d.]+)", ln)}
UD, DD = log_default(up.replace(".json", ".log")), log_default(down.replace(".json", ".log"))
small = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 1}
Ms = sorted(next(iter(U.values())), key=int)
res_up, res_down = {}, {}
for M in Ms:
    if int(M) <= 16:
        continue  # 小 M 用内置默认，见文件头
    bu = min(U, key=lambda c: U[c][M])
    cands = [c for c in D if json.loads(c)["BLOCK_SIZE_M"] == json.loads(bu)["BLOCK_SIZE_M"]]
    bd = min(cands, key=lambda c: D[c][M])
    bd_any = min(D, key=lambda c: D[c][M])
    d0, u0, d1, u1 = DD[M], UD[M], D[bd][M], U[bu][M]
    res_up[int(M)], res_down[int(M)] = json.loads(bu), json.loads(bd)
    print("M=%-5d up 默认 %7.3f → %7.3f ms  %s" % (int(M), u0, u1, bu))
    print("        down 默认 %7.3f → %7.3f ms  %s%s" % (d0, d1, bd, "" if bd == bd_any else "  (不限 BM 可到 %.3f)" % D[bd_any][M]))
    print("        每层省 %.3f ms → 40 层 %.1f ms（每块 8192 token，8 块 65k 输入省 %.1f s）" % (u0 + d0 - u1 - d1, 40 * (u0 + d0 - u1 - d1), 8 * 40 * (u0 + d0 - u1 - d1) / 1e3))
res_up[16], res_down[16] = dict(small), dict(small)
os.makedirs(outdir, exist_ok=True)
p1 = os.path.join(outdir, "E=256,N=%s,device_name=%s.json" % (N, dev))
p2 = os.path.join(outdir, "E=256,N=%s,device_name=%s_down.json" % (N, dev))
json.dump({str(k): v for k, v in sorted(res_up.items(), key=lambda kv: kv[0])}, open(p1, "w"), indent=2)
json.dump({str(k): v for k, v in sorted(res_down.items(), key=lambda kv: kv[0])}, open(p2, "w"), indent=2)
print("写出", p1, p2)
