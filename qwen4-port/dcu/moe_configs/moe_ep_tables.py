#!/usr/bin/env python3
"""从 TP 形状的调参表（E=256,N=128）生成专家并行形状（EP=4：E=64,N=512）的表。
用法: python3 -I moe_ep_tables.py   （在本目录里跑，就地写 configs/triton_3_6_0/E=64,N=512,…）
依据：mb_ep.py 的单卡微基准（每卡 16384 行 = 2048 token × topk 8，E=64），
  up   最快 2.595 ms  BLOCK_M 128 / N 64  / K 64  / GROUP 1 / warps 8 / stages 2（同一次测量里 TP 形状 3.942 ms）
  down 最快 1.338 ms  BLOCK_M 128 / N 128 / K 128 / GROUP 1 / warps 8 / stages 2（TP 形状 2.772 ms）
M ≥ 2048 用上面两组；M ≤ 512 的（解码、小批）没有在 EP 形状下调过，照抄 TP 的表。"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = os.path.join(HERE, "configs", "triton_3_6_0")
BIG = {"": {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 1, "num_warps": 8, "num_stages": 2},
       "_down": {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 8, "num_stages": 2}}
for suf, big in BIG.items():
    src = os.path.join(CFG, "E=256,N=128,device_name=K100_AI%s.json" % suf)
    d = {k: dict(v) for k, v in json.load(open(src)).items()}
    for k in d:
        if int(k) >= 2048:
            d[k] = dict(big)
    dst = os.path.join(CFG, "E=64,N=512,device_name=K100_AI%s.json" % suf)
    json.dump(d, open(dst, "w"), indent=2)
    print("写出", dst, {k: (v["BLOCK_SIZE_M"], v["BLOCK_SIZE_N"], v["BLOCK_SIZE_K"], v["num_warps"], v["num_stages"]) for k, v in d.items()})
