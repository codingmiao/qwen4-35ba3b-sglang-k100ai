#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""indexer 融合内核（qsa_indexer.py 里接线）的自检：结果对、接得上、图里一样。

每个 full-attention 层的 indexer 原来走 torch 拆开算的路：index q 的归一化 + RoPE、原始 K 和 RoPE 坐标写进
pending ring、每 4 个 token 一组的压缩（取 4 行 → fp32 求均值 → 归一化 → RoPE → 写压缩缓存），一层约 40 个小内核。
镜像自带两个融合内核（qsa_index_q_norm_rope_store、qsa_index_k_compress_store），各把其中一段合成一个内核；
它们要求 cos/sin 表是 fp32，模型按 bf16 建的表，所以一直没用上。这里验：
  1) 解码（cuda graph 的那套输入）、不抓图的逐条解码、extend（prefill）三种走法，新路径和原路径的结果对得上；
  2) 新路径解码时 q 直接补到 16 个头（这张卡上 tilelang MQA 的要求），补的是 0；
  3) cuda graph：抓进去的新路径和 eager 逐位相同，换了输入重放也相同；
  4) fp32 的 cos/sin 表和原表数值相同；表增长（新张量）后那份跟着换；
  5) 每层这段的内核数（新路径对原路径）和 cuda graph 里的耗时；
  6) 开关：SGLANG_QSA_IDX_FUSED=0 时回到原路径。

容器内跑；--expect-sha 是 files/srt/layers/attention/qsa/qsa_indexer.py 的 sha256，用来确认加载的是包里这一份：
    PYTHONPATH=<overlay> python3 qsa_index_fused_test.py --expect-sha <sha256>
退出码：0 = 通过（没有可用显卡时跳过）；1 = 不过；2 = 用法 / 环境错误。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import sys
import time
import types

import torch

HIDDEN, HEADS, KHEADS, HDIM, RDIM, RATIO = 2048, 4, 1, 128, 64, 4
MAXPOS = 65536
mod = importlib.import_module("sglang.srt.layers.attention.qsa.qsa_indexer")


class Pool:
    """和 QSAKVPool 里这几个缓冲区同样的形状和写法。"""

    index_state_dtype = torch.bfloat16

    def __init__(self, ring_slots, comp_slots, fill):
        g = torch.Generator(device="cuda").manual_seed(fill)
        self.k = (torch.randn(ring_slots, KHEADS, HDIM, generator=g, device="cuda") * 0.5).to(torch.bfloat16)
        self.rp = torch.randint(0, MAXPOS, (ring_slots, 3), generator=g, device="cuda")
        self.c = (torch.randn(comp_slots, KHEADS, HDIM, generator=g, device="cuda") * 0.5).to(torch.bfloat16)

    def get_qsa_key_state_buffer(self, layer_id):
        return self.k

    def set_qsa_key_state_buffer(self, layer_id, loc, token_k):
        self.k[loc.long()] = token_k.to(self.k.dtype)

    def set_qsa_rope_position_buffer(self, loc, positions):
        positions = positions.long()
        if positions.ndim == 1:
            positions = positions.unsqueeze(0).expand(3, -1)
        self.rp[loc.long()] = positions.transpose(0, 1)

    @property
    def qsa_rope_position_buffer(self):
        return self.rp

    def get_qsa_compressed_k_buffer(self, layer_id):
        return self.c

    def set_qsa_compressed_k_buffer(self, layer_id, loc, compressed_k):
        self.c[loc.long()] = compressed_k.to(self.c.dtype)


def run(idx, fused, pool, hidden, pos, logical, state_slots, md, padded):
    """走一遍 project_qk + update_key_state_and_compress（fused=False 是原路径）。"""
    saved = mod._IDX_FUSED
    mod._IDX_FUSED = fused
    try:
        q, token_k, state_stored = idx.project_qk(
            hidden, pos, pool=pool, cache_loc=state_slots, q_heads_padded=padded
        )
        idx.update_key_state_and_compress(
            token_k, logical, pos, md, state_slots=state_slots, state_stored=state_stored
        )
    finally:
        mod._IDX_FUSED = saved
    return q, token_k, state_stored


def diff(a, b):
    """逐位比较；不同时给出个数和最大差。"""
    if a.shape != b.shape:
        return f"形状不同 {tuple(a.shape)} 对 {tuple(b.shape)}"
    neq = a != b
    if not bool(neq.any()):
        return "逐位相同"
    nd = int(neq.sum())
    if a.is_floating_point():
        return f"{nd}/{a.numel()} 个不同，max|d| {(a.float() - b.float()).abs().max().item():.3e}"
    return f"{nd}/{a.numel()} 个不同"


def ndiff(r):
    return 0 if r == "逐位相同" else int(r.split("/")[0])


def maxd(r):
    return 0.0 if r == "逐位相同" else float(r.split("max|d| ")[1])


def close(r, max_count, tol):
    """bf16 末位级别的差别算对得上（归一化求和顺序不同）。"""
    return ndiff(r) <= max_count and maxd(r) <= tol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expect-sha")
    args = ap.parse_args()
    got = hashlib.sha256(open(mod.__file__, "rb").read()).hexdigest()
    print(f"加载的 qsa_indexer.py：{mod.__file__}\n  sha256 {got}")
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
        print(f"  {'ok  ' if ok else 'FAIL'} {msg}")

    # 自检里 cos/sin 表一次建够（65536 行），不走 server args
    mod._ensure_rope_cache_length = lambda rotary_emb, positions: None
    from sglang.srt.layers.rotary_embedding import mrope as mrope_mod
    from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding

    # server 的 attention backend 是 fa3（看 /get_server_info）；这里没起 server，把它告诉 RoPE 的查表
    mrope_mod.attention_backends = lambda: ("fa3", "fa3")

    torch.manual_seed(0)
    rot = MRotaryEmbedding(
        HDIM, RDIM, MAXPOS, 10000000, True, torch.bfloat16,
        mrope_section=[11, 11, 10], mrope_interleaved=True,
    ).cuda()
    cfg = types.SimpleNamespace(
        indexer_n_heads=HEADS, indexer_kv_heads=KHEADS, indexer_head_dim=HDIM, index_head_dim=HDIM, indexer_budget=2048,
        indexer_compress_ratio=RATIO, hidden_size=HIDDEN, rms_norm_eps=1e-6,
    )
    # server 里建模型时默认 dtype 是 bf16（归一化的权重跟着是 bf16）
    torch.set_default_dtype(torch.bfloat16)
    try:
        idx = mod.QSAIndexer(cfg, 3, rotary_emb=rot).cuda()
    finally:
        torch.set_default_dtype(torch.float32)
    idx.index_qk_proj.weight.data = (
        torch.randn((HEADS + KHEADS) * HDIM, HIDDEN, device="cuda") * 0.02
    ).to(torch.bfloat16)
    zero_qk = torch.zeros(1, (HEADS + KHEADS) * HDIM, dtype=torch.bfloat16, device="cuda")

    # 4) fp32 的 cos/sin 表
    check(idx._use_fused_prep(zero_qk), "cos/sin 表是 bf16 时 _use_fused_prep 也为真")
    f32 = idx._fp32_cos_sin_cache()
    src = rot.cos_sin_cache
    check(f32.dtype == torch.float32 and torch.equal(f32, src.float()) and f32.data_ptr() != src.data_ptr(),
          "fp32 的 cos/sin 表：是新的一份，数值和 bf16 表逐个相同")
    check(idx._fp32_cos_sin_cache().data_ptr() == f32.data_ptr(), "再要一次还是同一份")
    rot._ensure_cos_sin_cache_length(MAXPOS + 1)
    f32b = idx._fp32_cos_sin_cache()
    check(f32b.shape == rot.cos_sin_cache.shape and torch.equal(f32b, rot.cos_sin_cache.float()) and f32b.data_ptr() != f32.data_ptr(),
          f"表增长到 {tuple(rot.cos_sin_cache.shape)} 后换成了新的一份")
    padded = mod._qsa_decode_head_alignment(HEADS)
    check(padded == 16, f"解码 q 补到 {padded} 个头（HIP 上 tilelang MQA 的要求）")

    gen = torch.Generator(device="cuda").manual_seed(7)
    slots = 4096

    def hidden(n):
        return torch.randn(n, HIDDEN, generator=gen, device="cuda").to(torch.bfloat16)

    def distinct(n, lo, hi):
        return torch.randperm(hi - lo, generator=gen, device="cuda")[:n].long() + lo

    def snap(pool):
        return (pool.k.clone(), pool.rp.clone(), pool.c.clone())

    # 1) 解码，cuda graph 的那套输入：state_slots [n]、graph_ring_group_locs [n, 4]、graph_write_locs [n]
    #    （不落组的行写 0 号槽）
    for n in (1, 4, 16):
        name = f"解码 bs{n}"
        st = distinct(n, 64, slots)
        pos = torch.stack([torch.randint(0, MAXPOS - 2, (n,), generator=gen, device="cuda") for _ in range(3)])
        pos[1] = (pos[0] + 1) % (MAXPOS - 2)
        glocs = torch.randint(RATIO, slots, (n, RATIO), generator=gen, device="cuda", dtype=torch.int32)
        wlocs = distinct(n, 8, 512).to(torch.int32)
        wlocs[-1] = 0
        md = types.SimpleNamespace(compress_member_rows=None, is_cuda_graph=True,
                                   graph_write_locs=wlocs, graph_ring_group_locs=glocs)
        h = hidden(n)
        md.token_to_kv_pool = po = Pool(slots, 1024, 11)
        qo, _, sso = run(idx, False, po, h, pos, pos[0], st, md, None)
        md.token_to_kv_pool = pn = Pool(slots, 1024, 11)
        qn, _, ssn = run(idx, True, pn, h, pos, pos[0], st, md, padded)
        check(sso is False and ssn is True, f"{name}：原路径不走融合，新路径走了融合")
        check(qn.shape == (n, padded, HDIM) and bool((qn[:, HEADS:] == 0).all()),
              f"{name}：新路径 q 的形状 {tuple(qn.shape)}，补的 {padded - HEADS} 个头是 0")
        r = diff(qn[:, :HEADS], qo)
        check(close(r, n * HEADS * RDIM // 50, 0.03), f"{name}：index q 对原路径 {r}")
        a, b = snap(po), snap(pn)
        check(diff(a[0][st], b[0][st]) == "逐位相同" and diff(a[1][st], b[1][st]) == "逐位相同",
              f"{name}：写进 ring 的原始 K、RoPE 坐标逐位相同")
        r = diff(a[2], b[2])
        check(close(r, n * HDIM // 10, 0.03), f"{name}：压缩缓存（{n - 1} 个组落盘，不落组的行写 0 号槽）{r}")

    # 不抓图的逐条解码：组员就是 pending ring 的窗口
    n = 3
    reqs = distinct(n, 1, 500)
    logical = torch.tensor([65534, 39999, 122], device="cuda")
    st = reqs * RATIO + logical % RATIO
    pos = torch.stack([logical.clone(), logical.clone(), (logical * 7) % 60000])
    glocs = (reqs[:, None] * RATIO + torch.arange(RATIO, device="cuda")[None, :]).to(torch.int32)
    wlocs = distinct(n, 8, 512).to(torch.int32)
    md = types.SimpleNamespace(compress_member_rows=None, write_locs=wlocs,
                               compress_group_positions=torch.zeros(n, dtype=torch.int64, device="cuda"),
                               compress_group_ring_locs=glocs, compress_sequence_ids=None, is_cuda_graph=False)
    h = hidden(n)
    md.token_to_kv_pool = po = Pool(slots, 1024, 23)
    qo, _, _ = run(idx, False, po, h, pos, logical, st, md, None)
    md.token_to_kv_pool = pn = Pool(slots, 1024, 23)
    qn, _, _ = run(idx, True, pn, h, pos, logical, st, md, padded)
    r = diff(qn[:, :HEADS], qo)
    check(close(r, n * HEADS * RDIM // 50, 0.03), f"不抓图的逐条解码：index q 对原路径 {r}")
    a, b = snap(po), snap(pn)
    check(diff(a[0], b[0]) == "逐位相同" and diff(a[1], b[1]) == "逐位相同", "不抓图的逐条解码：ring 的 K、RoPE 坐标逐位相同")
    r = diff(a[2], b[2])
    check(close(r, n * HDIM // 10, 0.03), f"不抓图的逐条解码：压缩缓存 {r}")

    # extend（prefill）：一批 n 个 token，组员取自这一批打包的张量
    for n, base, name in (
        (12, 5, "extend 12 个 token（3 个组）"),
        (9, 64000, "extend 9 个 token（2 个组 + 1 个尾巴，位置很大）"),
        (3, 7, "extend 3 个 token（凑不满一组）"),
    ):
        req = distinct(1, 1, 500)
        logical = torch.arange(n, device="cuda") + base
        length = n + base
        pos = torch.stack([logical.clone(), logical.clone(), logical // 2 + 300])
        st = req * RATIO + logical % RATIO
        st = torch.where(logical >= (length // RATIO) * RATIO, st, logical % RATIO)
        members = torch.arange(0, n - 1, RATIO, device="cuda")
        wlocs = distinct(len(members), 8, 512).to(torch.int32)
        md = types.SimpleNamespace(compress_member_rows=members, write_locs=wlocs,
                                   compress_group_positions=torch.zeros(len(members), dtype=torch.int64, device="cuda"),
                                   compress_group_ring_locs=None, compress_sequence_ids=None, is_cuda_graph=False,
                                   extend_rope_matrix=pos.transpose(0, 1).contiguous())
        h = hidden(n)
        md.token_to_kv_pool = po = Pool(slots, 1024, 31)
        qo, _, _ = run(idx, False, po, h, pos, logical, st, md, None)
        md.token_to_kv_pool = pn = Pool(slots, 1024, 31)
        qn, _, _ = run(idx, True, pn, h, pos, logical, st, md, None)
        check(qn.shape == qo.shape, f"{name}：新路径 q 的形状和原路径一样 {tuple(qn.shape)}")
        r = diff(qn, qo)
        check(close(r, n * HEADS * RDIM // 50, 0.03), f"{name}：index q 对原路径 {r}")
        # 不落组的旧 token 也往 ring 的 0~3 行写（没人读、多个 token 抢同一行，谁最后写不确定），只比尾巴那几行
        tail = st[logical >= (length // RATIO) * RATIO]
        a, b = snap(po), snap(pn)
        check(diff(a[0][tail], b[0][tail]) == "逐位相同" and diff(a[1][tail], b[1][tail]) == "逐位相同",
              f"{name}：尾巴 {len(tail)} 个 token 落在 ring 的 K、RoPE 坐标逐位相同")
        r = diff(a[2], b[2])
        check(close(r, len(members) * HDIM // 10, 0.03), f"{name}：压缩缓存 {r}")
        md.extend_rope_matrix = None
        md.token_to_kv_pool = pn2 = Pool(slots, 1024, 31)
        run(idx, True, pn2, h, pos, logical, st, md, None)
        check(diff(snap(pn2)[2], b[2]) == "逐位相同", f"{name}：metadata 里没带 RoPE 矩阵时自己拼，结果相同")

    # 3) cuda graph
    n = 4
    hb = hidden(n)
    posb = torch.stack([torch.randint(0, MAXPOS - 2, (n,), generator=gen, device="cuda") for _ in range(3)])
    stb = distinct(n, 64, slots)
    glb = torch.randint(RATIO, slots, (n, RATIO), generator=gen, device="cuda", dtype=torch.int32)
    wlb = distinct(n, 8, 512).to(torch.int32)
    wlb[-1] = 0
    pool = Pool(slots, 1024, 41)
    md = types.SimpleNamespace(token_to_kv_pool=pool, compress_member_rows=None, is_cuda_graph=True,
                               graph_write_locs=wlb, graph_ring_group_locs=glb)

    def step():
        return run(idx, True, pool, hb, posb, posb[0], stb, md, padded)[0]

    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        step()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        go = step()
    torch.cuda.synchronize()
    base = snap(pool)

    def restore():
        pool.k.copy_(base[0])
        pool.rp.copy_(base[1])
        pool.c.copy_(base[2])
        torch.cuda.synchronize()

    for tag in ("抓图时的输入", "换过的输入"):
        if tag != "抓图时的输入":
            hb.copy_(hidden(n))
            posb.copy_(torch.stack([torch.randint(0, MAXPOS - 2, (n,), generator=gen, device="cuda") for _ in range(3)]))
            stb.copy_(distinct(n, 64, slots))
            glb.copy_(torch.randint(RATIO, slots, (n, RATIO), generator=gen, device="cuda", dtype=torch.int32))
            wlb.copy_(distinct(n, 8, 512).to(torch.int32))
            wlb[-1] = 0
            torch.cuda.synchronize()
        restore()
        g.replay()
        torch.cuda.synchronize()
        q1, r1 = go.clone(), snap(pool)
        g.replay()
        torch.cuda.synchronize()
        r2 = snap(pool)
        check(torch.equal(go, q1) and all(torch.equal(x, y) for x, y in zip(r1, r2)),
              f"cuda graph（{tag}）：连放两次，q、ring、压缩缓存逐位相同")
        restore()
        qe = step()
        torch.cuda.synchronize()
        re_ = snap(pool)
        check(torch.equal(q1, qe) and all(torch.equal(x, y) for x, y in zip(r1, re_)),
              f"cuda graph（{tag}）：图里重放的 q、ring、压缩缓存和 eager 逐位相同")

    # 5) 内核数和耗时
    def kernels(fn):
        from torch.autograd import DeviceType
        from torch.profiler import ProfilerActivity, profile

        fn()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            fn()
            torch.cuda.synchronize()
        return sum(e.count for e in prof.key_averages() if e.device_type == DeviceType.CUDA)

    def us(fn, n=10):
        for _ in range(2):
            fn()
        torch.cuda.synchronize()
        with torch.cuda.stream(s):
            fn()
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

    for n in (1, 4, 16):
        h2 = hidden(n)
        pos2 = torch.stack([torch.randint(0, MAXPOS - 2, (n,), generator=gen, device="cuda") for _ in range(3)])
        st2 = distinct(n, 64, slots)
        gl2 = torch.randint(RATIO, slots, (n, RATIO), generator=gen, device="cuda", dtype=torch.int32)
        wl2 = distinct(n, 8, 512).to(torch.int32)
        wl2[-1] = 0
        md2 = types.SimpleNamespace(compress_member_rows=None, is_cuda_graph=True,
                                    graph_write_locs=wl2, graph_ring_group_locs=gl2)
        md2.token_to_kv_pool = pa = Pool(slots, 1024, 51)

        def old():
            return run(idx, False, pa, h2, pos2, pos2[0], st2, md2, None)

        md2.token_to_kv_pool = pb = Pool(slots, 1024, 51)

        def new():
            return run(idx, True, pb, h2, pos2, pos2[0], st2, md2, padded)

        ko, kn = kernels(old), kernels(new)
        to, tn = us(old), us(new)
        check(kn <= 4 and kn < ko, f"解码 bs{n}：一层这段（qk 投影 2 个内核 + 归一化/RoPE/写缓存/压缩）的内核数 新 {kn}，原 {ko}")
        print(f"  参考：解码 bs{n}，一层这段在 cuda graph 里：新 {tn:.1f} us，原 {to:.1f} us（每步解码 10 个 full-attention 层）")

    # 6) 开关
    saved = mod._IDX_FUSED
    mod._IDX_FUSED = False
    off = idx._use_fused_prep(zero_qk)
    mod._IDX_FUSED = saved
    check(not off, "SGLANG_QSA_IDX_FUSED=0 时 _use_fused_prep() 返回 False（走原路径）")
    print("结果：", "FAIL" if failed else "全部通过")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
