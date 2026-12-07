"""索引器 top-k 内核（fast_topk，k = 512）同一份输入连发 8 遍：选中的块集合是否相同、输出顺序是否相同。
容器里跑，只占一张卡：docker exec -e HIP_VISIBLE_DEVICES=0 <容器名> python3 /mydata/qwen4-port/dcu/topk_det.py
（打补丁前跑它能看到输出顺序每次不一样；打完补丁两种长度都是 8 遍相同。逐个对参考的自检是 tests/topk_tie_test.py）"""
import torch
from sglang.kernels.ops.elementwise.fast_topk import fast_topk

torch.manual_seed(0)
for L in (1000, 2049, 2052, 2053, 2056, 2100, 4096, 16384):
    # 两种分布：普通随机数；带大量并列的（量化后的分数常见）
    rand = torch.randn(8, L, device="cuda")
    tied = torch.round(torch.randn(8, L, device="cuda") * 4) / 4
    for tag, s in (("随机分数", rand), ("并列多的分数", tied)):
        lens = torch.full((8,), L, dtype=torch.int32, device="cuda")
        outs = [fast_topk(s, lens, 512) for _ in range(8)]
        srt = [torch.sort(o, dim=1).values for o in outs]
        same_set = all(torch.equal(a, srt[0]) for a in srt)
        same_ord = all(torch.equal(o, outs[0]) for o in outs)
        orders = len({tuple(o[0].tolist()) for o in outs})
        print("长度 %5d，%s：选中的集合 8 遍%s；输出顺序 8 遍里 %d 种；第一行的开头 %s" % (
            L, tag, "相同" if same_set else "不同", orders, [o[0, :5].tolist() for o in outs[:3]]), flush=True)
print("TOPKDET_DONE", flush=True)
