"""按行分片的两个集合通信的原语自检（容器里、四张卡；和 selftest.py 的静态检查配套）。

    HIP_VISIBLE_DEVICES=0,1,2,3 python3 /mydata/qwen4-port/tests/hc_row_shard_test.py

每张卡各拿一个 [rows, d] 的部分和：
  reduce-scatter 的结果要等于 all-reduce 结果里本卡那一段；
  all-gather 的结果要等于各卡那一段按卡序拼起来。
行数取 8192（一整块 prefill）和 8191（要补一行零的）。只证明这两个原语的语义和这里写的用法一致，
不证明模型接对了——那个要在服务上用开关开/关对比输出。"""
import os
import sys

import torch
import torch.distributed as dist  # 只用 all_reduce 做参照
import torch.multiprocessing as mp

sys.path.insert(0, "/usr/local/lib/python3.10/dist-packages")


def main(rank, world):
    torch.cuda.set_device(rank)
    # 走 sglang 自己的初始化：被测的两个函数用的是 sglang 的 attn-TP 组，不是裸的 torch.distributed 组
    from sglang.srt.distributed import (
        init_distributed_environment,
        initialize_model_parallel,
        set_custom_all_reduce,
    )

    set_custom_all_reduce(False)  # 和服务一样（--disable-custom-all-reduce）
    init_distributed_environment(
        world_size=world,
        rank=rank,
        distributed_init_method="tcp://127.0.0.1:29583",
        local_rank=rank,
    )
    initialize_model_parallel(tensor_model_parallel_size=world)
    from sglang.srt.models.qwen4_exp import _HCRowShard, _hc_row_shard_scatter, _hc_row_shard_gather

    torch.manual_seed(1234 + rank)
    bad = 0
    for rows, d in ((8192, 2048), (8191, 2048), (2048, 7)):
        shard = _HCRowShard(tp=world, rank=rank, local=(rows + world - 1) // world,
                            rows=(rows + world - 1) // world * world, tokens=rows)
        # 数据取小整数：四个数相加在 bf16 里是精确的，两条路径的结果必须逐位相同
        # （随机小数的话，all-reduce 和 reduce-scatter 的累加舍入不同，会有约三分之一的元素差 1~4 个 ulp，那是舍入不是错）
        part = torch.randint(-8, 9, (rows, d), device="cuda").to(torch.bfloat16)
        ref = part.clone()
        dist.all_reduce(ref)
        local = _hc_row_shard_scatter(part, shard)
        # 本卡那一段；补出来的零行不比
        n = min(shard.local, rows - rank * shard.local)
        ok = local.shape == (shard.local, d) and torch.equal(local[:n], ref[rank * shard.local:rank * shard.local + n])
        bad += not ok
        if rank == 0:
            print(f"rows={rows} d={d} reduce-scatter {'一致' if ok else '不一致'}", flush=True)
        if not ok:
            a, b = local[:n].float(), ref[rank * shard.local:rank * shard.local + n].float()
            print(f"  rank{rank} 行数 {local.shape[0]} 应为 {shard.local}；不同的元素 {(a != b).sum().item()} / {a.numel()}；最大差 {(a - b).abs().max().item():.4g}；相对 {( (a - b).abs() / (b.abs() + 1e-3)).max().item():.3g}", flush=True)
        back = _hc_row_shard_gather(local, shard)
        ok = back.shape == (rows, d) and torch.equal(back, ref[:rows])
        bad += not ok
        if rank == 0:
            print(f"rows={rows} d={d} all-gather {'一致' if ok else '不一致'}", flush=True)
    if rank == 0:
        print("按行分片原语自检：" + ("全部通过" if bad == 0 else f"{bad} 项不一致"))
    dist.barrier()
    dist.destroy_process_group()
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    world = 4
    mp.spawn(main, args=(world,), nprocs=world, join=True)
