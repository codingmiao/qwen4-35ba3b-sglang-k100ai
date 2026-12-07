# MoE 内核（fused_moe_kernel）调参配置

`start_qwen4.sh` 默认把本目录导出成 `SGLANG_MOE_CONFIG_DIR`，sglang 到 `configs/triton_3_6_0/` 里找
`E=256,N=128,device_name=K100_AI.json`（up GEMM）和同名 `_down.json`（down GEMM）。启动日志里应出现
`Using MoE kernel config from …`；`Q4_MOE_CONFIG_DIR=`（空串）则回到 sglang 内置默认配置。

适用范围（换一样就要重调）：K100_AI、TP=4、bf16（专家权重不量化）、Triton 3.6.0。
TP=4 之后每张卡上的专家形状是 gate_up `[256, 256, 2048]`、down `[256, 2048, 128]`，
所以文件名里的 N=128（是 down 的最后一维，不是模型配置里的 `moe_intermediate_size=512`）。

怎么调的：`moe_tune.py`（容器内跑，`HIP_VISIBLE_DEVICES=<空闲卡> python3 -u moe_tune.py <up|down> <out.json>`，
约 25 分钟，不要和服务同卡）穷举 864 组块大小 × 并行度，M = 8192/4096/2048/512/16/4，路由用均匀随机数代替真实分布；
`moe_pick.py` 按"M 取 up 最快、down 取 BLOCK_SIZE_M 相同的里最快"选出配置。完整结果在 `tune_results_*.json`。

实测（调参器里的时间，每层每个 8192 token 的块）：

| M | up 默认 → 选定 | down 默认 → 选定 |
|---|---|---|
| 512 | 3.49 → 0.93 ms | 0.65 → 0.55 ms |
| 2048 | 4.43 → 1.30 ms | 1.14 → 0.86 ms |
| 4096 | 6.73 → 1.97 ms | 1.80 → 1.31 ms |
| 8192 | 11.01 → 3.31 ms | 3.20 → 2.21 ms |

M ≤ 16 没调（调参器里对齐开销占主导，量不准），保持内置的小 M 默认配置；decode 实际走的就是它（服务 profile 里 5 µs/次）。
