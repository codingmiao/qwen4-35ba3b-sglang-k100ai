# qwen4-port：在海光版 SGLang 0.5.18 上跑 Qwen4-35B-A3B（移植 + 内核优化）

> 状态（2026-12-10）：**真权重在 4 张 K100_AI（gfx928，TP=4）上跑通并做完验收**，之后做了七轮解码内核优化（第 8~14 条）、两处修正（第 15 条：取消请求不再打死调度进程；第 16 条：索引器 top-k 的输出定序，长上下文贪心解码可复现）、三处 prefill 优化（第 17 条：hyper-connection 按行分片；第 19 条：PLE 短卷积的 prefill 内核；第 20 条：稀疏注意力的 prefill 内核）、一处启动脚本默认值的改动（第 18 条：GDN 的因果卷积走镜像自带的厂商内核）和一处解码图的改动（第 21 条：慢的解码图改到更大的图上回放，启动脚本默认多抓一张用不到的 bs6）、第 24 条的 K/V 池按 token 连续存（`Q4_HND_KV`，默认 1；改 `sparse_attn.py` 和 `qwen_sparse_attn_backend.py` 两个文件）、第 25 条的索引器解码打分换成 Triton 内核（`mqa.py`，和 tilelang 版对得上）、第 26 条的稀疏注意力解码直接从池子里取数（`hc_sparse_decode.py`、`qwen_sparse_attn_backend.py`，和原来的两步逐位相同）。
> 之后（2026-12-09）接到真实 agent 客户端的流量以后又补了 4 个文件：三个接口补丁（第 23 条：`thinking` 的取值、工具结果里的 `tool_reference`、正文里字面量的 `<|image_pad|>`）和一处取消请求的修正（第 22 条：流式请求被客户端断开以后要真的停），另外第 15 条多修了同一处的第二个问题（`beam_coordinator`）。**40 个文件这版（2026-12-10）按公开交付目录的流程从头重录过三遍，最后一次是第 25 条的默认值（索引器解码打分换成 Triton 内核）那次**；第 26 条（稀疏注意力的解码直接从池子里取数）没有重录，只在常驻服务上用正式包量过一次启动（17:56：纯解码 c1 70.8 / c2 111.3 / c4 216.8 / c8 340.4 / c12 423.1 / c16 505.6 tok/s，gsm8k 97（人工复核 99），接口 16 条和取消请求自检全过，64k 四档 38.2 / 69.6 / 68.6 / 113.1 s）。重录的那次：纯解码 c1 70.6 / c2 111.0 / c4 216.4 / c8 338.1 / c12 421.5 / c16 505.0 tok/s，gsm8k 96（人工复核 99），接口 16 条（`check_messages_api.py`）和取消请求自检（`abort_check.py`）全过。第 25 条那版在常驻服务上量的 64k 四档是 38.5 / 70.1 / 69.5 / 114.2 s（第 24 条那版 38.8 / 70.9 / 70.7 / 117.7 s）。第 24 条那版重录的那次：纯解码 c1 70.1 / c2 111.0 / c4 216.5 / c8 335.8 / c12 419.3 / c16 495.3 tok/s，gsm8k 99（人工复核 99）。第 23 条那版重录的那次：纯解码 c1 69.9 / c2 110.6 / c4 214.2 / c8 333.4 / c12 429.4 / c16 496.5 tok/s，gsm8k 97（人工复核 98）。
> gsm8k 100 题：第 26 条这版（40 个文件）在常驻服务上量过一次：97（人工复核 99：题 3 答的是“4 个蓝的、6 个红的（共 10 个）”，判分取到了 4；42 是噪声题；47 的题面有歧义；184.0 tok/s，总墙钟 149.3 s）。40 个文件这版（2026-12-10）为公开交付目录重录过三次，第 25 条的默认值那次 96（人工复核 99：题 3、25、29 是 `####` 后面带解释，正文里的数是对的；42 是噪声题；184.3 tok/s，总墙钟 160.9 s），第 24 条的默认值那次 99（人工复核 99：自动判错的只有题 42，题面说两人各吃 4 个、标准答案按 5 个算；183.1 tok/s，总墙钟 149.0 s），第 23 条那版 97（人工复核 98：题 3 是 `####` 后面带解释，正文里的数是对的；42 是噪声题；47 的题面有歧义、按标准答案算错；180.5 tok/s，总墙钟 155.9 s）。第 21 条那版（36 个文件）两个启动各跑了一遍：95（人工复核 99：题 3、7、98 是 `####` 后面带解释，正文里的数是对的；42 是噪声题；47 真算错；179.9 tok/s，总墙钟 150.8 s）和 96（人工复核 99：题 3、22 是 `####` 后面带解释，42 是噪声题，47 真算错；180.2 tok/s，144.8 s）。上一版（35 个文件，第 20 条）两个启动各跑了一遍：97（人工复核 99：题 3、96 正文里算对了、判分取到的数不对，42 是噪声题；177.1 tok/s，总墙钟 160.6 s）和 97（人工复核 98：题 3 是 `####` 后面带解释，42 是噪声题，47 真算错；177.7 tok/s，148.2 s）；第 19 条那版跑了两个批次：98（181.2 tok/s，总墙钟 149.9 s）和 96（人工复核 98：题 3、29 是 `####` 后面带解释，42 是噪声题，26 真算错）；第 18 条那版 97（人工复核 98，179.6 tok/s；第 17 条那版 97 / 99，约 178 tok/s；第 16 条那版 97 / 99，179.1 tok/s；第 14 条那版 97 / 99；第 13 条那版也是 97 / 99）；中间三版是 97 / 99、95 / 97、97 / 99（第 10 条、第 11 条、第 11+12 条那版）；第 9 条那版跑了两个种子 96 / 97（复核 97 / 99）；Qwen3.8-27B 同题 96 / 98（复核 97~99）。验收版 98。
> agent 真实调用记录抽样 5 条（含 2 条带图片）内容和格式人工看过没问题（验收版上看的那次是逐条并排对比的；之后每加一轮都重抽 5 条看过，只有第 11、12 条这两轮没有单独抽，合在 29 文件版里看的；第 14 条那版也是 5 条重新看的；第 15、16 条没有单独重抽；第 17 条另外做了多针检索 360 条、找针和 gsm8k 的开关前后对照；第 18 条重抽 5 条看过，另外做了多针检索 200 条；第 19 条没有单独重抽——它和原路径逐位相同，只对了 12 条贪心输出逐字相同和 gsm8k；第 20 条重抽 5 条看过，另外做了多针检索 360 条、12 条贪心输出逐字相同；第 21 条两次启动各重抽 5 条看过，样本 2 的思考很长，见第 21 条；第 22、23 条没有单独重抽——只动了接口层和取消请求，重录交付目录时跑的是接口 16 条和取消请求自检）。
> 64k 输入 4 并发：全部完成 **38.2 s**（输出 512 token；第 26 条那版，常驻服务上量的；第 25 条那版 38.5 s，网关服务上量的；第 24 条那版 38.8 s，第 21 条那版 39.2 s，另一次启动 39.3 s，第 20 条那版 39.1 s，第 19 条那版 41.2 s，第 18 条那版 42.0 s，第 17 条那版 43.2 s，第 16 条那版 50.2 s，第 13 条那版 52.0 s，第 10 条那版 53.9 s，验收版 66.4 s），8 并发 69.6 s（输出 512 token；第 26 条那版；第 25 条那版 70.1 s；第 24 条那版 70.9 s；第 21 条那版 71.5 s，另一次启动 71.8 s，第 20 条那版 71.4 s，第 19 条那版 74.7 s，第 18 条那版 76.7 s，第 17 条那版 79.1 s，第 16 条那版 89.3 s，第 14 条那版 50.2 / 93.2 s，第 13 条那版 52.0 / 95.1 s，验收版 66.4 / 114.0 s）。4 并发 × 63k 输入 × 2048 输出 68.6 s、8 并发 113.1 s（第 26 条那版；第 25 条那版 69.5 s、114.2 s；第 24 条那版 70.7 s、117.7 s；第 21 条那版 71.5 / 119.9 s，另一次启动 71.2 / 120.0 s，第 20 条那版 71.9 / 119.0 s；第 19 条那版 73.3 / 122.9 s；第 18 条那版 74.0 / 123.1 s；这两档第 17 条那版没有重量，上一次是第 14 条那版的 80.6 / 136.5 s）。换成读者能复现的合成提示（交付目录 README 第 9 节那两条命令）是：40 个文件这版 4 并发 39.3 s、8 并发 72.2 s，× 2048 输出 69.5 s、114.5 s（第 25 条的默认值那次；第 24 条的默认值那次 39.6 s、73.2 s，71.7 s、119.7 s；第 23 条那版 40.3 s、74.4 s，72.4 s、121.0 s；35 个文件那版另一次启动 39.9 / 74.1 / 72.1 / 120.6 s）。64k 四档的数用的是内部的长对话提示，读者复现不了，而且 prefill 的时间跟提示内容有关（自然语言比随机编号的合成提示快约一成）；可复现的测法和数见 [../README.md](../README.md) 的"测速"。
> 只认一个镜像：`hcu/admin/base/custom:sglang0.5.18-ubuntu22.04-dtk2604-py3.10-20260921-qwen3.8flashnext`。

## 它做二十六件事

1. **Qwen4 支持**。Qwen4-35B-A3B 的 checkpoint 是 `model_type=qwen4_moe`，上游 SGLang 靠未合并的
   [PR #55182](https://github.com/sgl-project/sglang/pull/55182) 认它；海光版没有这个 PR，但已经有 Qwen3.8
   （同一个模型类 `Qwen4ExpForConditionalGeneration`）。所以把 PR 里 DCU 用得上的部分**手工移到海光版的源码上**：
   解析器、配置、接口这一部分 15 个文件，约 520 行改动。
2. **修一个镜像自带的 bug**（和 Qwen4 无关，跑 Qwen3.8 也可能撞上）：QSA 稀疏注意力的 Triton 内核在 gfx928 上
   申请 67584 字节共享内存，超过硬件上限 65536，**任何一个超过 32 个 token 的请求都会把 4 个调度进程全部打死**。
   修法见下面"QSA 崩溃"。
3. **修一个正确性问题**：镜像自带的 hyper-connection 融合内核（`hc_mix_triton.py`）用原子加 + 软件栅栏，求和顺序不固定，
   同一个提示贪心解码几次结果会漂（每步 80 次调用）。换成固定顺序的三个普通内核（split-K → 求和 → up；1 行一次约 28 µs，对原来 80 µs）。
   `SGLANG_HC_MIX_V1=1` 是两内核的上一版（68 µs）。
4. **解码提速**：MoE GEMM 的调参表（`dcu/moe_configs/`，这张卡上现调的）和解码形状的 `moe_align` 融合内核。
   纯解码从 c1 30 / c4 95 / c8 165 / c12 218 tok/s 提到 **c1 36.5 / c4 118 / c8 215 / c12 301 tok/s**
   （快状态，见"性能"；加上第 7 条是 c1 39 / c4 125 / c8 226 / c12 313；再加第 8、9 条是 c1 56 / c4 164 / c8 275 / c12 355；再加第 10 条是 c1 60 / c4 178 / c8 295 / c12 381；再加第 11、12 条是 c1 66 / c4 185 / c8 296 / c12 376；再加第 13 条是 c1 68.7 / c4 210 / c8 329 / c12 420；再加第 14 条是 **c1 70.4 / c4 219 / c8 340 / c12 436**）。
5. **prefill 提速**：hyper-connection 的 mix 里两个低秩 GEMM 换了干法（`srt/layers/hyperconnection.py`，只对 ≥1024 行生效）。
   一条 65k 输入的 prefill 从 12.2 s 降到 **11.3 s**；4 并发 × 65k 从 66.4 s 降到 **62.9 s**，8 并发从 114.0 s 降到 **107.1 s**。
   权重、解码路径、输出数值的量级都没变。想临时用回原来的干法：`SGLANG_HC_MIX_FAST=0`。
6. **长上下文的 attention 提速**：QSA 的 indexer 每层每块要给每个 query 对全部上下文打一遍分（选 2048 个 token 用），
   原来走 tilelang 内核，在 gfx928 上上下文一长只有 4~7 TFLOPS。`srt/layers/attention/qsa/mqa.py` 里加了同算法的 Triton 内核
   （HIP 上自动启用，约 60 TFLOPS）。一条 65k 输入的 prefill 从 11.3 s 降到 **10.2~10.5 s**；4 并发 × 65k 从 62.9 s 降到 **60.8 s**，
   8 并发从 107.1 s 降到 **104.4 s**。选出来的 token 在"分数接近并列"的名次上可能互换（fp32 舍入差 3e-7），
   所以输出不会逐 token 相同。开关：`SGLANG_QSA_IDX_FAST=0` 走回 tilelang。indexer 里还去掉了一个同步：
   每个全注意力层、每个 prefill 块都有的 `positions.max().item()`，换成启动时把 RoPE 缓存一次扩到 `context_length+1`（`qsa_indexer.py`）。
7. **K/V 的 FP4 舍入换成一个 Triton 内核**（`kernels/ops/quantization/fp4_fake_quant.py`）：Qwen4 的 checkpoint 把 K/V 量化成 FP4 存，
   推理时要先做一遍"假量化"对齐精度。原来是一长串 torch 小算子（每个块每层 K、V 各一次，一次 0.3~1.4 ms，全是启动开销），
   现在一个内核 0.06 ms，**结果和 torch 版逐位相同**（含 CUDA graph 里重放）。端到端（同一个包只差开关，两次启动的解码图状态相同）：纯解码 c1 36.8 → 39.2、c4 118.5 → 124.6、
   c8 216.8 → 226.1 tok/s；单条 65k 的 prefill 10.3~10.4 → 10.0~10.1 s；4 并发 × 65k 60.7 → **58.8 s**，8 并发 104.4 → **100.1 s**。开关：`SGLANG_KV_FP4_FAST=0` 走回 torch 版。
8. **解码时 MoE 整块融合**（新增 `srt/layers/hcu_small_moe.py`，`srt/models/qwen2_moe.py` 里接线）：行数 ≤16 时，路由 GEMM → topk → `moe_align` →
   up GEMM（补到 2048 行）→ 激活 → down GEMM → 按权重求和，加上共享专家那一串，一共 16 个内核换成 5 个 Triton 内核（没有原子加，求和顺序固定，
   但累加顺序和原路径不同，**不逐位相同**）。这张卡上解码图里几乎每个内核都要 5 µs 起步，所以省的是内核数。
   纯解码 c1 39 → 53 / c4 125 → 158 / c8 226 → 268 / c12 313 → 349 tok/s。
   同一轮顺带改了四处：mix 的三个内核重写（第 3 条的 28 µs 版）、`moe_align` 解码路径再精简、MoE 激活 silu·mul 换成一个 Triton 内核
   （`fused_moe.py`）、PLE 的 causal conv 取行不用 ATen 高级索引（`qwen4_exp.py`，gfx928 上每个 8192 块约 150 ms）。
   4 并发 × 65k 58.8 → 56.1 s，8 并发 100.1 → 98.4 s。开关：`SGLANG_HC_SMALL_MOE=0` 走回原路径，`SGLANG_HC_SMALL_MOE_ROWS` 改行数上限（默认 16）；
   `SGLANG_MOE_ALIGN_LEAN=0`、`SGLANG_MOE_ACT_TRITON=0` 关掉另外两处。
9. **hyper-connection 的归一化 + 门控 + combine 融合**（`hyperconnection.py` 接线，内核在 `hc_mix_triton.py` 末尾）：解码时每个块两头原来是一个 JIT 的
   归一化内核和一个 combine 内核。现在 combine 用**下一个块**的权重，把"相加 + 输出的归一化 + 下一个块的门控"合成一个内核，留给下一个 mix 直接用；
   下一个 mix 核对是不是自己（同一个张量对象、上一个块认的就是自己），不是就自己算。**认错人只会慢一个内核，不会算错**；第一次跑、
   对象对不上、块输出不连续、行数超过上限，都走原来的路。每个块从 5 个内核降到 4 个，每步少 82 个。
   纯解码 c1 53 → 56 / c4 158 → 164 / c8 268 → 275 / c12 349 → 355 tok/s；64k 各档快 0.5~2%（瓶颈在 prefill）。
   两轮加起来，gsm8k 这类短请求（c4）的输出吞吐 108.7 → 130~136 tok/s。
   开关：`SGLANG_HC_NORM_GATE=0` 走回原来的两头，`SGLANG_HC_NORM_GATE_ROWS` 改行数上限（默认 32）。
10. **indexer 的归一化 / RoPE / 写缓存换成融合内核**（`qsa_indexer.py` 里接线，内核是镜像自带的）：每个全注意力层的 indexer 原来走 torch 拆开算的路
    （index q 的归一化 + RoPE、原始 K 和 RoPE 坐标写进 pending ring、每 4 个 token 一组的压缩：取 4 行 → 求均值 → 归一化 → RoPE → 写压缩缓存），
    一层这段 45 个小内核。镜像里其实带了两个把这段合成一个的内核（`qsa_index_q_norm_rope_store`、`qsa_index_k_compress_store`），
    但它们要求 cos/sin 表是 fp32，模型是按 bf16 建的表，所以一直没用上。现在 RoPE 模块上另外挂一份 fp32 的表（数值和 bf16 表相同，表增长时跟着换），
    解码时 index q 顺便补到 16 个头（这张卡上 tilelang MQA 的要求，补的是 0）。一层这段 **45 → 4 个内核**，解码图里 139 → 44 µs，
    每步少约 410 个内核；index q、写进 ring 的 K 和 RoPE 坐标、压缩缓存对原路径**逐位相同**（解码 bs1/4/16、不抓图的逐条解码、extend、CUDA graph 里重放）。
    纯解码 c1 56 → 60 / c2 47 → 53 / c4 164 → 178 / c8 275 → 295 / c12 355 → 381 tok/s；gsm8k 这类短请求（c4）151.8 tok/s；
    4 并发 × 65k 55.0 → 53.9 s，8 并发 97.9 → 96.7 s（瓶颈在 prefill，所以只快 2%）。开关：`SGLANG_QSA_IDX_FUSED=0` 走回 torch 拆开算的路（只作 A/B）。
11. **lm_head 的向量内核**（`srt/layers/logits_processor.py`）：解码时词表投影每步一次，1 行输入时库里的 GEMM 一个内核 712 µs
    （每卡 254 MB 权重，合约 357 GB/s，这张卡的上限是 730 GB/s）。换成向量内核（每个程序读几行权重，一行输入一个 fp32 累加器）397 µs（约 640 GB/s）。
    纯解码 c1 60.3~60.5 → 61.9 / c4 177~179 → 178.8 / c8 293~297 → 296.1 tok/s，c2 / c12 / c16 没变；4 并发 × 65k 53.9 → 53.8 s（瓶颈在 prefill）。
    gsm8k 95/100（人工复核 97，150.8 tok/s）。**老实说：单独看只快 2% 左右，和启动间的波动差不多大**；留着它主要是因为第 12 条用的是同一个内核。
    开关：`SGLANG_HC_LM_HEAD_VEC=0` 走回库 GEMM（只作 A/B）。
12. **小批量线性层的向量内核**（`srt/layers/quantization/unquant.py`）：没量化的线性层解码时一批只有 1~8 行输入，库里的矩阵核吃不满带宽。
    对量过确实更快的 7 组 (N, K, M)（GDN 的输入投影、各处的 out_proj、PLE 的两个投影、注意力里的几个小投影）改用第 11 条那个内核。
    1 行输入时每个内核（µs，库 GEMM → 向量内核）：(3072, 2048) 35.9 → 17.8、(2048, 1024) 10.8 → 5.4、(16, 2048) 6.4 → 3.2、
    (2560, 2048) 18.2 → 14.0、(640, 2048) 14.2 → 4.6、(2048, 2048) 28.2 → 9.2、(8192, 2048) 129.0 → 55.7。
    表里没有的形状、M > 8、别的 dtype、不连续、带 bias 都照旧走 `F.linear`。形状是开着 `SGLANG_HC_LINEAR_VEC_LOG=1` 从服务日志里数出来的
    （事先按权重表猜的形状有两个不对）。
    纯解码 c1 61.9 → 65.8 / c2 53.5 → 55.2 / c4 178.8 → 184.7~187.1 / c8 296.1 → 297~298 tok/s（c12 / c16 没变：批大小 12 / 16 超过行数上限，走不到这个内核）；
    4 并发 × 65k 53.8 → 53.5 s，8 并发 96.4 → 96.3 s；gsm8k 97/100（复核 99，150.1 tok/s，有一题跑满了 4096 token）。
    开关：`SGLANG_HC_LINEAR_VEC=0` 走回 `F.linear`（只作 A/B）。数值上累加顺序和库 GEMM 不同，不逐位相同。
13. **top-k / top-p / min-p 采样融合内核**（新增 `srt/layers/hc_topk_sample.py`，改 `srt/layers/sampler.py`、`srt/sampling/sampling_batch_info.py`）：
    采样不在 CUDA graph 里，每步在 eager 下做。这个模型的 `generation_config.json` 带 `top_k 20 / top_p 0.95`，所以请求不带采样参数时也走
    "整行排序 62080 → 累加 → 掩码 → multinomial"，c1 一步 0.37 ms、c4 0.79 ms、c8 1.0 ms 的 CPU 时间，全是小内核的启动开销。
    换成两个 Triton 内核（每块先取前 20 个候选 → 按原路径的规则依次取 top-k / top-p / min-p → 按逆累积分布抽一个），每步 CPU 42 µs。
    保留的 token 和原路径**逐个相同**（17 组参数，概率最大差 1.2e-7）。随机数是内核自己的（`tl.rand`，种子 = 固定基数 + 步数，基数由
    `SGLANG_HC_TOPK_SAMPLE_SEED` 改），所以输出不会和改动前逐 token 相同，分布相同（抽 20000 次对保留分布，最大偏离 2.7 个标准差）。
    纯解码（同一个包只差开关）：c1 65.7 → 68.7 / c2 53.1 → 58.0~60.4 / c4 185.2 → 210.0~210.3 / c8 295.6 → 328.6~331.9 / c12 376.3 → 420.3~421.2 /
    c16 274.0 → 297.4~298.2 tok/s（开着的测了两次启动）。gsm8k 这类短请求（c4）墙钟 201.6 → 157.6 s、175.5 tok/s——这一轮平均输出 277 token、
    上一轮 303，墙钟缩短里有一部分是输出变短，按每 token 算快了约 15%。64k 四档快 1~7%（瓶颈在 prefill）。
    top_k > 64、定了 `sampling_seed`、带语法约束、要 logprob 或 sampling mask、批超过 64 行，都走原路径。
    开关：`SGLANG_HC_TOPK_SAMPLE=0`（只作 A/B）。
14. **稀疏注意力的解码内核**（新增 `srt/layers/hc_sparse_decode.py`，改 `srt/layers/attention/qwen_sparse_attn_backend.py` 里解码的接线）。
    全注意力层（这个模型 10 层）解码时每个请求只在 indexer 选出的 token 上做注意力，运行时的 topk 是 2048 + 4 − 1 = 2051（不是 2 的幂）。
    镜像里是把 prefill 的内核按 q_len = 1 复用：每条请求每个 KV 头一个单 warp 的程序，2051 个 key 串行。TP=4 时每卡只有 1 个 KV 头，
    c4 一共 4 个程序、占 120 个 CU 的 3%，满 2051 个 key 时一层 390 µs、十层 3.9 ms——这是 64k 上下文下解码每步比短请求慢
    （c4 25 ms 对 19 ms）的头一项，而且循环次数跟有效长度走，所以短请求上它也白花时间（100 个 key 时一层 42 µs）。
    换成两个 Triton 内核：按 key 分段（32 个 key 一块，程序总数往上凑到 128：批 1 / 2 / 4 / 8 / 12 / 16 分 65 / 33 / 22 / 13 / 8 / 8 段），
    每段各算各的在线 softmax，再由一个内核按 m / l 合并；下标直接用 `cu_seqlens_k`，不再要相对下标表；段内按实际有效长度循环，有效 key 少就只跑有效的块。
    cuda graph 里的 GPU 耗时（每层，满 2051 个 key）：批 1 / 2 / 4 / 8 / 12 / 16 = 约 15 / 19 / 27 / 42 / 59 / 72 µs，原路径 357~416 µs；
    只有 100 个有效 key 时批 1 / 4 / 16 = 15 / 22 / 24 µs，原路径约 42 µs。和原内核的差 1e-3 量级（fp32 累加顺序不同），不逐位相同；
    没有有效 key 的补位行输出 0（原内核是 NaN）。
    端到端（和 29 文件版比，各一次启动）：64k 上下文下的解码步 c4 25 → 21.7 ms、c8 35 → 32 ms，所以 4 并发 × 65k × 512 从 52.0 → **50.2 s**、
    8 并发 95.1 → **93.2 s**，4 并发 × 63k × 2048 从 89.0 → **82.1 s**（92.0 → 99.8 tok/s）、8 并发 147.5 → **140.2 s**（111.1 → 116.9 tok/s）；
    TTFT 没变（瓶颈在 prefill）。短输入的纯解码 c1 68.7 → 70.4 / c2 58~60 → 61.7 / c4 210 → 219 / c8 329~332 → 340 / c12 420 → 436 tok/s
    （+2~4%，在启动之间的波动附近，没做同一次启动只差开关的 A/B）；gsm8k 这类短请求（c4）墙钟 157.6 → 154.3 s、175.5 → 177.4 tok/s。
    fp8 的 K/V、dtype 不一致、一个 KV 头带的 q 头数超过 16 或不是整数、head_dim 不是 2 的幂，都走原路径。
    开关：`SGLANG_HC_SPARSE_DECODE=0` 用回原路径（只作 A/B）；`SGLANG_HC_SPARSE_DECODE_SPLIT=<n>` 固定最多分几段（只作 A/B）。
15. **取消请求不再打死调度进程**（`srt/managers/scheduler.py`，+17 / −1 行）。镜像的调度进程在两处调用 `_make_abort_req`（请求在分块 prefill 中途被取消、
    在等待队列里被取消），但这个函数没带进镜像（上游在 `managers/utils.py` 里叫 `make_abort_req`）。客户端一断开就是 NameError，
    **4 个调度进程全死、服务退出**。补上这个函数（只要 `rid` 和 `finished_reason`；上游版本带的权重版本号字段，这个镜像的 `AbortReq` 没有）。
    同一天又查出同一处的第二个问题：等待队列里取消的那个分支还调用了 `self.beam_coordinator.retire_group(req)`，而镜像的 `Scheduler` 根本没有这个属性，
    补上 `_make_abort_req` 以后轮到这一句 AttributeError，一样全死（这个服务第一次接到真实流量、第一条排队中的请求被客户端断开时挂的就是它）。
    没开 beam search 时这一步什么都不用做，改成有这个属性才调；另外留一行日志 `[qwen4-port] abort of a queued request, queued tokens = …`。
    `dcu/abort_check.py` 在服务外面走这两条路径来验，每条都要在日志里看到它真的走到了才算数。
16. **索引器 top-k 的输出定序**（`kernels/ops/elementwise/fast_topk.py`）。贪心解码在序列超过约 2052 个 token（512 块）以后，同一个提示连发几遍结果会不一样，
    查出来两个原因都在这个内核上：
    (a) `length > k` 时内核用 atomicAdd 抢位置写结果，每行的输出顺序每次都不一样（`fast_topk.cuh` 自己写着 "Output order within a row is unspecified"）；
    选中的块集合没变，但后面的稀疏注意力按这个顺序逐个累加 key，浮点舍入跟着变。
    (b) 门槛分数上有并列时（索引器的分数是 relu 以后的和，短序列里一大堆块恰好是 0，514 块里挑 512 块这类）内核随手拿够 k 个，选中的集合本身会变。
    内核后面加一个 Triton 内核：门槛上没有要挑的并列，就只把下标排成升序；有并列就重扫一遍——比门槛高的全要，和门槛相等的按下标从小到大取够 k 个。
    结果定成一种：「分数并列时下标小的优先，下标升序，-1 排最后」。
    实测：2049 个 token 以内全命中连发 8 遍逐位相同，2052 起 8 遍 8 种；2100 个 token 的请求有一行 6 遍里选到 4 种块——修后都逐位相同
    （`tests/topk_tie_test.py`：17 组形状对 torch 参考 + 连调 30 遍，全过；服务里关图、开图各发 8 遍逐位相同）。
    代价是每个调用多 7~14 µs、每步 10 次，约占解码一步的 0.5~0.6%；纯解码在波动内（是 wash）。
    开关：`SGLANG_HC_TOPK_SORT=0` 用回镜像内核的输出（只作 A/B）。
17. **prefill 的 hyper-connection 按行分片**（`srt/models/qwen4_exp.py`）。原路径每层两次 AllReduce（注意力 / GDN 之后一次、MoE 之后一次），
    两次之后对全部行做的 combine / 归一化 / mix 每张卡都重复算一遍。prefill（extend）且行数 ≥ `SGLANG_HC_ROW_SHARD_MIN_ROWS`（默认 2048）时改成：
    各卡的部分和 reduce-scatter → 本卡只算 1/tp 的行 → all-gather → 注意力 / GDN 块照旧吃全部行；
    MoE 那次 AllReduce 换成"MoE 算部分和 + reduce-scatter + 本卡 combine"。通信量和 AllReduce 一样（四卡 32 MB：AllReduce 2.01 ms，reduce-scatter + all-gather 2.17 ms），
    逐元素的活每卡只剩 1/4。解码、抓图、DP / EP、行数不够的都走原路径，所以解码不变。
    实测（同一个包只差开关，各一次启动、解码图都是快的）：c4 × 65k × 512 48.3 → 43.2 s（TTFT 10.6 / 19.8 / 29.1 / 37.2 → 9.11 / 16.94 / 24.96 / 31.94 s）；
    c8 × 512 89.3 → 79.1 s（TTFT 中位 47.7 → 41.07 s）；单条 65k 的 TTFT 约 9.6~10 → 8.15 s；25 万 token 的 TTFT 45.9 → 40.03 s；纯解码不变。
    数值：每个钩子都按行和原路径对照过（开关见下），差在 bf16 舍入的量级（mix 的残差输出逐位相同；块输出因为稀疏注意力 + FP4 的 K/V 会放大 1 个舍入单位，
    平均相对差 0.3~1.1%，全注意力层大一些）。所以**输出不逐 token 相同**：7 万 token 级的输入，原路径自己连发两遍的 logprob 就差 0.4~0.6，开关前后差 1.3~1.6。
    质量对照（开对关，同一套题）：多针检索 360 个字段两边都是 360/360，验收脚本的找针两边都是 10/10，gsm8k 97/100（复核 99）对 98/100。
    开关：`SGLANG_HC_ROW_SHARD=0` 用回原路径（只作 A/B）；`SGLANG_HC_ROW_SHARD_MIN_ROWS=<行数>` 改门槛；
    `SGLANG_HC_ROW_SHARD_CHECK=1` 只做排查用——启动后前 3 个分片的 forward 里，每个钩子把原路径再算一遍、按行比差写进服务日志（`hc row shard check` 开头，只在 0 号卡，很慢）。

18. **GDN 层的因果卷积走镜像自带的厂商内核**（`dcu/start_qwen4.sh` 的 `Q4_HCU_CONV1D`，默认 1；不改 sglang 的文件，还是 33 个）。
    30 个线性注意力层（GDN）每个 prefill 块都要做一次宽度 4 的因果卷积（8192 个 token × 每卡 2048 个通道）。镜像里装着海光的 `causal_conv1d` 包
    （`causal_conv1d_fn_hcu`），sglang 只在设了 `SGLANG_USE_CAUSAL_CONV1D=1` 时才用它，默认走自己的 Triton 内核（一个程序串行处理 8 个 token、每次一行 256 个通道）。
    启动脚本现在默认把这个环境变量设上，服务日志里有一行 `Using HCU causal_conv1d for GDN decode/prefill`。
    单卡微基准（每卡 2048 个通道，宽度 4）：一条 8192 token 的块每层 1.56 → 0.29 ms，4 条 8192 混在一批 9.92 → 6.97 ms。
    端到端（同一个包只差这个环境变量，各一次启动、解码图都是快的）：单条 65k 的 TTFT 8.13~8.18 → 7.81~7.87 s；
    c4 × 65k × 512 43.2 → 42.1 s（TTFT 9.13 / 16.99 / 25.01 / 32.00 → 8.82 / 16.36 / 24.08 / 30.83 s）；c8 × 512 79.0 → 77.0 s（TTFT 中位 41.05 → 39.59 s）；纯解码不变。
    数值：11 组形状（首块 / 续块、多条混合、长短混合含长度 0、占位槽、短序列）对照，回写进状态池的值和镜像内核**逐位相同**；
    输出不逐位相同，看到的差都是 bf16 的最后一位（如 0.0588 对 0.0591，乘积在 fp32 里累加的顺序不同），所以和第 17 条一样只能比格式 / 评分。
    质量：验收脚本 **11/11**（`--quick`），gsm8k 96/100（人工复核 99：题 3、7 是 `####` 后面带解释，42 是噪声题，38 真算错），
    多针检索（2 万 / 3.2 万 / 6.4 万 / 7.3 万 token 各 5 份）200/200，真实调用记录 5 条（含 2 条带图片）内容和格式没问题。
    我自己也写过一个按二维分块的 Triton 替代内核（结果和镜像内核逐位相同），单条 8192 要 1.9 ms，比镜像的还慢，没有放进包里。
    开关：`Q4_HCU_CONV1D=0` 用回 sglang 的 Triton 内核（只作 A/B）；外面已经设了 `SGLANG_USE_CAUSAL_CONV1D` 的以外面为准。

19. **PLE 短卷积的 prefill 内核**（新增 `srt/layers/hc_ple_conv.py`，`srt/models/qwen4_exp.py` 里接线）。
    每个 prefill 块的最前面（PLE 层）要对 8192 个 token 做一次通道数 8192、宽度 4、膨胀 3 的因果卷积，再 silu、加残差。
    镜像的 extend 路径是「取状态 → 建补齐的零张量 → scatter → cat → MIOpen 深度卷积 → 转置 → 按行取回 → silu → 加残差 → where」，
    一个 8192 token 的块里 cat（转置视图）14.3 ms、转置拷贝 8.4 ms，卷积本身 1.6 ms，一共约 26 ms——搬数据的比算的多十几倍。
    现在换成一个 Triton 内核：每个程序负责一个 token 的一段通道，直接按行读输入，4 个抽头是同一条请求里往前数 9 / 6 / 3 / 0 个 token，
    不足的去这条请求的状态里取，乘权重、fp32 累加、silu、加残差，直接写输出那一行；状态回写（每条请求一份，带快照的再一份）用一个小内核先采集再写回。
    单卡微基准：一个块 27.9 → 2.0 ms（三条长短不一的请求拼成一块：35.4 → 2.0 ms）。
    数值：输出和回写以后的状态都和原路径**逐位相同**（`tests/hc_ple_conv_test.py`：10 种批次形状，含一条占满一块、几条拼成一块、
    长度不到状态长度 9、夹着长度 0 的请求、带不带快照、快照目的地和工作槽撞上；输出缓冲区先填 NaN 再比）。
    端到端（同一个包只差开关，各一次启动、解码图都是快的）：单条 65k 的 TTFT 7.84 / 7.81 / 7.87 → 7.63 / 7.62 / 7.65 s；
    c4 × 65k × 512 41.9 → 41.2 s（TTFT 8.78 / 16.29 / 24.01 / 30.72 → 8.53 / 15.82 / 23.30 / 29.85 s）；c8 × 512 77.0 → 74.7 s（TTFT 中位 39.57 → 38.34 s）；
    c4 / c8 × 63k × 2048 74.0 → 73.3 s、123.1 → 122.9 s；纯解码不变（两次启动差在 2% 以内）；12 条 gsm8k 贪心解码（temperature 0）的输出逐字相同。
    质量：开着内核那次启动上 gsm8k 跑了两遍，96/100（人工复核 98）和 98/100（181.2 tok/s，总墙钟 149.9 s），验收脚本 **11/11**（`--quick`）；
    真实调用记录这一条没有单独重抽（它和原路径逐位相同）。
    解码不经过这里（镜像自带的融合内核）；target-verify、行的排法不是 extend 的那种、形状 / dtype 不满足时返回 `None`，走原路径。
    开关：`SGLANG_HC_PLE_CONV=0` 用回原路径（只作 A/B）。
20. **稀疏注意力的 prefill 内核**（新增 `srt/layers/hc_sparse_prefill.py`，`srt/layers/attention/qwen_sparse_attn_backend.py` 里接线）。
    全注意力层（10 层）prefill 时每个 query 只在 indexer 选中的 2051 个 token 上做注意力。镜像的路径（flash_attn 的 `sparse_gqa_attn_func`）每个 query 行各读各的 K/V：
    一行约 2.1 MB，相邻的行选中的其实差不多，带宽花在重复上——65k 上下文一块 8192 行一层 10~40 ms，一条 65k 请求十层合计约 1.7 s。
    现在换成「16 行共享 key 的精确稀疏注意力」：两个 Triton 内核，先求这 16 行选中的 key 的并集，再只在并集上过一遍在线 softmax；结果和逐行算的一样，不是近似。
    拿服务里的真实输入存下来量（单卡，一层）：一条 65k 请求的 7 块合计 168.6 → 45.7 ms，最后一块 40.5 → 9.7 ms。
    数值：不是逐位相同——对纯 fp32 的均方根误差是原内核的 0.92 倍，两者的输出相差不超过一个 bf16 台阶（`tests/hc_sparse_prefill_test.py`）。
    端到端（和第 19 条那版比，各一次启动、解码图都是快的）：单条 65k 的 TTFT 7.63 → 7.15 s；c4 × 65k × 512 41.2 → 39.1 s（TTFT 8.53 / 15.82 / 23.30 / 29.85 → 7.88 / 14.89 / 21.95 / 27.98 s）；
    c8 × 512 74.7 → 71.4 s（TTFT 中位 38.34 → 36.06 s）；c4 / c8 × 63k × 2048 73.3 → 71.9 s、122.9 → 119.0 s；纯解码不变。
    质量：12 条 gsm8k 贪心解码的输出和第 19 条那版逐字相同；gsm8k 97/100（人工复核 99，177.1 tok/s），验收脚本 **11/11**（`--quick`），
    多针检索串行 200/200、4 并发混合批 160/160，真实调用记录重抽 5 条（含 2 条带图片）看过没问题。
    行数少的时候（不到 1024 行，或者不到 512 行且上下文不到 32k）一块一个程序占不满卡，原内核更快，不接；解码、target-verify 不经过这里；
    下标表的构造、dtype、head_dim 对不上时返回 `None`，走原路径。
    **踩的坑（以后往服务里加 Triton 内核都要注意）**：Triton 按参数的「特征」（整数是不是 1、是不是 16 的整数倍；指针是不是 16 字节对齐）各编一份，
    每种特征第一次用到时现编，一个内核编一次 2.4 s。第一版有三种量在变（请求数、块数、指针是不是对齐），两个内核一共编了 6 份，
    而且全是服务开始以后才编的，每次都把引擎卡住几秒：一次启动里日志上现编 28 次，单条 65k 的 TTFT 10.85 s，c4 × 512 是 46.6 s、三条请求的 TTFT 里各有一次卡顿。
    现在：请求数不参与特征、块数向上取到 16 的整数倍、工作区各段都对齐，两个内核各只有一份；后端初始化时先编好（`hc_sparse_prefill_warmup()`，引擎启动多几秒）。
    修完的这次启动日志里现编 0 次，单条 65k 7.13~7.17 s，c4 × 512 39.1 s。卡上自检按服务里的 48 种形状数过编译的份数（两个内核各 1 份）。
    开关：`SGLANG_HC_SPARSE_PREFILL=0` 用回原路径（只作 A/B）；`SGLANG_HC_SPARSE_PREFILL_CHECK=1` 每次同时跑原内核、记两者的差（只做排查，很慢）。

21. **慢的解码图改到更大的图上回放，抓图列表里多抓一张用不到的**（`srt/model_executor/runner/decode_cuda_graph_runner.py` 里纯新增 155 行；
    启动脚本 `dcu/start_qwen4.sh` 的默认抓图列表从 `1 2 4 8 12 16` 改成 `1 2 4 6 8 12 16`）。
    现象：这张卡的镜像上，每次启动总有一两张解码图慢一倍——每步多 16~20 ms，落到这张图上的并发速度只剩一半（bs4 慢时 c4 约 105，正常 214）。
    同一次启动内很稳定，以前的做法是抽到慢图就重启。
    查到的事实：慢在卡上，4 个 rank 一起慢；图里每 3~4 个内核就有一次约 65~75 µs 的停顿，停在厂商 HIP 运行时的派发路径里；
    和图里有哪些内核无关，和代码、显存布局有关而且是确定的——重抓同一张图没用，重抓前往前派发小内核、先占住显存都没用；
    10 个 HIP 图分发相关的环境变量逐个试过（每个一次启动），都没用。根因没找到。
    哪张图慢取决于抓图时的流程。这一版上：启动时给每张图量过一遍的流程（第 21 条默认开着），二十来次启动（十几次默认列表，其中 10 次是试 HIP 开关）里慢的都是第 4 张抓的那张图
    （列表 `1 2 4 8 12 16` 时十几次都是 bs4，`1 2 4 6 8 12 16` 时四次启动都是 bs6），bs16 是快的（c16 494~499）；
    不量、不改道的原流程（`SGLANG_HC_GRAPH_ROUTING=0`，一次对照启动）和第 20 条以前的各版一样，是两张慢：这版是 bs4 和 bs16
    （c4 106~109、c16 294~296，c2 111），以前的版本多是 bs2 和 bs16（c2 47~61、c16 274~303）。
    也就是说启动时把每张图回放几遍会改变哪张图慢。"第 4 张"是经验规律、不是证出来的机制，包里的代码一变就可能不成立，所以不能只靠它。
    做法：① 抓图列表里加一张平时用不到的 bs6，它正好排在第 4 个，让慢图落在它上面；
    ② 抓完图以后每张图在服务回放它的那条流上量一次（预热 3 次、回放 20 次，量前后 4 个 rank 各对齐一次，各 rank 取最大值），
    比其余各图拟合出来的直线高 6 ms 以上的算慢；垫到慢图上的批次改垫到比它大的最小一张健康图上（bs1 也一样）；
    最大的那张图慢了没有地方改，只在日志里报警。
    启动日志里有一行 `HC decode graph timing (ms/step) bs1=13.1 bs2=15.9 bs4=15.6 bs6=34.8 bs8=19.7 bs12=23.3 bs16=25.7; slow [6]; replay on larger graph bs6->bs8`，
    启动脚本起来以后把它打印成"解码图每步耗时 …"。
    代价：多抓一张图、多量一次（这次启动日志里解码图一共抓了 10.0 s，含量图）；批大小 5、6 的批次在 bs8 的图上跑，每步多约 2 ms（19.7 对 15.6 ms）；
    `MAX_RUNNING` 改到 16 以下时 `Q4_GRAPH_BS` 要跟着改。
    端到端：只做②不改列表是保底（默认列表，bs4 慢 → 改到 bs8：c4 174.1，c4 × 65k × 512 43.0 s，c4 × 63k × 2048 86.3 s）；
    ①+② 的四次启动里 1 / 2 / 4 / 8 / 12 / 16 六档全是快的：纯解码（输出 256 token）c1 69.4~69.8 / c2 111.1~111.6 / c4 213.4~216.0 / c8 330.9~335.7 /
    c12 412.6~427.3 tok/s，c16 494.4~499.4；64k 四档见表。和第 20 条那版比，c2 从 59 到 111、c16 从 294 到约 495；c4 / c8 的几档在启动之间的波动内。
    质量：解码的算术没动。gsm8k 两个启动 95 / 96（人工复核都是 99），验收脚本 11/11，CC 5 条两个启动各重抽看过。
    样本 2（带截图改 SVG）思考很长：6 次重发里 5 次是合法的工具调用（思考 895 / 8502 / 9771 / 14616 / 7597 token），
    1 次 16,384 token 的上限用在了思考上、没有输出工具调用（`stop=max_tokens`）。这是模型在这个任务上的采样波动，格式都对。
    开关：`SGLANG_HC_GRAPH_ROUTING=0` 关②（也不量，回到原来的行为）；`Q4_GRAPH_BS=` 空串用 sglang 默认的抓图列表，
    `Q4_GRAPH_BS="1 2 4 8 12 16"` 是上一版的列表。关了补齐（`disable_padding`）、target-verify 的 ragged 模式、pdmux 或 MLP 的 TP gather 时不做改道。

为什么不做三方合并了：海光版的 Qwen3.8 支持是自己 backport 的，和上游不是同一份代码，PR 的补丁块大面积对不上
（16 个文件里 9 个冲突）。手移之后直接带完整文件更可靠，也不会漏。

22. **流式请求被客户端断开以后真的停下来**（`srt/managers/tokenizer_manager.py`，去掉 `abort_request` 里的 6 行判断，换成一段注释）。
    现象：客户端断开一条流式请求以后，这条请求照常 prefill、一直解码到 `max_tokens` 才停——白占运行位和算力，服务日志里一串
    `Received output for rid=… but the state was deleted in TokenizerManager`（实测 8 条流式请求收到第一个 token 后断开，16 秒后 8 条都还在跑）。
    原因：断开时 `StreamingResponse` 先把 `generate_request` 这个生成器关掉，它的异常处理里把这条请求的状态从 `rid_to_state` 里丢了；
    两秒以后响应的后台任务来取消，`abort_request` 里有一段"请求的状态已经不在了就不发取消"，取消被吞掉。上游也是这么写的，不是海光加的。
    改法：状态在不在和调度进程要不要取消是两回事，这段去掉，取消照常发（调度进程里找不到对应请求时什么都不做）。
    非流式请求不受影响（它是另一条路：4 秒一次的断开检查来取消时状态还在）。验证：`dcu/abort_check.py` 第 1、4 项。
    同一个文件里另有两处小的（2026-12-09 晚些补的，一共 3 处改动，`selftest.py` 按原文件逐处核对）：
    - **断开以后立刻取消，不等两秒**：0.5.18 把取消放在响应的后台任务里（`create_abort_task`，先 `sleep 2` 再发）。上面那段去掉以后
      取消能发到了，但还是要等 2 秒：实测断开以后这条请求又解码了 143 步。现在 `generate_request` 的异常处理里丢了状态就马上把取消发出去
      （只管生成器被关掉 / 被取消这两种情况，也就是客户端断开；校验没过、请求还没发出去的那种普通异常不发）。
    - **`Received output for rid=… but the state was deleted` 每条请求只记一行**：取消在路上的那几步原来每步一行（一次断开 143 行）。现在断开以后只有 1 行。

23. **`/v1/messages` 接口和真实客户端对得上**（三个文件，都是 2026-12-09 按我们在 0.5.12 上的三个接口补丁逐项对到 0.5.18 上的）。
    - `srt/entrypoints/anthropic/protocol.py`（+78 / −27）：`thinking` 的取值原来校验得严，真实客户端（一个 agent 编程工具）发的是
      `thinking: {type: adaptive, display: updates}`，原版 `display` 只收 `summarized` / `omitted`，整个请求 400。现在不认识的值丢掉、记一条日志，请求照常；
      `type` 之间不该同时带的字段（`disabled` 带 `budget_tokens`、`adaptive` 带 `budget_tokens`、`budget_tokens` 小于 1024）也是丢掉而不是报错。
      `output_config`（`effort` 等）同样放宽。**`thinking.type` 不在 `enabled` / `disabled` / `adaptive` 里的仍然 400**。
    - `srt/entrypoints/anthropic/serving.py`（+12 / −2，两处）：
      工具结果里的 `tool_reference` 项，Qwen4 的对话模板不认（`unsupported content part type`），原版整个请求 500；转成一行文字 `[tool: 名字]`。
      流式的最后一个 `message_delta` 里 `usage` 带上 `input_tokens` 和 `cache_read_input_tokens`（原版只带 `output_tokens`，输入只在 `message_start` 里）。
      原因：有的 API 网关统计用量只读 `message_delta.usage`，原版的话它记到的输入和缓存命中都是 0（2026-12-09 接到真实流量以后发现的）；
      0.5.12 的接口补丁里这里也是三个都带。`message_start` 里照原样保留（Anthropic 的客户端 SDK 对 `message_delta` 里的输入是覆盖不是累加，不会算重）。
    - `srt/multimodal/processors/qwen_vl.py`（+43）：用户 / 工具结果正文里字面量写的 `<|image_pad|>` / `<|video_pad|>`。sglang 是先把对话模板渲染成字符串再重新分词的，
      分不清模板放的占位符和正文里的字面量：带图片时占位符多一个 → 400，不带图片时字面量被当成没有图片的空位丢掉（HTTP 200，但模型看到的正文缺一截）。
      现在只对 `qwen4_exp` 生效：模板放的占位符都包在 `<|vision_start|> … <|vision_end|>` 里，先保护起来；其余的中间插一个零宽空格，分词以后就是普通文字。
    验证：`dcu/check_messages_api.py` 按真实请求里出现过的字段形状发 16 条到 `/v1/messages`（容器里跑，`python3 dcu/check_messages_api.py <端口> <模型名>`），应该全是 HTTP 200，流式的 `message_delta` 里 `usage` 带输入和输出（不对的最后一行会写出来，退出码 1）。

24. **K/V 池按 token 连续存**（`dcu/start_qwen4.sh` 的 `Q4_HND_KV`，默认 1；改 `srt/layers/attention/qsa/sparse_attn.py` 和 `qwen_sparse_attn_backend.py`，还是 40 个文件）。
    解码时每个全注意力层要先把索引器选中的 2051 个 token 的 K/V 从池子里取到一起（压实），再交给第 14 条的内核。
    镜像默认的排布里 V 是 `[页, 头, 维度, 页内位置]`：取一个 token 的 256 个数要跨 256 条缓存行（多搬 16 KB）。
    镜像的池子本来就带一个开关 `SGLANG_USE_HND_KVCACHE`，开了 K、V 都是 `[页, 头, 页内位置, 维度]`；镜像在这种排布下走的是一个通用的 Triton 内核，
    包里换成和默认排布同一个内核（只差 V 的步长；这个内核批大小、长度都不另编，每种排布只编一份（请求下标 int64 / int32 各算一份，服务里是固定的）），结果和默认排布下的压实、和 torch 都逐位相同。
    服务里的 A/B（2026-12-10，网关服务，同一个脚本、只差这个开关、两次启动）：TTFT 没变（瓶颈在 prefill）；
    4 并发 × 65k × 512 **39.35 → 38.86 s**，8 并发 × 65k × 512 71.5 → 71.3 s，4 并发 × 64k × 2048 71.6 → 70.7 s，8 并发 120.6 → 118.6 s；
    命中的 64k 单条（输出 512 token）69.4 → 70.6 tok/s；gsm8k 97 → 97。短输入的纯解码两次启动差 0~2.5%（c1 69.9 → 70.3、c4 213.8 → 218.0、c12 418.0 → 428.9 tok/s），
    在启动之间的波动里，不算这一条的功劳。服务里的剖析（开着它）：压实一层约 13 µs（c1 × 64k）、71 µs（c8 × 64k）。
    **单卡微基准量出来的不是这个数**（那里位置→槽位是打乱的：默认排布一层 c1 196 µs、c8 1240 µs，比服务里大好几倍），所以这一条只认服务里的 A/B。
    开关：`Q4_HND_KV=0` 用回镜像默认的排布（只作 A/B）；外面已经设了 `SGLANG_USE_HND_KVCACHE` 的以外面为准。

25. **索引器解码打分换成 Triton 内核**（`srt/layers/attention/qsa/mqa.py`，还是 40 个文件；环境变量 `SGLANG_QSA_IDX_DEC_FAST`，默认开）。
    解码时每个全注意力层，索引器要给这一步的 query 对全部上下文的压缩键打一遍分（选 2051 个 token 用）。原来走 tilelang 内核：
    在 gfx928 上，8 并发 × 64k 时一步里 10 层合计约 2.05 ms，是解码里跟长度走的最大一项。
    包里加了同算法的 Triton 内核（一块 128 个键、512 个程序、4 个 warp，头数在内核里补到 16；只编一份，长度和页数都不另编，后端初始化时编好），
    结果和 tilelang 版**对得上**：卡上自检的 14 种情形里两边逐位相同（自检判的是相对误差 ≤ 1e-5——两边都是 bf16 乘、fp32 加，加的顺序不同，所以不保证总是逐位相同）。
    指针不是 16 字节对齐时不接，走原来的路径。
    服务里的 A/B（2026-12-10，常驻服务；同一个包文件、只差这个开关，各两次启动、每次各跑两遍；每步时间只数各条请求都出了首字以后的窗口）：
    短上下文（约 2k）没差别——c1 13.7 对 13.6 ms/步、c4 19.4 对 19.4、c8 26.6 对 26.8，都在两次启动之间的波动（约 1 ms/步）里；长上下文才有：

    | 每步时间 | tilelang | Triton | 差 |
    |---|---|---|---|
    | 1 并发 × 64k | 14.22 ms | 14.00 ms | −1.4% |
    | 8 并发 × 16k | 28.1 ms | 27.2 ms | −3.3% |
    | 8 并发 × 64k | 30.9 ms | 29.1 ms | −6% |

    全链路（默认配置的一次启动）：64k 四档 **38.5 / 70.1 / 69.5 / 114.2 s**（第 24 条那版的默认配置那次启动 38.84 / 70.90 / 70.73 / 117.74 s，
    即快 0.9% / 1.1% / 1.7% / 3.0%），TTFT 不变（瓶颈在 prefill）；短输入的纯解码和 gsm8k 在波动里。
    服务里的剖析（8 并发 × 64k）：每步 10 个 `_triton_qsa_mqa_decode_kernel`，原来的 `kernel_kernel` 一个都没有；记在新内核名下的时间 422 µs/步
    （第 24 条那次的 `kernel_kernel` 名下 2051 µs/步）。**这份 trace 的逐内核时长会在相邻内核之间错位**，这两个数只当参考，去留是按上面的 A/B 定的。
    开关：`SGLANG_QSA_IDX_DEC_FAST=0` 走回 tilelang（只作 A/B）。

26. **稀疏注意力的解码直接从池子里取数**（`srt/layers/hc_sparse_decode.py` +140 行、`qwen_sparse_attn_backend.py` +22 / −1，还是 40 个文件；环境变量 `SGLANG_HC_SPARSE_DECODE_FUSED`，默认开）。
    解码时每个全注意力层原来是两步：先把选中的 2051 个 token 的 K/V 从分页的池子里压实到一块连续的缓冲区（第 24 条的内核），再交给第 14 条的注意力内核。
    第 25 条以后的剖析里（8 并发 × 64k）这两步一层合计约 0.12 ms。包里加了把两步合成一步的 Triton 内核 `_dec_partial_paged`：按页表直接从池子里取 K/V，
    分段和合并沿用第 14 条的；批大小只按段数各编一份（批 1~16 是 65 / 33 / 22 / 13 / 8 段，共 5 份，请求下标 int64 / int32 各算一套），长度和页表都不另编，
    都在抓解码图的时候编好。只在池子按 token 连续存（第 24 条，默认）、不是 fp8 的 K/V 时接管，别的情形走原来的两步。
    结果和原来的两步**逐位相同**（卡上自检：位置→槽位的映射打乱的和连续的各一遍 × 请求下标 int64 / int32 × 批 1 / 2 / 4 / 6 / 16，长短不齐、0 个有效 key 都有；
    图里抓图后只改长度和下标再重放；判的是 `torch.equal`，逐位相同是这些情形里录出来的现象）。
    服务里的 A/B（2026-12-10，常驻服务；同一份包文件、只差这个环境变量，各两次启动、每次各跑两遍；每步时间只数各条请求都出了首字以后的窗口）：

    | 每步时间 | 压实 + 注意力（两次启动） | 直接取数（两次启动） | 差 |
    |---|---|---|---|
    | 1 并发 × 2k | 13.50 ~ 13.58 ms | 13.41 ~ 13.50 ms | 没差别 |
    | 4 并发 × 2k | 19.21 ~ 19.34 ms | 18.91 ~ 19.06 ms | 没差别 |
    | 8 并发 × 2k | 26.31 ~ 26.62 ms | 25.65 ~ 25.80 ms（另有一遍 30.44，原因没查到） | 没差别 |
    | 1 并发 × 64k | 13.90 ~ 13.93 ms | 13.81 ~ 13.88 ms | −0.08 ms |
    | 4 并发 × 64k | 20.17 ~ 20.57 ms（另有一遍 23.07） | 19.85 ~ 20.22 ms | −0.1 ~ −0.3 ms |
    | 8 并发 × 64k | 27.98 ~ 29.09 ms | 27.31 ~ 27.71 ms（另有一遍 30.47，原因没查到） | −0.5 ~ −0.9 ms（约 2~3%） |

    16k 上也有：8 并发 27.1 ~ 27.3 → 26.3 ~ 26.5 ms，4 并发 19.4 ~ 19.8 → 19.1 ~ 19.6 ms，1 并发差 0.07 ms。全链路（各一次启动）：64k 四档 **38.4 / 69.6 / 68.5 / 113.0 s**，原来 38.5 / 70.5 / 69.4 / 114.7 s
    （快 0.3% / 1.3% / 1.3% / 1.5%）；命中的 64k 单条 72.4 对 72.3 tok/s；短输入的纯解码在波动里（c1 70.6 / 70.9 对 70.7 / 70.8，c8 338.7 / 341.9 对 337.7 / 339.4）。
    单卡微基准按服务里的槽位映射量的是 8 并发每层 157.5 → 69.4 µs（合每步约 0.9 ms），和服务里量的对得上；
    去留按服务里的数。收益小；没差别的档上也没看到变慢，采纳为默认。
    默认配置的一次启动（17:56，正式包、正式启动脚本）：纯解码 c1 70.8 / c2 111.3 / c4 216.8 / c8 340.4 / c12 423.1 / c16 505.6 tok/s；
    64k 四档 **38.2 / 69.6 / 68.6 / 113.1 s**；命中的 64k 单条 TTFT 0.22 s / 72.7 tok/s；就绪后现编 0 次。
    开关：`SGLANG_HC_SPARSE_DECODE_FUSED=0` 走回「压实 + 注意力」两步（只作 A/B）。

## 怎么用

**全部在容器内执行。** 脚本只用标准库；**不要加 `python3 -I`**（隔离模式会挡掉 `PYTHONPATH`）。

```bash
# 容器的起法见 [../README.md](../README.md)（scripts/run_container.sh）：本目录挂到容器里的 /mydata/qwen4-port，
#             模型目录只读挂进容器，带上 -e HIP_VISIBLE_DEVICES=<用哪几张卡>，--network=host
cd /mydata/qwen4-port          # 环境变量镜像里已配好，不 source /opt/dtk/env.sh 也能 import torch

Q4_MODEL_PATH=<模型目录> python3 port.py preflight   # 1) 只读体检；约 20 分钟，大头是 [5/5] 的 19 个自检脚本各起一个进程、每个都先把 torch 和 sglang 导一遍；要占一下卡。--static-only 只核对文件，不导入任何东西
python3 port.py apply                # 2) 备份 + 替换（幂等；重复跑不写文件）
HIP_VISIBLE_DEVICES=0,1,2,3 MODEL_PATH=<模型目录> bash dcu/start_qwen4.sh --dry-run   # 3) 先看命令
HIP_VISIBLE_DEVICES=0,1,2,3 MODEL_PATH=<模型目录> bash dcu/start_qwen4.sh            #    再起（端口 30400）
python3 dcu/validate_qwen4.py --quick                                              # 4) 验收

python3 port.py status               # 随时查：40 个文件各自什么状态
python3 port.py revert               # 还原成打补丁之前的样子（逐字节）
```

不想改安装目录（只是试一下）：`python3 port.py overlay` 在 `/tmp/qwen4-overlay` 生成一棵符号链接农场，
`PYTHONPATH=/tmp/qwen4-overlay` 起服务即可；或者起服务时带 `Q4_OVERLAY=1`。

| 返回码 | 含义 |
|---|---|
| 0 | 完成 / 没有阻塞项 |
| 1 | 有没做成的：`preflight` 有阻塞项；`apply`/`revert` 有文件没处理；`status` 没到 40/40 |
| 2 | 用法或环境错误（找不到 sglang、`--sglang-root` 不是 sglang 目录、镜像版本不是 0.5.18） |

### apply 怎么决定能不能写

写之前逐个核对已安装文件的 sha256，**全有或全无**（有一个对不上就一个都不写）：

| 已安装文件的状态 | 含义 | `apply` | `revert` |
|---|---|---|---|
| `PRISTINE` | 和包里 `base/` 的镜像原文件逐字节相同 | 备份到 `state/backup/` 后替换 | — |
| `NEW_ABSENT` | 新增文件，位置是空的 | 写入 | — |
| `PATCHED` | 已经是补丁版 | 跳过 | 还原 |
| `MODIFIED` | 既不是原文件也不是补丁版：**有人改过** | 拒绝；`--force` 才盖（先备份） | 默认不碰；`--force` 才还原成备份 |
| `FOREIGN_NEW` | 新增文件的位置上已经有别的东西 | 拒绝；`--force` 才盖（先备份） | 只有是这个包备份过的才还原，否则永远不删 |
| `MISSING` | 镜像里没有这个文件 | 拒绝；`--force` 才写 | — |

`state/backup/` 丢了也能还原（这时用包里的 `base/`）。**容器重建 = 回到镜像里的原始 sglang，要重新 `apply`。**
包里的文件改过以后重新 `apply` 会报 `MODIFIED`，确认是自己的改动就加 `--force`。

## 包里有什么

```
qwen4-port/
├── port.py        preflight / apply / status / revert / overlay（只用标准库）
├── selftest.py    本机自测：不需要 DCU、不需要装 sglang。python3 -I selftest.py（78 项）
├── base/          33 个镜像原文件（从容器里原样拷出来的，sha256 就是"这个镜像"的定义）
├── files/         40 个手移 / 改好的完整文件（33 个有镜像原文件 + 7 个新增）（路径相对 sglang 包根目录）
├── tests/         上游 PR 自带的 3 个 Qwen4 单测 + 卡上自检：QSA 内核（`qsa_gfx928_test.py`）、indexer 快速路径（`qsa_idx_fast_test.py`）、
│                 hc_mix 的确定性（`hc_mix_det_test.py`）和快速路径（`hc_mix_fast_test.py`）、K/V FP4 舍入（`kv_fp4_fast_test.py`）、
│                 解码路径的 `moe_align` / MoE 激活（`moe_dec_fast_test.py`）、少行数 MoE 融合（`hcu_small_moe_test.py`）、归一化 + 门控（`hc_norm_gate_test.py`）、
                 indexer 融合内核（`qsa_index_fused_test.py`）、lm_head 向量内核（`lm_head_vec_test.py`）、
                 小批量线性层向量内核（`linear_vec_test.py`）、采样融合内核（`topk_sample_test.py`）、
                 稀疏注意力的解码内核和 V 按 token 连续存时的压实（`hc_sparse_decode_test.py`）、索引器 top-k 的排序 / 并列定序（`topk_tie_test.py`）、
                 prefill 按行分片（`hc_row_shard_test.py`）、PLE 短卷积的 prefill 内核（`hc_ple_conv_test.py`）、稀疏注意力的 prefill 内核（`hc_sparse_prefill_test.py`）、
                 慢图的判定和改道表（`hc_graph_routing_test.py`）、索引器解码打分（`qsa_idx_dec_test.py`）；共 19 个
├── dcu/
│   ├── start_qwen4.sh      容器内起服务（默认值 = 验收用的配置）
│   ├── validate_qwen4.py   起来之后验收（解析器、思考开关、工具调用、长文本找针……）
│   ├── abort_check.py      取消请求的三条路径（第 15、22 条）：每条都要在日志里看到它真的走到了
│   ├── check_messages_api.py  按真实请求的字段形状发 16 条到 /v1/messages，应该全是 200，message_delta 的 usage 带输入和输出（第 23 条）
│   ├── topk_det.py         索引器 top-k 连调 8 遍看输出顺序（排查用）
│   └── moe_configs/        MoE GEMM 调参表（configs/ 里两张）+ 调参脚本和原始结果
└── state/         运行后生成：备份。不在包里，revert 靠它
```

`preflight` 五步：① 版本 + 逐文件核对 + 语法；② 在临时目录生成覆盖层（**不碰安装目录**）；③ 在一个进程里导入 27 个模块（有失败的才单独再起进程重跑一遍，分清是它自己导不进还是和别的模块一起才失败）并确认
`qwen4` 已登记到两个解析器里；④ 跑上游单测（跳过 1 个：它断言的 `FunctionCallParser.owns_tool_format()` 海光版没有）；
⑤ 卡上自检：QSA 内核、indexer 快速路径、hc_mix 的确定性、K/V FP4 舍入、`moe_align` 和 MoE 激活的解码路径、少行数 MoE 融合、归一化 + 门控、indexer 融合内核、lm_head / 线性层的向量内核、采样融合内核、稀疏注意力的解码内核，都和纯 torch / 原实现比，慢图的判定和改道表，索引器 top-k 的排序 / 并列定序和 torch 参考比，同时确认加载的是补丁版。

## 移植和改了什么

| 文件 | 改动 | 作用 |
|---|---|---|
| `srt/configs/qwen4_exp.py`、`srt/utils/hf_transformers/{config,common}.py` | +99 | 新增 `Qwen4Config` / `Qwen4MoeConfig`；认出 `model_type=qwen4 / qwen4_moe` 并映射到 `Qwen4ExpConfig` |
| `srt/models/qwen4_exp.py` | +348 / −22 | **prefill 的 hyper-connection 按行分片**（第 17 条）；PLE 短卷积的 prefill 内核的接线（第 19 条）；Qwen4 checkpoint 的 K/V FP4 舍入（和官方实现对齐精度）；PLE 的 causal conv 取行不用 ATen 高级索引（gfx928 上它每个 8192 块要约 150 ms，换成普通拷贝，结果相同） |
| `kernels/ops/quantization/fp4_fake_quant.py` | 新增 | 上面用的 FP4 假量化：torch 版 + 融合的 Triton 内核（HIP + Triton 上自动启用，和 torch 版逐位相同）。`SGLANG_KV_FP4_FAST=0` 用回 torch 版（只作 A/B） |
| `srt/function_call/qwen4_detector.py` | 新增 1114 行 | Qwen4 工具调用格式解析器 |
| `srt/function_call/{core_types,function_call_parser,utils}.py` | +59 | 登记解析器、支撑它的类型和工具函数 |
| `srt/parser/{reasoning_parser,template_detection,template_manager}.py` | +138 | `--reasoning-parser qwen4`、模板探测 |
| `srt/entrypoints/openai/{protocol,serving_chat,serving_responses}.py` | +200 / −23 | 思考内容、工具调用在 OpenAI 接口上怎么吐 |
| `srt/layers/attention/qsa/sparse_attn.py` | +120 / −11 | **gfx928 专用内核配置表**（见下）；**V 按 token 连续存时的压实**（第 24 条）：和默认排布共用一个内核和启动函数，只差 V 的步长 |
| `srt/layers/attention/qsa/qsa_indexer.py` | +63 / −12 | RoPE 缓存一次扩到 `context_length+1`，去掉每个全注意力层每个 prefill 块的 `positions.max().item()` 同步；**indexer 的归一化 / RoPE / 写缓存换成镜像自带的融合内核**（第 10 条：fp32 的 cos/sin 表、解码 q 补到 16 个头）。`SGLANG_QSA_IDX_FUSED=0` 用回原路径（只作 A/B） |
| `srt/layers/attention/qsa/mqa.py` | +241（只增不减） | **indexer 打分换成 Triton 内核**（见"性能"）：8192 行对 2048 / 8192 / 16384 键，tilelang 1.05 / 9.0 / 36 ms → 0.37 / 1.14 / 2.24 ms。只在 HIP + Triton + head_dim 是 2 的幂（≥16）+ 头数 ≤16 时启用；`SGLANG_QSA_IDX_FAST=0` 用回 tilelang（只作 A/B）。**解码时的打分也换成 Triton 内核**（第 25 条）：和 tilelang 版逐位相同；`SGLANG_QSA_IDX_DEC_FAST=0` 用回 tilelang（只作 A/B） |
| `srt/layers/hyperconnection.py` | +209 / −5 | **prefill 用的 mix 换了两个 GEMM 的干法**（行数 ≥1024 时 down 权重用预转成连续布局的副本做 `mm`、up 权重拆 8 批做 `bmm`；`SGLANG_HC_MIX_FAST=0` 用回原路径）；**解码时的归一化 + 门控 + combine 融合**（第 9 条：combine 留给下一个 mix 用，mix 核对是不是自己） |
| `srt/layers/hc_mix_triton.py` | +552 / −44 | hyper-connection 的 mix：原子加换成固定顺序的三个内核（正确性 + 快）。`SGLANG_HC_MIX_V1=1` 用两内核版，`SGLANG_HC_MIX_ATOMIC=1` 用回原来的内核，`SGLANG_HC_MIX_FUSED=0` 关掉融合路径（都只作 A/B）；文件末尾是归一化 + 门控、combine 的三个内核（第 9 条，`SGLANG_HC_NORM_GATE=0` 关掉） |
| `srt/layers/hcu_small_moe.py` | 新增 315 行 | **少行数 MoE 整块融合**（第 8 条）。`SGLANG_HC_SMALL_MOE=0` 关掉，`SGLANG_HC_SMALL_MOE_ROWS` 改行数上限（默认 16） |
| `srt/models/qwen2_moe.py` | +128 | `Qwen2MoeSparseMoeBlock` 里接第 8 条：条件都满足（HIP、≤16 行、topk 8、256 个专家、形状对得上）才走，否则原路径 |
| `srt/layers/moe/moe_runner/triton_utils/fused_moe.py` | +36 | MoE 激活 silu·mul 换成一个 Triton 内核（2048 行 × 128 列：12 → 3.9 µs）。`SGLANG_MOE_ACT_TRITON=0` 用回原内核 |
| `srt/layers/logits_processor.py` | +91 | lm_head 的向量内核（第 11 条）。`SGLANG_HC_LM_HEAD_VEC=0` 用回库 GEMM（只作 A/B） |
| `srt/layers/quantization/unquant.py` | +96 | 小批量线性层的向量内核（第 12 条）：表里的 (N, K, M) 才走。`SGLANG_HC_LINEAR_VEC=0` 用回 `F.linear`，`SGLANG_HC_LINEAR_VEC_LOG=1` 把走过的形状记进日志 |
| `srt/layers/hc_topk_sample.py` | 新增 239 行 | top-k / top-p / min-p 采样融合内核（第 13 条） |
| `srt/layers/sampler.py`、`srt/sampling/sampling_batch_info.py` | +114 / −0 | 接第 13 条：非贪心的一步先试融合内核；主机侧多维护一份 top_k 列表（`top_ks_cpu`），跟着 filter / merge 变 |
| `srt/layers/hc_sparse_decode.py` | 新增 381 行 | 稀疏注意力的解码内核（第 14 条）：分段 + 合并两个 Triton 内核；第 26 条加了直接按页表取数的一份（`_dec_partial_paged`）。`SGLANG_HC_SPARSE_DECODE=0` 用回镜像的路径，`SGLANG_HC_SPARSE_DECODE_SPLIT=<n>` 固定最多分几段，`SGLANG_HC_SPARSE_DECODE_FUSED=0` 走回「压实 + 注意力」两步（都只作 A/B） |
| `srt/layers/hc_ple_conv.py` | 新增 276 行 | **PLE 短卷积的 prefill 内核**（第 19 条）：输出和原路径逐位相同。`SGLANG_HC_PLE_CONV=0` 用回原路径（只作 A/B） |
| `srt/layers/hc_sparse_prefill.py` | 新增 292 行 | **稀疏注意力的 prefill 内核**（第 20 条）：求并集 + 注意力两个 Triton 内核，不逐位相同。`SGLANG_HC_SPARSE_PREFILL=0` 用回原路径（只作 A/B） |
| `srt/layers/attention/qwen_sparse_attn_backend.py` | +143 / −10 | 解码取 K/V 之前的压实按池子的排布走（第 24 条）；池子按 token 连续存时解码先试第 26 条的直接取数；解码时先试第 14 条的内核、prefill 时先试第 20 条的内核，不适用（返回 `None`）走原来的路径；后端初始化时把第 20 条的内核编好 |
| `srt/managers/scheduler.py` | +17 / −1 | **取消请求不再打死调度进程**（第 15 条）：补上镜像里调了却没带进来的 `_make_abort_req`；等待队列里取消时不再调用不存在的 `beam_coordinator` |
| `srt/managers/tokenizer_manager.py` | +7 / −6 | **流式请求被客户端断开以后真的停下来**（第 22 条）：`abort_request` 里不再因为状态已经丢了就不发取消 |
| `srt/entrypoints/anthropic/protocol.py` | +78 / −27 | **`thinking` / `output_config` 的取值放宽**（第 23 条）：不认识的丢掉、记日志，不再 400 |
| `srt/entrypoints/anthropic/serving.py` | +12 / −2 | **`tool_reference` 转成一行文字**（第 23 条），不再 500；流式的 `message_delta` 里 `usage` 带上输入和缓存命中（有的 API 网关从这里统计用量） |
| `srt/multimodal/processors/qwen_vl.py` | +43 | 正文里字面量的 `<|image_pad|>` / `<|video_pad|>` 不当成占位符（第 23 条，只对 `qwen4_exp`） |
| `srt/model_executor/runner/decode_cuda_graph_runner.py` | +155 | **慢的解码图改到更大的图上回放**（第 21 条）：抓完图逐张计时、判慢图，垫到慢图上的批次改垫到更大的健康图上。`SGLANG_HC_GRAPH_ROUTING=0` 关（只作 A/B） |
| `kernels/ops/elementwise/fast_topk.py` | +224 / −1 | **索引器 top-k 的输出定序**（第 16 条）。`SGLANG_HC_TOPK_SORT=0` 用回镜像内核的输出（只作 A/B）；另带排查用的日志 / 存盘钩子（`SGLANG_HC_TOPK_LOG`、`SGLANG_HC_TOPK_LOG_ROWS`、`SGLANG_HC_TOPK_DUMP`，默认都不开） |
| `srt/layers/moe/moe_runner/triton_utils/moe_align_block_size.py` | +解码专用路径 | `topk_ids.numel() ≤ 512` 时用三个小内核，每层 170 µs 降到 30~80 µs，输出和原实现逐元素相同；更大的（prefill）走原路径。解码路径后来又精简过一次，`SGLANG_MOE_ALIGN_LEAN=0` 用回精简前的 |
| `dcu/moe_configs/configs/triton_3_6_0/E=256,N=128,device_name=K100_AI{,_down}.json` | 新增 | MoE up / down GEMM 的 tile 配置。启动脚本用 `SGLANG_MOE_CONFIG_DIR` 指过去，不加就不生效 |

MoE 调参表：`dcu/moe_configs/moe_tune.py` 在卡上扫 tile 参数（结果在 `tune_results_{up,down}.json`，各 630 组），
`moe_pick.py` 按规则选出来写成 sglang 能读的配置文件。小 M（16）在调参器里量不准，保持 sglang 内置的默认值，解码走的就是它；
所以**这套表主要管 prefill；解码的提速来自 `moe_align`、`hc_mix`、少行数 MoE 融合、归一化 + 门控融合、indexer 融合内核、lm_head / 线性层的向量内核、采样融合内核和稀疏注意力的解码内核**（第 3、8~14 条）；第 15、16 条是修问题，不为提速。

**没移植**（PR 一共 66 个文件）：GDN / attention 后端改动、FP4-KV cache、`paged_experts`、多模态、Blackwell 专属内核、
`environ.py` 开关。这些都挂在 CUDA / Blackwell 条件后面，DCU 走海光自己的 attention 实现。
所以这个包让 Qwen4 **能加载、能出结果**，但**不包含上游为 Qwen4 做的 attention 优化**。

## QSA 崩溃（镜像 bug）

- **现象**：服务能起，第一个 >32 token 的请求进来后 4 个调度进程全死，日志里是
  `triton.runtime.errors.OutOfResources: out of resource: shared memory, Required: 67584, Hardware limit: 65536`，
  回溯在 `sglang/srt/layers/attention/qsa/sparse_attn.py` 的 `_sparse_gqa_prefill`。
- **原因**：海光版按设备名选配置表，K100_AI 不叫 "H20"，落到 `_L20_CONFIGS`；这张表里所有 `BLOCK_N=64, stages=2`
  的条目在 gfx928 上都超限。海光已有的兜底只对 `gfx936` 生效。prefill、带前缀的 prefill、decode 三个路径共用这张表。
- **修法**：`_get_best_config` 里加一条——`gcnArchName` 是 `gfx928` 就用单独的表 `(16, 1, 1)`（BLOCK_N=16、1 个 warp、1 级流水）。
- **为什么是 16/1/1**：在卡上扫了 48 种配置，40 种放得下（放不下的正好是 8 种 `BLOCK_N=64 / stages=2`）。16/1/1 在所有长度上都最快，
  比把原表条目缩小一档（64/8/1、32/8/2）快 2~3 倍：

  | 序列长度 | 16/1/1 | 64/8/1 | 32/8/2 |
  |---|---|---|---|
  | 512 | 0.19 ms | 0.64 ms | 0.62 ms |
  | 4096 | 9.6 ms | 21.4 ms | 22.0 ms |
  | 16384 | 50 ms | 106 ms | 110 ms |

  数值上两个内核（plain / chunk）都和纯 torch 参考对得上（bf16，max|diff| ≤ 0.016）。
- 这张表只调了 HQ=16、HKV=2、D=256 这一种形状（Qwen4 / Qwen3.8 用的），别的形状没测。

## 启动

`dcu/start_qwen4.sh` 的默认值（上下文长度是 12-08 按实际使用改成 262144 的，其余**就是真权重验收用的那一套**）：

`--tp 4 --dtype bfloat16 --context-length 262144 --mem-fraction-static 0.72 --max-running-requests 16 --trust-remote-code
--reasoning-parser qwen4 --tool-call-parser qwen4 --page-size 64 --mamba-radix-cache-strategy extra_buffer --disable-custom-all-reduce
--cuda-graph-bs-decode 1 2 4 6 8 12 16`，
**多模态模式**（不带 `--language-model-only`），不开 MTP，`--enable-cache-report`，`--decode-log-interval` 40。
**不能带 `--enable-mixed-chunk`**（脚本会拦住）：Qwen4 的稀疏注意力后端要求 prefill 批里每一行的前缀长度是压缩比的整数倍，mixed 把正在解码的请求并进 prefill 批，
设备端断言不成立，4 个调度进程全死；放开那条断言以后第一批还是崩，没继续查——它对卡顿的收益本来就小（每个 prefill 块跟着走 1 步，64k 的 prefill 期间多出不到 10 个 token）。
长期开着的服务把 `DECODE_LOG_INTERVAL` 调到 200（解码日志约 3 秒一行）。环境变量 `HIP_GRAPH_ACCUMULATE_DISPATCH=1`、`HIP_GRAPH_USE_CMD_CACHE=0`
（海光 Qwen3.8 配方同款）、`SGLANG_MOE_CONFIG_DIR`、`SGLANG_USE_CAUSAL_CONV1D=1` 和 `SGLANG_USE_HND_KVCACHE=1` 由脚本设。

| 项 | 说明 |
|---|---|
| `--trust-remote-code` | **必须**。镜像的 transformers 里没有 Qwen4 的 tokenizer / processor，走的是模型目录自带的代码（`tokenization_qwen4.py`、`processing_qwen4.py`，`tiktoken` 0.14.0 已装）。`TRUST_REMOTE_CODE=0` 关掉 |
| `--disable-custom-all-reduce` | **必须**。不带的话 decode 的 cuda graph capture 在 aiter 自定义 all-reduce 里 SIGSEGV |
| 多模态 | 默认开（`Q4_LM_ONLY=0`）。真权重下带图片的请求跑通了（抽样里两条带图）。图片的视觉塔在 TP=4 下算得对不对只有"看懂了截图"这一个旁证 |
| `--page-size 64`、`--mamba-radix-cache-strategy extra_buffer` | 海光 Qwen3.8 配方里带的，没单独去掉试过 |
| `HIP_GRAPH_*` 两个环境变量 | 和慢图问题无关（带上也慢、根因没找到；12-09 又逐个试了 10 个 HIP 图分发的开关，都没用），是照生产配方带的；`Q4_GRAPH_ENV=0` 不设 |
| `Q4_HCU_CONV1D` | 默认 1：GDN 的因果卷积走镜像自带的厂商内核（第 18 条），脚本据此设 `SGLANG_USE_CAUSAL_CONV1D=1`；`=0` 用 sglang 自己的 Triton 内核（只作 A/B） |
| `Q4_HND_KV` | 默认 1：K/V 池按 token 连续存（第 24 条），脚本据此设 `SGLANG_USE_HND_KVCACHE=1`；`=0` 用镜像默认的排布（只作 A/B） |
| `Q4_GRAPH_BS` | 解码图抓哪些批大小，默认 `1 2 4 6 8 12 16`：bs6 平时用不到，是故意加进去让慢图落在它上面的（第 21 条）。设成空串用 sglang 默认列表；`MAX_RUNNING` 改小的话要跟着改 |
| AMD 配方的 `--disable-radix-cache`、aiter 参数 | 没带，DCU 上没验证 |

- **编译缓存**：sglang 0.5.18 把 Triton / inductor 的缓存指到容器里的 `/root/.cache/sglang`，容器一重建就丢：实测每次启动现编 30 多次（TP0 上合计一分多钟，
  其中一部分是就绪以后头几条新形状的请求来了才编的，编的时候整个引擎停住；没挂缓存时第一次见到 64k 不命中的输入，那条请求 TTFT 18.4 s，编完以后 7.9 s）。
  长期用的服务在 `docker run` 里加 `-v <宿主机目录>:/root/.cache/sglang`，编过一次就不再编（`python3 dcu/start_qwen4.sh` 本身只管容器里面）。
- 显存（真权重实测，每卡）：KV 池 789,952 token，建完 KV 池、mamba 缓存和解码图后**每卡还剩约 19 GB**（64 GB 的卡；量的时候其中一张卡上别人占着约 4 GB）。
  4 条 64k（65536）的输入占 KV 池的 33%，8 条占 66%。上下文开到 262144 时 KV 池 789,888 token（只差 64 个），同样剩约 19 GB。
- checkpoint 里 39 GiB 的 n-gram（PLE）嵌入表是语言模型第 1 层的一部分，整张摊在卡上（TP=4 每卡约 10 GB，已含在权重里）。
- **256k 上下文**（2026-12-08，真权重，`--context-length 262144`，其余不变）：起得来、不爆显存，没调参数。
  一条 250,000 token 的输入：TTFT 40.03 s，总时延 48.16 s（输出 512 token，解码段 63 tok/s；第 17 条那版量的；第 20 条那版重量，输出 8 token：TTFT 32.75 s，输入是一段真实记录的 token 重复拼接的；第 17 条之前 45.9 s / 54.0 s）。
  3 条同时发：TTFT 46.8 / 93.5 / 136.8 s，全部完成 149.6 s。4 条同时发：KV 池只放得下 3 条满长的，第 4 条要等第 1 条做完才进来
  （TTFT 46.9 / 93.5 / 136.3 / 194.0 s，全部完成 202.2 s）。prefill 是一块 8192 token 一块地排队的，越靠后 TTFT 越长。
  这几条在跑的时候每卡显存峰值约 49 GB（64 GB 的卡）。纯解码和 65536 时一样（c1 69.4 / c4 215.5 / c8 333.9 tok/s）。
  输入是一段真实对话记录的 token 重复拼接的，**这一档的输出质量没验过**。

## 性能

都是一台 4 张 K100_AI 的机器（卡 0-3）、上面这套配置、**不带 MTP** 的数（64k 四档用的是约 63k / 65k token 的长对话提示，输出 `ignore_eos`，关思考）。测法：`/v1/chat/completions`，`ignore_eos`，关思考，tok/s 用 `usage.completion_tokens`。

| 场景 | 结果 |
|---|---|
| 纯解码（短输入） | 第 26 条那版（常驻服务，默认配置那次启动 17:56）c1 70.8 / c2 111.3 / c4 216.8 / c8 340.4 / c12 423.1 tok/s，c16 505.6。为公开交付目录重录的那次（第 25 条）：**c1 70.6 / c2 111.0 / c4 216.4 / c8 338.1 / c12 421.5 tok/s，c16 505.0**（第 25 条那版，为公开交付目录重录的那次启动，输出 256 token、3 次取最好；网关服务上同一版 70.0 / 110.5 / 217.2 / 342.0 / 438.4，c16 500.5。第 24 条那版 c1 70.1 / c2 111.0 / c4 216.5 / c8 335.8 / c12 419.3 tok/s，c16 495.3，为公开交付目录重录的那次启动，输出 256 token、3 次取最好；网关服务上同一版两次启动 70.4 / 111.6 / 217.1 / 334.6 / 425.1，c16 499.4 和 70.3 / 111.5 / 218.0 / 338.3 / 428.9，c16 499.5）。第 21 条那版 **c1 69.5 / c2 111.2~111.3 / c4 213.4~214.2 / c8 333.5~335.7 / c12 412.6~413.8 tok/s，c16 496.0~499.4**（默认配置那次启动，输出 256 token、量了两遍；同版另一次启动 69.4 / 111.1~111.3 / 213.9~215.4 / 333.4~334.3 / 415.3~427.3，c16 494.4~494.8；输出 512 token 量过一次：71.0 / 112.7 / 216.0 / 333.4 / 417.5，c16 495.4。以前各版的 c2 47~61 和 c16 274~303 是 bs2 / bs16 那两张图慢，见下面“慢图”。第 20 条那版（输出 512 token）c1 71.5 / c2 59.2 / c4 214.6 / c8 336.6 / c12 416.9，c16 294.2——解码没动，差在启动之间的波动内；第 19 条那版 70.9 / 59.5 / 214.2 / 329.5 / 418.6，c16 291.6；第 18 条那版 70.9 / 60.8 / 213.5 / 334.1 / 416.5，c16 292.1；第 17 条那版 71.3 / 61.4 / 214.3 / 331.0 / 425.1，c16 299.8；第 14 条那版 70.4 / 61.7 / 219 / 340 / 436，c16 303；第 13 条那版两次启动：68.7 / 58.0~60.4 / 210.0~210.3 / 328.6~331.9 / 420.3~421.2，c16 297~298；只关采样内核 65.7 / 53.1 / 185.2 / 295.6 / 376.3，c16 274.0；第 10 条那版两次启动：60.3~60.5 / 53.1 / 177.1~178.9 / 292.8~297.1 / 377.9~383.7，c16 275~276 是慢图；第 10 条之前 c1 56 / c2 47 / c4 164 / c8 275 / c12 355；第 8 条之前 c1 39 / c2 51 / c4 125 / c8 226 / c12 313；验收版 c1 36.5~37 / c4 118~120 / c8 215~218 / c12 298~302） |
| 单条 65k 输入 | 第 26 条那版 TTFT 7.20 s（一次，常驻服务）。prefill **7.17 s**（TTFT 7.80 / 7.18 / 7.17 s，第 25 条那版网关服务默认配置那次启动；第 24 条那版 7.79 / 7.17 / 7.17 s；第 21 条那版 **7.18 s**，TTFT 7.18 / 7.18 s，默认配置那次启动，另一次启动 7.14~7.18 s；启动后第一条 7.81 / 7.84 s；第 20 条那版 7.15 s（TTFT 7.13~7.17 s，三次；≈9.1k tok/s；启动后第一条 7.81 s；第 19 条那版 7.63 s（TTFT 7.62~7.65 s）；第 20 条第一版（内核在服务开始以后现编，已修）单条 10.85 s、启动后第一条 10.56 s；第 18 条那版 7.85 s（TTFT 7.81~7.88 s），启动后第一条 8.68 s，含一次性的 `torch.compile`；第 17 条那版 8.15 s，启动后第一条；之前 10.0~10.8 s，33 个文件那次启动 TTFT 9.6 s，第 14 条那版 10.7 s，启动后第一条；≈6.0~6.4k tok/s；只关 FP4 开关 10.3~10.4 s，只关 indexer 开关 11.2~11.5 s，验收版 12.1~12.4 s） |
| 4 并发 × 65k 输入 × 512 输出 | 第 26 条那版（常驻服务，同一条启动）：TTFT **7.95 / 14.85 / 21.85 / 27.86 s**；4 条在 **38.2 s** 时全部结束（总输出 ÷ 总墙钟 53.6 tok/s）；第 25 条那版（网关服务，默认配置那次启动）：TTFT **7.97 / 14.95 / 22.00 / 28.04 s**；4 条在 **38.5 s** 时全部结束（合计 53.2 tok/s；第 24 条那版：TTFT **7.96 / 14.92 / 21.96 / 28.00 s**；4 条在 **38.8 s** 时全部结束（合计 52.7 tok/s；换成按 token 连续存以前的那次启动 39.35 s）；第 21 条那版默认配置那次启动：TTFT **7.89 / 14.95 / 21.99 / 28.04 s**；4 条在 **39.2 s** 时全部结束（合计 52.2 tok/s；另一次启动 TTFT 8.00 / 14.97 / 28.09 / 22.05 s，39.3 s / 52.1）；第 20 条那版 TTFT 7.88 / 14.89 / 21.95 / 27.98 s，39.1 s / 52.4；第 19 条那版 TTFT 8.53 / 15.82 / 23.30 / 29.85 s，41.2 s / 49.8；第 18 条那版 TTFT 8.80 / 16.33 / 24.17 / 30.77 s，42.0 s / 48.8；第 17 条那版 TTFT 9.11 / 16.94 / 24.96 / 31.94 s，43.2 s / 47.5；第 17 条之前 TTFT 10.6 / 19.8 / 29.1 / 37.2 s，48.3 s / 42.4；第 14 条那版 TTFT 11.2 / 20.7 / 30.7 / 39.2，50.2 s / 40.8；第 13 条那版 52.0 s / 39.4；第 13 条之前 53.5 s / 38.3；第 10 条之前 55.0 s / 37.2；第 8 条之前 58.8 s / 34.8；验收版 66.4 s / 30.8） |
| 4 并发 × 63k 输入 × 2048 输出 | 第 26 条那版（常驻服务，同一条启动）：TTFT **7.88 / 14.90 / 21.88 / 27.18 s**；4 条在 **68.6 s** 时全部结束（119.5 tok/s）；第 25 条那版（网关服务，同一条启动）：TTFT **7.87 / 14.88 / 21.86 / 27.15 s**；4 条在 **69.5 s** 时全部结束（合计 117.9 tok/s）；第 24 条那版：TTFT 中位 **21.86 s**；4 条在 **70.7 s** 时全部结束（合计 115.8 tok/s；换成按 token 连续存以前 71.62 s）；第 21 条那版默认配置那次启动：TTFT **7.92 / 14.89 / 21.86 / 27.16 s**；4 条在 **71.5 s** 时全部结束（合计 114.5 tok/s；另一次启动 TTFT 7.92 / 14.86 / 21.88 / 27.19 s，71.2 s / 115.1）；第 20 条那版 TTFT 7.92 / 14.86 / 21.85 / 27.15 s，71.9 s（合计 114.0 tok/s；第 19 条那版 TTFT 8.26 / 15.72 / 23.05 / 28.67 s，73.3 s / 111.8；第 18 条那版 TTFT 8.67 / 16.24 / 23.84 / 29.62 s，74.0 s / 110.7；第 14 条那版 TTFT 10.4 / 19.7 / 28.9 / 36.0 s，80.6 s / 101.6；第 14 条之前 TTFT 10.7 / 20.5 / 30.2 / 37.6，82.1 s / 99.8；第 13 条那版 89.0 s / 92.0；第 13 条之前 95.1 s / 86.1；第 10 条那版 97.4 s / 84.1；第 10 条之前 100.5 s / 81.5；第 8 条之前 114.7 s / 71.4；验收版 129.7 s / 63.1） |
| 8 并发 × 65k 输入 × 512 输出 | 第 26 条那版（同上）：TTFT **7.95 ~ 55.13 s（中位 35.83 s）**；8 条在 **69.6 s** 时全部结束（58.9 tok/s）；第 25 条那版（同上）：TTFT **7.89 ~ 55.40 s（中位 36.09 s）**；8 条在 **70.1 s** 时全部结束（合计 58.4 tok/s）；第 24 条那版：TTFT **7.97 ~ 55.44 s（中位 36.04 s）**；8 条在 **70.9 s** 时全部结束（合计 57.8 tok/s；换成按 token 连续存以前 71.47 s）；第 21 条那版默认配置那次启动：TTFT **7.99 ~ 55.34 s（中位 36.05 s）**；8 条在 **71.5 s** 时全部结束（合计 57.4 tok/s；另一次启动 TTFT 7.98 ~ 55.36 s（中位 36.05 s），71.8 s / 57.4）；第 20 条那版 TTFT 7.98 ~ 55.35 s（中位 36.06 s），71.4 s（合计 57.3 tok/s；第 19 条那版 TTFT 8.55 ~ 58.82 s（中位 38.34 s），74.7 s / 54.8；第 18 条那版 TTFT 8.82 ~ 60.73 s（中位 39.67 s），76.7 s / 53.4；第 17 条那版 TTFT 9.15 ~ 62.94 s（中位 41.07），79.1 s / 51.7；第 17 条之前 TTFT 10.4 ~ 73.2 s（中位 47.7 s），89.3 s / 45.9；第 14 条那版 TTFT 10.7 ~ 77.1 s（中位 50.0），93.2 s / 44.0；第 13 条那版 95.1 s / 43.1；第 13 条之前 96.3 s / 42.5；第 10 条那版 96.7 s / 42.4；第 8 条之前 100.1 s / 40.9；验收版 114.0 s / 35.9） |
| 8 并发 × 63k 输入 × 2048 输出 | 第 26 条那版（同上）：TTFT **7.90 ~ 54.07 s（中位 35.02 s）**；8 条在 **113.1 s** 时全部结束（144.9 tok/s）；第 25 条那版（同上）：TTFT **7.90 ~ 54.14 s（中位 35.07 s）**；8 条在 **114.2 s** 时全部结束（合计 143.5 tok/s）；第 24 条那版：TTFT 中位 **34.98 s**；8 条在 **117.7 s** 时全部结束（合计 139.2 tok/s；换成按 token 连续存以前 120.55 s）；第 21 条那版默认配置那次启动：TTFT **7.89 ~ 54.15 s（中位 35.09 s）**；8 条在 **119.9 s** 时全部结束（合计 136.7 tok/s；另一次启动 TTFT 7.91 ~ 54.22 s（中位 35.13 s），120.0 s / 136.5）；第 20 条那版 TTFT 7.89 ~ 53.94 s（中位 35.05 s），119.0 s（合计 137.7 tok/s；第 19 条那版 TTFT 8.27 ~ 57.10 s（中位 37.00 s），122.9 s / 133.3；第 18 条那版 TTFT 8.54 ~ 58.92 s（中位 38.20 s），123.1 s / 133.1；第 14 条那版 TTFT 10.5 ~ 71.5 s（中位 46.3），136.5 s / 120.0；第 14 条之前 TTFT 10.7 ~ 74.7 s（中位 48.3），140.2 s / 116.9；第 13 条那版 147.5 s / 111.1；第 13 条之前 153.2 s / 106.9；第 10 条那版 154.1 s / 106.3；第 10 条之前 157.7 s / 103.9；第 8 条之前 165.1 s / 99.2；验收版 186.4 s / 87.9） |
| 4 并发 × 61k 输入 × 4096 输出 | TTFT 10.9 / 19.3 / 29.0 / 36.4 s；4 条在 190.1 s 时全部结束（合计 86.2 tok/s；第 7 条时量的，之后七轮没重量；验收版 TTFT 13.0 / 22.9 / 34.2 / 42.6 s，202.5 s / 80.9） |

表里 × 2048 输出的两档在第 26、25、24、21、20、19、18 条这七版重量了（第 17 条那版没有量）。gsm8k 100 条（c4、短请求）第 26 条这版（40 个文件）一次启动：97/100 原始分（人工复核 99：题 3 答的是“4 个蓝的、6 个红的（共 10 个）”，判分取到了 4；42 是噪声题；47 的题面有歧义；184.0 tok/s，总墙钟 149.3 s，常驻服务）；第 25 条这版（40 个文件）两个启动各一遍：96/100 原始分（人工复核 99：题 3、25、29 是 `####` 后面带解释，正文里的数是对的；42 是噪声题；184.3 tok/s，总墙钟 160.9 s，为公开交付目录重录的那次），97/100 原始分（人工复核 99：题 7 是 `####` 后面带解释，42 是噪声题，47 的题面有歧义；182.5 tok/s，159.3 s，网关服务）；第 24 条这版（40 个文件）三个启动各一遍：99/100 原始分（人工复核 99：只有题 42，题面说两人各吃 4 个、标准答案按 5 个算；183.1 tok/s，总墙钟 149.0 s，为公开交付目录重录的那次），96/100 原始分（人工复核 98；184.2 tok/s，150.3 s，网关服务），97/100 原始分（183.9 tok/s，163.1 s）；第 21 条这版（36 个文件）两个启动各一遍：95/100 原始分（人工复核 99：题 3、7、98 是 `####` 后面带解释，42 是噪声题，47 真算错），179.9 tok/s，总墙钟 150.8 s；96/100 原始分（人工复核 99：题 3、22 是 `####` 后面带解释，42 是噪声题，47 真算错），180.2 tok/s，144.8 s；第 20 条这版（35 个文件）两个启动各一遍：97/100（人工复核 99：题 3、96 正文里算对了，判分取到的数不对，42 是噪声题；177.1 tok/s，总墙钟 160.6 s）和 97/100（人工复核 98：题 3 是 `####` 后面带解释，42 是噪声题，47 真算错；177.7 tok/s，148.2 s）；第 19 条这版（34 个文件）两遍：98/100（181.2 tok/s，总墙钟 149.9 s）和 96/100（人工复核 98：题 3、29 是 `####` 后面带解释，42 是噪声题，26 真算错）；第 18 条这版（默认配置那次启动）：97/100 原始分（人工复核 98：题 3 是 `####` 后面带解释，42 是噪声题，47 真算错），179.6 tok/s，总墙钟 154.6 s；第 19 条这版（34 个文件）两遍：98/100（181.2 tok/s，总墙钟 149.9 s）和 96/100（人工复核 98：题 3、29 是 `####` 后面带解释，42 是噪声题，26 真算错）。

- **64k 的瓶颈在 prefill**：一条 65k 的输入切成 7 个 8192 的整块加 1 个约 6k~8k 的尾块（服务日志），现在一块约 0.85~0.95 s（上下文越长越贵；第 19 条那版约 0.9~1.05 s，第 17 条之前 1.45 → 1.67 s），
  请求是一条一条排着做的，所以第 k 个请求的 TTFT ≈ 7k 秒（第 19 条那版约 8k；第 17 条之前约 10k）。
  别人 prefill 的时候已经在解码的请求基本停住，所以同一批请求几乎同时结束。
- **解码一步的构成**（c1，第 10 条那版量的一次 trace，之后四轮没有重新 profile：一步 1233 个内核含采样、忙 16.35 ms；第 10 条之前 1663 个 / 18.4 ms）：
  MoE 少行数融合的 5 个内核 238 个共 3.4 ms；库 GEMM 201 个共 2.9 ms（GDN 的输入投影一个内核 28 µs，读权重主导）；
  nccl AllReduce 82 个共 2.75 ms（每个 33.6 µs，消息只有几 KB）；注意力 + GDN 内核和采样约 1.9 ms；mix 的三个内核 243 个共 2.25 ms；
  torch 的小算子 189 个共 1.71 ms；lm_head 1 个 0.71 ms。
  几乎每个内核都 ≥5.3 µs，所以**减内核数比把单个内核写快更管用**。剩下最大的一项是 nccl AllReduce（17%），
  **试过换不掉**：自己写的单次往返内核（数据走主机锁页共享内存）4 KB 消息 23.4 µs，nccl 同一轮 21.7~29.8；16 KB 38.1 对 29.7——没有更快，所以包里没有 AllReduce 的改动，
  （这部分改动不在包里。）
- **"慢图"**：这张卡的镜像上每次启动总有一两张解码 CUDA graph 慢一倍（每步多 16~20 ms，落到它上面的并发速度只剩一半），第 21 条处理的，经过见上面。
  慢在哪张图上取决于抓图时的流程：这一版开着第 21 条时，二十来次启动（十几次默认列表，其中 10 次是试 HIP 开关）里慢的都是第 4 张抓的那张图（默认列表 bs6，四次启动），bs16 是快的；
  不量的原流程里（第 21 条以前的各版、以及这版关掉第 21 条的一次对照启动）是两张慢，而且 bs16 基本总是慢的
  （以前的版本 c2 47~61、c16 274~303；这版关掉第 21 条：c4 106~109、c16 294~296）。经验规律，不是证出来的机制。
  最大的那张图慢了没法改道，只能重启。64k 各档启动之间有约 ±5% 的波动（第 16 条那版 4 并发 × 65k × 512 量到过 50.2 和 48.3 s），**跨版本比要看多次**。
  根因没找到：重抓图没用，挪显存地址没用，10 个 HIP 图分发的开关逐个试过都没用；已知和代码、显存布局有关而且是确定的。
  **实用做法**：启动脚本起来以后看"解码图每步耗时"一行（服务日志里是 `HC decode graph timing`），`slow` 里只有 bs6 就是正常的；
  没有 `->` 的改道、或者提示"没法改道"时，在意这一档的速度就重启一次。
- **MTP / EAGLE 不划算**：能起，接受长度 1.9~2.1，但一次迭代是两遍完整的 40 层前向（验证 + 草稿），而这边解码是 kernel launch 开销主导的，
  所以成本正好翻倍：c1 16.9 / c4 74.4 / c8 62.8 对不开的 36.5 / 118 / 215。c16 下 TP2 进程在 `libhsa-runtime64` 里 SIGFPE。
- `chunked_prefill_size` 开到 16384 是 wash（64k 下 c4 / c8 的 TTFT 和时延在噪声内），保持 8192。
- 一条 65k 请求在单卡上的 GPU 时间约 10.0 s（新版 trace，按内核归类）：库 GEMM（各种投影）约 2.0 s；MoE 约 1.8 s（Triton GEMM 1.53 s，
  约 23 TFLOPS：TP=4 把每个专家的中间维切到 128，N 太小；加激活和排序 0.25 s）；nccl AllReduce 约 1.4 s（32 MB 一次 2.1~2.4 ms；
  我们这台机器卡之间只有 PCIe、没有 XGMI，是链路上限，软件省不了）；attention 主内核约 1.24 s（第 1 块走 Triton 稠密内核 0.06 s，
  其余 1.18 s 是 aiter 的 FA 稀疏内核，越靠后的块越贵，最后一块每层 17~33 ms；第 20 条以后换成了自己的内核）；GDN 约 1.26 s（不随上下文变贵）；
  hyper-connection 约 1.03 s（`hc_combine` 0.61 + mix 0.43）；QSA 的 indexer 打分 0.10 s、topk 0.13 s、收拢选中的 K/V 约 0.25 s；
  其余约 0.7 s 是 torch 的小算子（其中 K/V 的 FP4 舍入约 0.2 s，现已换成 Triton 内核）。
- 试过不划算的：专家并行（EP=4，端到端反而从 66 s 变 86 s）、MTP（见上）、`chunked_prefill_size` 16384（见上）、把 combine 拆成两个内核并行算门控（`hc_combine_split`，这个镜像上单独跑是坏的，服务里已关掉，**别开 `SGLANG_HC_COMBINE_SPLIT`**）。
- 还剩的空间（一条 65k 请求）：FA 稀疏内核原来是 1.18 s（trace 里的数；第 20 条换成 16 行共享 key 的内核，单卡上按服务里的真实输入量是十层 1.69 → 0.46 s，端到端单条 65k 快了 0.48 s）；MoE 的分组 GEMM ≤ 0.6 s（现有调参表已是 630 组网格里 M=8192 的最优）；
  `hc_combine` ≤ 0.25 s。没有哪一项能再带来两位数的提升（这是第 17 条之前的判断；第 17 条是把 combine / mix 这些逐元素的活分到四张卡上，单条 65k 快了约 15%；第 19 条是把 PLE 短卷积一个块里的约 26 ms 换成 2 ms，单条 65k 的 TTFT 7.85 → 7.63 s；第 20 条是把稀疏注意力换成 16 行共享 key 的内核，7.63 → 7.15 s）。12-08 在 33 文件版上重新 profile 过一个 8192 token 的块（约 0.95 s）：nccl 约 202 ms、MoE 专家 GEMM 189、稀疏注意力内核 80~130、库 GEMM 约 139、GDN 约 104、hyper-connection 约 80~90、PLE 约 41（第 19 条以后约 17）、MoE 胶水约 38、indexer 约 30、空转约 30——排前两位的 nccl 和 MoE 专家 GEMM 占四成多，都是 bf16 + TP=4 本身的代价。

## 哪些验证过、哪些没有

**真权重验证过**（2026-12-05 ~ 12-07，4 张 K100_AI / gfx928，TP=4）：

- 权重 33 个分片按 index 全部加载，日志里没有缺失 / 多余权重键的告警；加载约 23 s / 卡。
- 分词器、对话模板：`--trust-remote-code` + 模型目录自带代码这条路走得通。`--reasoning-parser qwen4` 能把思考切到 `reasoning_content`，
  `/v1/messages` 上是独立的 `thinking` 块；关思考（`thinking.type = disabled` 或 `chat_template_kwargs.enable_thinking=false`）生效。
- gsm8k 100 题 98/100（人工复核后 99）；真实调用记录 5 条（含图片、工具调用、4.3 万 token 的长上下文）内容和格式人工看过。
- prefill 的 mix 改动：和原路径比 fp32 参考，两者的误差相同（均绝差 2.75e-4）；改完重跑验收脚本 **13/13**
  （另一次启动上 12/13：没过的是"并发"那项，是测试自己设计得不稳，已改，见"出问题怎么查"）。
  在 4.3 万 token 的真实记录上走快速路径，输出格式和改动前一样。
- 长文本找针（QSA 2048 token 预算下）：8192 和 32768 两档、各在 10% / 50% / 90% 三个深度放了针，**6/6 都找对**（实测提示长度 7382 / 29306 token）。65536 这一档没测。
- gsm8k 加了 mix 提速之后重跑：97/100（人工复核 98/100）；加了 indexer 内核之后重跑：97/100（复核 98/100，出错 0，105.4 tok/s）；
  再加上 K/V FP4 内核之后重跑：97/100（复核 98/100：题 29 是判分脚本取错数、42 是噪声题、47 真算错；出错 0，108.7 tok/s）。都在采样波动内。
- 多模态模式下带图片的 `/v1/messages` 请求正常；4 / 8 并发 × 65k 输入跑通，没有崩。
- indexer 的 Triton 内核：卡上自检对 tilelang 版和纯 torch 参考（形状 1 行 ~ 8192 行、键 1 ~ 65536、含 256k 上下文的最后一块）全部通过；
  同一个包只差开关的 A/B（两次启动的解码图状态相同）：单条 65k 11.2~11.5 → 10.2~10.5 s，c4×512 63.0 → 60.8 s，c8×512 109.1 → 104.4 s。
  4.3 万 token 的真实记录上输出格式和改动前一样；这类记录是采样输出，同一段代码连跑三遍评分在 5~12 之间跳，输出差异是采样噪声。
  gsm8k 100 题在加了 indexer 之后重跑：97/100（人工复核 98/100，出错 0，105.4 tok/s）。
- K/V FP4 舍入的 Triton 内核：卡上自检对 torch 版**逐位相同**（形状 1 行 ~ 8192 行、次正规 / 边界值 / 正负零 / 全零、非连续输入、
  开关关掉、CUDA graph 里重放）。同一个包只差开关的 A/B 见"性能"。这一版上重跑验收脚本 **13/13**、gsm8k 100 题 97/100（人工复核 98/100）。
- 少行数 MoE 融合：卡上自检对 fp32 参考、对原路径（1 / 4 / 8 / 16 行，专家集合一致），CUDA graph 里重放结果相同；加上它之后重跑 gsm8k，原始分 99/100。
- 归一化 + 门控 + combine 融合：卡上自检三个内核对 fp32 参考、4 个块接成链对参考（误差 0.039，原 JIT 路径 0.063）、认领的规矩
  （第一次、对象对不上、换了人、连续两次 combine、超行数、块输出不连续）、CUDA graph（抓图时认人的和认完人抓的都和 eager 逐位相同）、开关。
  第 10 条那版（24 个文件）重跑验收脚本 **11/11**（`--quick`）、gsm8k 两个种子 96 / 97（复核 97 / 99）。
- indexer 融合内核：卡上自检对原 torch 路径**逐位相同**（解码 bs1 / 4 / 16、不抓图的逐条解码、extend 12 / 9 / 3 个 token 含位置很大的尾巴、
  CUDA graph 里重放对 eager、换了输入重放），fp32 的 cos/sin 表和 bf16 表数值相同、表增长后跟着换，解码 q 补的 12 个头是 0；
  一层这段的内核数 45 → 4，解码图里 bs1 139 → 44 µs。加上它之后重跑验收脚本 **11/11**、gsm8k 97/100（人工复核 99，出错 0，151.8 tok/s）、
  真实调用记录 5 条（含 2 条带图片）重抽一遍内容和格式没问题、64k 各档 TTFT 没有变慢。
- lm_head 向量内核、小批量线性层向量内核：卡上自检对 fp32 参考和对库 GEMM 的误差同一量级，CUDA graph 里重放结果相同，表外的形状 / M > 8 / 带 bias 都不接管；
  加上之后重跑验收脚本 **11/11**（`--quick`）。
- 采样融合内核：卡上自检的保留集合和原路径逐个相同（17 组 top_k / top_p / min_p / 温度，含带 -inf 的行和整行 -inf），每块的前 20 个和 `torch.topk` 相同，
  抽样频率对得上保留分布，`Sampler.forward` 出 int64 且在保留集合里，要 logprob / sampling mask / 定了种子 / 带语法约束 / top_k > 64 / 批太大时都走原路径，
  `top_ks_cpu` 跟着 `from_schedule_batch` / `filter_batch` / `merge_batch` 变。端到端见"性能"（只差开关的 A/B）。
  这一版上重跑验收脚本 **11/11**、gsm8k 97/100（人工复核 99，出错 0），真实调用记录 5 条（含 2 条带图片）重抽一遍内容和格式没问题。
- 稀疏注意力的解码内核：卡上自检对镜像原内核的差在 1e-3 量级（批 1 / 2 / 4 / 8 / 12 / 16，长度满 2051、不满一块、只有 1 个 key、长短不齐、
  长度不是块大小的整数倍、topk 1000 / 12；没写到的缓冲区先填 NaN，证明没读到没写的行），原内核跑不了的形状（fp16、一组 8 个 q 头）对 fp32 的 torch 参考；
  CUDA graph 里抓图后只改缓冲区里的长度再重放，三组长度都对；不该接管的形状都返回 `None`；开关在子进程里生效。
  第 14 条那版（31 个文件）上重跑验收脚本 **11/11**（`--quick`）、gsm8k 97/100（人工复核 99，出错 0，177.4 tok/s），
  真实调用记录 5 条（含 2 条带图片，思考开关按记录原样）重跑一遍内容和格式没问题。这一轮的 5 条都是按记录原样开着思考跑的，其中一条（27k token 的长记录）
  思考很长，输出上限 4096 时停在思考里，上限放到 16384 才以一个合法的 `Read` 调用结束（38,292 字，stop = `tool_use`）。
- 取消请求（第 15、22 条）：`dcu/abort_check.py` 在服务外面用客户端断开的方式走三条路径——一条约 40k token 的提示在分块 prefill 中途断开；运行位占满以后一条排队中的请求被取消（`/generate` 流式 / 非流式、`/v1/messages`、`/v1/chat/completions` 四种）；一条已经在解码的流式请求被断开——每条都看日志里的证据（`abort of a queued request`、断开以后这条请求的输出事件不再一串），再看服务活着、下一条请求正常、没有 Traceback。**更正**：这里原来写的是「排队中取消」这条也验过，其实没有——第一版脚本里那条请求没排队就开始跑了，走的是分块 prefill 那条路；2026-12-09 服务接到真实流量、真的有一条排队中的请求被取消时才暴露出 `beam_coordinator` 那一处。教训写进脚本了：没有看到路径被走到的证据，不算验过。
- `beam_coordinator` 那一处修了以后：服务里对一条真的在排队的请求调 `/abort_request`，日志里 4 个调度进程各有一行 `abort of a queued request`，服务没退。
- 流式断开那一处（第 22 条）：修以前在服务上实测 8 条流式请求收到第一个 token 后断开、16 秒后 8 条都还在跑；修以后的验证见 `dcu/abort_check.py`。
  加上"立刻取消"以后在一个常驻的服务实例上整份脚本**全部通过**：已经在解码的流式请求断开以后，日志里这条请求只剩 1 行（修以前 143 行）。
  `/v1/chat/completions` 那一项要在拿到响应头**之前**断开才算数——这个接口的响应头要等请求被排上、出了第一块才发
  （`serving_chat.py` 先取生成器的第一块再回 200），脚本原先等到响应头才断，那条路径其实没走到。
- `/v1/messages` 的三个接口补丁（第 23 条）：`dcu/check_messages_api.py` 的 16 条按真实请求形状发的请求，修以前其中带 `thinking.display` / `tool_reference` / 字面量 `<|image_pad|>` 的被拒（400 / 500），修以后 16/16 都是 HTTP 200。`message_delta` 的 `usage`：修以前只有 `{"output_tokens": N}`，接真实流量的时候输入和缓存命中都记成 0；修以后是 `{"input_tokens": 未命中的, "cache_read_input_tokens": 命中的, "output_tokens": N}`（没命中缓存时没有中间那个），和 0.5.12 上的接口补丁一样。
- 索引器 top-k 的输出定序（第 16 条）：卡上自检 17 组形状（各种长度、大量并列、整行同值、长度不足 / 为 0、`row_start` 不为 0、k = 512 / 2048、64k 上下文）和 torch 参考逐个相同，同一份输入连调 30 遍逐位相同，同时确认镜像内核自己（后处理关掉）在并列的行上确实会给出不同的结果；服务里关图、开图各发 8 遍（2049 / 2052 / 2053 / 2100 token 四种长度）修后都逐位相同。抓进图里计时每个调用多 7~14 µs，每步 10 次，约占解码一步的 0.5~0.6%；纯解码和 64k 四档都在启动之间的波动内（见"性能"）。这一版上 gsm8k 97/100（人工复核 99：题 7 是判分脚本取错数、42 是噪声题、47 真算错；出错 0，179.1 tok/s）。
- prefill 的 hyper-connection 按行分片（第 17 条）：行数和 tp 对不齐时（补零行、行数不够 tp 的整数倍、PLE 那一层先拼回全部行）离线对过；
  开着排查开关把一条 2 万 token 的请求（三个块）跑一遍，每个钩子都和原路径按行比过（1194 条记录、0 个异常），差在 bf16 舍入量级（第 17 条里的数）；
  排查开关开着和关着的结果逐位相同（它不干扰主路径）。端到端：多针检索 20k / 32k / 64k / 73k 串行各 5 份、4 并发混合批 16 份，开对关都是全对；
  验收脚本的找针（32k / 64k × 5 个深度）两边都是 10/10、脚本 **13/13**；gsm8k 97/100（人工复核 99，约 178 tok/s）；见"性能"里的速度对照。
- GDN 的因果卷积（第 18 条）：卡上对照 11 组形状（见第 18 条里的数），状态回写逐位相同；开着厂商内核那次启动上验收脚本 11/11、gsm8k 96/100（人工复核 99）、多针检索 200/200、CC 5 条重抽看过；默认配置（启动脚本）那次启动上 gsm8k 97/100（人工复核 98）。
- PLE 短卷积的 prefill 内核（第 19 条）：卡上自检 10 种批次形状输出和回写以后的状态都对原路径**逐位相同**，12 种不该接的情形和开关关掉都返回 `None`、状态没被改动，
  接线和开关（子进程里）生效；关 / 开两次启动上 12 条贪心解码的输出逐字相同；开着内核那次启动上验收脚本 11/11、gsm8k 两遍 96（人工复核 98）/ 98。
- 稀疏注意力的 prefill 内核（第 20 条）：卡上自检按下标表的构造方式合成下标表（单条、多条拼成一批、256k 上下文、尾块不满一行），
  新内核对纯 fp32 的误差和原内核同一量级、两者相差不超过两个 bf16 台阶，多条请求时下标没串，cu_seqlens 是 int64（服务里就是）时结果逐位相同；
  另外拿服务里存下来的真实输入（一条 65k 请求的 7 块）量过速度和精度（见第 20 条里的数）；
  按 48 种服务里的形状数过编译的份数（两个内核各 1 份），不是 16 字节对齐的下标表返回 `None`，子进程里后端初始化把内核编好，接线和开关生效；
  开着内核的两次启动上 12 条贪心解码的输出和第 19 条那版逐字相同；修完的这次启动上验收脚本 11/11、gsm8k 97/100（人工复核 99）、多针检索 200/200 和 160/160、CC 5 条重抽看过。
- 第 21 条：卡上自检 `hc_graph_routing_test.py` 17 项（两次启动量到的耗时判出 [4] / [2, 16]、带 1.2 ms 噪声的 5000 组不误判、改道表、接线）。真服务上：默认列表那次启动 bs4 慢 → 改到 bs8（c4 172.7~174.1），带 bs6 的列表四次启动都是 bs6 慢 → bs8，计时行和各并发纯解码对得上；同一版、同一张列表关掉第 21 条的一次对照启动里 c4 106~109、c16 294~296（bs4 和 bs16 慢），开着的四次启动 c4 213~216、c16 494~499；强制 bs1 → bs2 的垫位回放验过；默认配置那次启动上验收脚本 11/11、gsm8k 95/100（人工复核 99）、64k 四档、CC 5 条重抽看过。
- 第 24 条：卡上自检 `hc_sparse_decode_test.py` 第 6 节（两种排布、批 1 / 2 / 4 / 6 / 16、长短不齐、下标 int64 / int32：和默认排布下的压实、和 torch 逐位相同；每种排布只编 1 份，请求下标换一种 dtype 才再编一份，批大小、长度不另编）。真服务上：三次启动的全链路（纯解码、gsm8k 100 题、64k 四档、命中的 64k、取消请求、`/v1/messages` 16 条、就绪后现编 0 次），数在上面第 24 条。
- 第 25 条：卡上自检 `qsa_idx_dec_test.py` 14 种情形（批 1 / 2 / 4 / 6 / 8 / 12 / 16、长度从 1 到 262144、长短不齐、超过一轮的 65536 以上：对 tilelang 版的相对误差 ≤ 1e-5（这 14 种情形实测都是 0，即逐位相同），对纯 torch 参考 ≤ 1e-3；关掉开关和原路径相同；下标表不是 16 字节对齐时不接；只编 1 份），`port.py preflight` 的 [5/5] 会跑它。真服务上：开关两边的每步时间对照（见上面第 25 条）；默认配置那次启动的全链路（纯解码、gsm8k 100 题、64k 四档、命中的 64k、取消请求、`/v1/messages` 16 条、就绪后现编 0 次）；服务里的剖析每步 10 个新内核。
- 第 26 条：卡上自检 `hc_sparse_decode_test.py` 第 7 节（位置→槽位的映射打乱的和连续的 × 请求下标 int64 / int32 × 批 1 / 2 / 4 / 6 / 16，长短不齐、0 个有效 key 都有：和「压实 + 注意力」两步 `torch.equal`，对纯 torch 的 fp32 另有容差判断；有效个数以内夹着 -1 的补位时不读；图里抓图后只改长度、下标、请求下标再重放；每种请求下标的 dtype 只编 5 份；不该接的情形返回 `None`；开关关掉走回两步），`port.py preflight` 的 [5/5] 会跑它。真服务上：同一份包文件只差这个环境变量的四次启动对照（见上面第 26 条）；默认配置那次启动的全链路（纯解码、gsm8k 100 题、64k 四档、命中的 64k、取消请求、`/v1/messages` 16 条、就绪后现编 0 次），日志里有 4 行 `hc_sparse_decode：第一次用上（直接取数，…）`。
- `apply` / `status` 40/40；`revert` 之后已安装的文件和镜像原文件逐字节相同。

**本机验证过**：`python3 -I selftest.py` 78 项（核对、替换、幂等、还原、对不上时拒写、改过之后拒还原、版本不符、覆盖层、导入探针、`mqa.py` 相对镜像原文件只增不减、后端里第 26 条的接线和开关；接口和取消这两个文件相对原文件只有包里写的那几处改动）。

**没验证**：

- 256k 上下文的输出质量（12-08 在真权重下跑通了、没爆显存，见"启动"；找针和长文本任务没在这一档做）；65536 这一档的找针；
- 视觉塔数值上的正确性（只有"模型看懂了截图"这个旁证）、视频输入；
- `--ple-offload-embedding`；
- 这张卡以外的设备（调参表、QSA 配置表都是按 `K100_AI` / `gfx928` 选的，别的卡要重新调）。

启动日志里这些是噪声，不用管：`multimodal all-gather disabled (CUDA error: invalid argument)`、tilelang 的 `Data race detected` 警告。

## 出问题怎么查

| 现象 | 先看 |
|---|---|
| `环境错误：--sglang-root 不像 sglang 包目录` | 要指到含 `srt/` 的那个 `sglang` 目录：`python3 -c "import sglang, os; print(os.path.dirname(sglang.__file__))"` |
| `sglang 版本是 0.5.x` 和 0.5.18 不一样 | 换了镜像。这个包的文件是对着 0.5.18 那个镜像手移的，别的版本要先重新核对再谈 `--force` |
| `MODIFIED` / `FOREIGN_NEW` | 安装目录里有人改过。先 `diff` 看改了什么，确认可以盖再 `apply --force`；是海光自己加了 qwen4 的话就不需要这个包了 |
| 导入探针失败 | 在没有 `sglang/`、`aiter/` 源码目录的地方跑（`/tmp`），否则本地目录会遮住已安装的包；本镜像里不用 `source /opt/dtk/env.sh` |
| 服务起来了，但请求一来调度进程全死，日志里有 `NameError: name '_use_triton_qsa_mqa_prefill' is not defined` | `mqa.py` 不是包里的这一版（prefill 那一段打分内核丢了）。`port.py status` 会报 `MODIFIED`，`apply --force` 换回包里的 |
| 服务起来了，但请求一来调度进程全死 | 看 `port.py status` 是不是 40/40（QSA 那个文件尤其）；是不是从别的容器 / 别的 sglang 起的 |
| 同一提示贪心解码结果每次不一样 | `hc_mix_triton.py` 没换成包里的版本（原子加那个内核），或者设了 `SGLANG_HC_MIX_ATOMIC=1`；只有长上下文（约 2050 token 以上）才不一样的是 `fast_topk.py` 没换、或者设了 `SGLANG_HC_TOPK_SORT=0`（第 16 条）。包里的版本都对了以后，7 万 token 级的输入两次运行的 logprob 仍会差零点几（测的 16 步里 token 相同；原因没定位，2 万 token 级是逐位相同的） |
| 同一提示贪心解码，**单独发两次一样**，但和别的请求同批发时结果不一样 | 不是故障：批里的条数变了，GEMM 的行数就变，舍入跟着变。镜像原路径、没打补丁的 Qwen3.8-27B 也一样（2 并发时约一半的提示不逐字相同，3 并发基本都不同），内容是对的，只是措辞不同。所以“可复现”指的是**一条请求单独发** | 要逐字对比（比如 A/B）就一条一条发，发之前 `/flush_cache` |
| 64k 上下文的解码比表里慢、命中的 64k 单条不到 70 tok/s | 是不是设了 `Q4_HND_KV=0` 或 `SGLANG_USE_HND_KVCACHE=0`（A/B 用完忘了去掉；只差 0.3%~2%） |
| 64k 上下文的解码比表里慢，尤其 8 并发（约 5%） | 是不是设了 `SGLANG_QSA_IDX_DEC_FAST=0`（A/B 用完忘了去掉）；卡上自检 `tests/qsa_idx_dec_test.py` 应该全部通过 |
| 几万 token 的输入比表里慢 10% 以上 | 是不是设了 `SGLANG_HC_ROW_SHARD=0`、`SGLANG_HC_PLE_CONV=0` 或 `SGLANG_HC_SPARSE_PREFILL=0`（A/B 用完忘了去掉；PLE 只差 2~3%）；服务日志里搜 `to compile after serving started`，有的话见下一行；`docker exec <容器> python3 -c "import sglang.srt.models.qwen4_exp as m; print(m._HC_ROW_SHARD)"` 应该是 `True`（第 17 条）；启动脚本的输出里“GDN 卷积”一行应该是“镜像自带的厂商内核”（第 18 条），不是的话看是不是设了 `Q4_HCU_CONV1D=0`，或者外面已经设了 `SGLANG_USE_CAUSAL_CONV1D=0` |
| 客户端取消一条请求以后服务整个退出，日志里 `NameError: name '_make_abort_req' is not defined` | `scheduler.py` 没换成包里的版本（第 15 条）：看 `port.py status` |
| `/v1/messages` 返回 400 `thinking.display: Input should be 'summarized' or 'omitted'` | `protocol.py` 没换成包里的版本（第 23 条）；`thinking.type` 的值不是 `enabled` / `disabled` / `adaptive` 的仍然 400（已知没放宽） |
| `/v1/messages` 返回 500，日志里 `unsupported content part type: 'tool_reference'` | `anthropic/serving.py` 没换成包里的版本（第 23 条） |
| 网关 / 统计工具里输入、缓存命中都是 0（输出正常） | `anthropic/serving.py` 没换成包里的版本：流式的 `message_delta` 里 `usage` 只有 `output_tokens`（第 23 条）。`dcu/check_messages_api.py <端口> <模型名>` 能直接看出来 |
| 带图片的请求 400（占位符个数和图片个数对不上）、或者正文里的 `<|image_pad|>` 字样不见了 | `multimodal/processors/qwen_vl.py` 没换成包里的版本（第 23 条）；正文里自己写了完整的 `<|vision_start|><|image_pad|><|vision_end|>` 的仍然分不清 |
| 客户端取消请求以后服务退出，日志里 `AttributeError: 'Scheduler' object has no attribute 'beam_coordinator'` | `scheduler.py` 没换成包里的版本（第 15 条） |
| 客户端断开以后服务日志里一串 `Received output for rid=… but the state was deleted in TokenizerManager`，运行位一直被占着 | `tokenizer_manager.py` 没换成包里的版本（第 22 条）：没人要的请求还在解码。换上以后重启 |
| 验收脚本"并发"那项没过 | 先看它报的是不是"没答完"。旧版这项问的是没有标准答案的问题、只查是否正常结束，并发批次一变句子就变，会偶发不过（2026-12-06 遇到一次）；现在的版本改成各答一道加法、核对结果，那一项过了 13/13 |
| 4.3 万 token 以上的输入，prefill 比表里慢 1 s 左右 | `docker exec` 起的服务进程里是不是带了 `SGLANG_QSA_IDX_FAST=0`（A/B 用完忘了去掉）；卡上自检 `tests/qsa_idx_fast_test.py` 应该报"走快速路径=True" |
| 服务日志里有 `Triton kernel '…' took … to compile after serving started`，TTFT 里夹着几秒的卡顿 | 包里的第 20 条内核只编一份、而且后端初始化时已经编好，正常不该有这行。有的话：装的不是包里的版本（看 `port.py status` 是不是 40/40），或者有人往服务里加了新的 Triton 内核——按文件头的写法让它只编一份、启动时预热 |
| 重启后第一条长请求比后面慢好几秒 | 第一个 ≥1024 行的 mix 要现编 `torch.compile` 的图（约 5 s，只有一次）；在意的话起来以后先发一条长请求预热 |
| 解码比表里慢一半 | 先看启动脚本输出的“解码图每步耗时”一行（服务日志里搜 `HC decode graph timing`）：`slow` 里除了 bs6 还有别的、而且没有 `->` 改道，是最大的那张图慢，重启一次；没有这一行：是不是设了 `SGLANG_HC_GRAPH_ROUTING=0`、`decode_cuda_graph_runner.py` 是不是包里的版本（`port.py status` 36/36）。再测各并发档的纯解码，确认 `HIP_VISIBLE_DEVICES` 的卡上没有别人的进程 |
| 启动脚本最后提示“有解码图是慢的而且没法改道” | 最大的那张图（默认列表是 bs16）抽到了慢图，没有更大的图可以改道；这一档的并发会慢一半，在意的话重启一次 |
| 启动日志有 `Config file not found … E=256,N=128,device_name=K100_AI.json` | `SGLANG_MOE_CONFIG_DIR` 没指到 `dcu/moe_configs` |
| `reasoning_content` 是空的，`<think>` 在 content 里 | 启动命令没带 `--reasoning-parser qwen4`，或者分词器的 chat template 不对 |
| 起服务 OOM | 降 `CONTEXT_LENGTH`、`MAX_RUNNING`；注意卡上有没有别人的进程 |
| 改坏了 | `python3 port.py revert`；提示"打完补丁以后又被改过"的文件，确认要丢弃再 `--force` |
| 自己写内核，程序一多就慢得离谱 | gfx928 上很多程序各读"行内只有 256B、行距几 KB"的跨步小块时读带宽会塌（2304 个程序 130 GB/s、7 万个 10 GB/s）。每个程序行内连续读 **≥2KB** |
| Triton 内核里按相对偏移取指针，一跑就 VMFault | 相对偏移是负数时 32 位字节偏移会回绕。把指针 bitcast 成 int64 加偏移再 bitcast 回来（`hcu_small_moe.py` 的 `_pick_ptr`） |
| 想单独试包里的内核 | 别直接改安装目录；改 `files/` 里的文件后 `python3 port.py apply --force`，或者用 `overlay` 生成的覆盖层加 `PYTHONPATH`。`docker exec` 里能看到宿主机上全部的卡，多起的进程都要带 `-e HIP_VISIBLE_DEVICES=` |
