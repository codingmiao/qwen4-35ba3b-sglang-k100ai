# 在 4 张海光 K100_AI 上跑 Qwen4-35B-A3B（海光版 SGLang 0.5.18：移植 + 内核优化）

这个仓库让 **Qwen4-35B-A3B** 在海光 DCU **K100_AI**（gfx928）上、用海光官方的 SGLang 0.5.18 镜像跑起来，
带上一轮针对这张卡的内核优化。照着本文从 `docker pull` 开始走，到能用 `curl` 调用为止。

- 全程在**宿主机**上敲命令，要进容器的地方都用 `docker exec` 写好了。
- 读者需要的：4 张 K100_AI 的机器（root 或 docker 权限）、能访问海光镜像仓库、Qwen4-35B-A3B 的权重、约 220 GB 磁盘。
- 做完是：一个 OpenAI 兼容的接口（`/v1/chat/completions` 等）在 **30400** 端口，支持思考内容、工具调用、图片输入、64k 上下文。
- 镜像本身**不动**：所有改动只在容器里生效，删掉容器就还原；镜像里的 sglang 也可以用 `port.py revert` 一键还原。

> 本文里所有命令和输出都是在一台 4 张 K100_AI 的机器上从零走一遍记下来的（2026-12-07 ~ 12-08），
> 不是照着记忆写的。标"实测"的数字都来自那一次。

## 结果一览（实测）

| 场景 | 结果 |
|---|---|
| 短输入纯解码（每条固定输出 256 token，取 3 次里最好的一次） | c1 69.2  c2 58.8  c4 214.8  c8 335.0  c12 421.2  c16 301.7 tok/s |
| 64k 输入，4 并发，每条输出 512 token | 全部完成 52.4 s，TTFT 中位 32.47 s，合计输出 39.0 tok/s |
| 64k 输入，8 并发，每条输出 512 token | 全部完成 98.7 s，TTFT 中位 53.14 s，合计输出 41.5 tok/s |
| 64k 输入，4 并发，每条输出 2048 token | 全部完成 84.4 s，TTFT 中位 32.21 s，合计输出 97.0 tok/s |
| 64k 输入，8 并发，每条输出 2048 token | 全部完成 145.2 s，TTFT 中位 51.65 s，合计输出 112.8 tok/s |
| gsm8k 抽 100 题，4 并发（temperature 1.0，开思考） | 墙钟 159.1 s，输出 174.6 tok/s，自动判分 98/100（人工复核 98/100） |

这些数怎么来的、怎么看、为什么每次会不一样，见下面[测速](#9-测速)。
64k 这几档的提示是合成的（每条都不一样，前缀缓存帮不上忙），是最吃亏的情况；真实对话里前缀命中时快得多。

## 目录

```
README.md            本文
NOTICE.md            许可和出处
scripts/
  run_container.sh   起容器（只起容器，不起服务）
  server.sh          管服务：start / stop / restart / status / log
benchmarks/          测速脚本（纯标准库，gsm8k_from_hf.py 除外）
  decspeed.py        短输入纯解码
  longcontext.py     64k 输入并发
  gsm8k.py           gsm8k 抽样，准确率 + 速度
  gsm8k_from_hf.py   把 HF / ModelScope 的 gsm8k parquet 转成 gsm8k.py 要的格式
examples/            curl 用的示例图片
qwen4-port/          移植包本体：33 个文件 + 打补丁的工具 + 自检 + 验收脚本，说明见 qwen4-port/README.md
```

## 0. 需要什么

| 项 | 要求 | 我们用的 |
|---|---|---|
| 卡 | 4 张 K100_AI（gfx928，64 GB）。BF16 权重约 127 GB，64 GB 的卡 4 张起 | K100_AI × 4，卡之间只有 PCIe |
| 宿主机 | Linux + docker + 海光 DCU 驱动（有 `/dev/kfd` 和 `/opt/hyhal`）。驱动版本要能跑镜像里的 DTK 2604 | Kylin V10、docker 28.4.0、`hy-smi` 1.19.0（驱动版本没另外核对过，以"镜像能起来"为准） |
| 内存 / 磁盘 | 内存 502 GB；磁盘：镜像 39.9 GB + 权重 106 GB + 余量 | — |
| 镜像 | 下面这一个，别的版本没试过 | 见第 1 步 |
| 权重 | Qwen4-35B-A3B 原版（BF16，33 个 safetensors 分片） | 见第 2 步 |

**`HIP_VISIBLE_DEVICES`**：进到容器里是能看到整机所有卡的（`docker exec` 也一样）。
本仓库默认用卡 `0,1,2,3`；要用别的 4 张，把命令里的 `0,1,2,3` 换掉（`run_container.sh` 里是 `GPUS=`，`server.sh` 里是 `GPUS=`）。
**自己另起任何占卡的进程时都要带 `-e HIP_VISIBLE_DEVICES=<卡号>`**，不带就是整机一起用，会踩到别人。

## 1. 拉镜像，核对

```bash
docker pull harbor.sourcefind.cn:5443/hcu/admin/base/custom:sglang0.5.18-ubuntu22.04-dtk2604-py3.10-20260921-qwen3.8flashnext
```

约 40 GB。拉完核对一下是我们用的那一个：

```bash
docker images --no-trunc | grep qwen3.8flashnext
harbor.sourcefind.cn:5443/hcu/admin/base/custom   sglang0.5.18-ubuntu22.04-dtk2604-py3.10-20260921-qwen3.8flashnext   sha256:0afabcb5a62e8558950edf36da5964a7b694199e183297af0e72af7ddff71d97   2 months ago   39.9GB
```

对得上的是镜像 ID `sha256:0afabcb5a62e8558950edf36da5964a7b694199e183297af0e72af7ddff71d97`。
移植包只认这一个镜像（靠逐个文件比 sha256 来确认"这个文件是不是镜像原文件"），换别的版本 `port.py` 会拒绝写。

镜像里是什么：Ubuntu 22.04、Python 3.10、torch 2.11.0、triton 3.6.0、DTK 2604、sglang 0.5.18
（装在 `/usr/local/lib/python3.10/dist-packages/sglang`）。海光版已经带了 Qwen3.8 的支持，**没有** Qwen4 的——这就是移植包要补的。
**镜像里没有 `/opt/hyhal`**（海光的库在宿主机上），所以起容器时要把它挂进去，`run_container.sh` 已经带了。

## 2. 准备权重

从 Hugging Face 或 ModelScope 下载 `Qwen/Qwen4-35B-A3B` 到宿主机任意目录（下文记作 `<模型目录>`，我们放在 /mydata/models/Qwen4-35B-A3B）。
目录里应该有：

```
config.json  configuration.json  generation_config.json
model-00001-of-00033.safetensors … model-00033-of-00033.safetensors  model.safetensors.index.json
preprocessor_config.json  processor_config.json  video_preprocessor_config.json
tokenizer_config.json  tiktoken.model  encoding_qwen4.py  tokenization_qwen4.py  processing_qwen4.py  qwen4_detector.py
tokenizer-compat/  LICENSE  README.md  README-tokenizer.md
```

一共 106 GB。这个模型的分词器是自定义代码（`tokenization_qwen4.py`），服务必须带 `--trust-remote-code`——启动脚本已经带了。
模型目录是**只读**挂进容器的，不会被改。

## 3. 起容器

```bash
MODEL_DIR=<模型目录> bash scripts/run_container.sh
```

输出（实测）：

```
9c492152a234d3cdea5de88a33f19f1b824cd26438ec9c1d4acc18c7fae51b0e
容器 qwen4-port 起来了（里面还没有服务）。
  移植包（容器内）: /mydata/qwen4-port   ← 宿主机 <本仓库>/qwen4-port
  模型（容器内）:   /mydata/models/Qwen4-35B-A3B   ← 宿主机 <模型目录>（只读）
  卡: 0,1,2,3
下一步: docker exec -e HIP_VISIBLE_DEVICES=0,1,2,3 qwen4-port python3 /mydata/qwen4-port/port.py preflight
```

它做的事：核对模型目录和移植包都在、宿主机有驱动、本地有镜像、没有同名容器，然后

```bash
docker run -d --name qwen4-port --init \
  --network host --ipc host --privileged --shm-size 64g \
  --device /dev/kfd --device /dev/dri --group-add video --cap-add CAP_SYS_PTRACE \
  -v /opt/hyhal:/opt/hyhal:ro \
  -v <本仓库>/qwen4-port:/mydata/qwen4-port \
  -v <模型目录>:/mydata/models/Qwen4-35B-A3B:ro \
  -e HIP_VISIBLE_DEVICES=0,1,2,3 \
  -e TZ=Asia/Shanghai -e LC_ALL=en_US.UTF-8 -e LANG=en_US.UTF-8 -e LANGUAGE=en_US.UTF-8 \
  --entrypoint sleep <镜像> infinity
```

几点说明：

- 容器起来后只是 `sleep`，**里面没有服务**；服务在第 6 步起。
- `--network host`：服务直接用宿主机网络，端口 30400。
- `--init`：让 docker 自带的 init 当 1 号进程，负责回收僵尸进程（服务停掉以后子进程才不会变成 `<defunct>` 堆着）。
- 移植包是**读写**挂进容器的：`port.py apply` 的备份写进它的 `state/` 目录，`revert` 要用。
- 模型目录和移植包在**容器里的路径是固定的**（`/mydata/models/Qwen4-35B-A3B`、`/mydata/qwen4-port`），后面所有命令都按这两个路径写；宿主机上放哪都行。
- 换容器名用 `NAME=`，换卡用 `GPUS=0,1,2,3`。

下文进容器的命令统一写作 `docker exec -e HIP_VISIBLE_DEVICES=0,1,2,3 qwen4-port …`，下文不再重复说明。

## 4. 体检（只读：新容器里第一次约 25 分钟，之后约 15 分钟）

```bash
docker exec -e HIP_VISIBLE_DEVICES=0,1,2,3 qwen4-port python3 /mydata/qwen4-port/port.py preflight
```

它不改任何东西，只回答"这台机器、这个镜像能不能打这个包"：

| 步骤 | 查什么 |
|---|---|
| [1/5] 静态核对 | 33 个文件：镜像里的原文件和包里存的副本逐字节比（`PRISTINE`）、已经打过补丁（`PATCHED`）、新增文件的位置是不是空的（`NEW_ABSENT`）。对不上的报 `MODIFIED`，是阻塞项 |
| [2/5] 环境 | 能不能 import torch / sglang，是不是 HIP、gfx928，版本对不对 |
| [3/5] 导入 | 改动到的模块在打补丁之前 / 之后都能 import，Qwen4 的解析器登记上了没有 |
| [4/5] 上游单测 | SGLang 自带的配置 / 工具调用 / 内容格式单测 |
| [5/5] 内核自检 | 每个新内核上卡对参考实现比一遍（要编译 triton / tilelang：新容器里第一次要十来分钟，编译结果有缓存时 2~3 分钟；要占一下卡） |

输出很长（静态核对每个文件一行），看最后几行就行（实测）：

```
[1/5] 静态核对  sglang：/usr/local/lib/python3.10/dist-packages/sglang（version 0.5.18）
  PRISTINE    kernels/ops/elementwise/fast_topk.py                            镜像原文件，可以替换
  NEW_ABSENT  kernels/ops/quantization/fp4_fake_quant.py                      新增文件，位置是空的
  …（33 个文件各一行）
[2/5] 已生成临时覆盖层（体检用完即删，安装目录不动）
[3/5] 导入探针
      24/24 个模块都能导入，qwen4 解析器已登记
[4/5] 上游单测（Qwen4 配置 / 工具调用 / 内容格式）
      312 passed, 1 deselected in 31.05s
[5/5] 内核自检（QSA 稀疏注意力 + indexer 打分 + hc_mix 混合 + K/V FP4 舍入 + MoE 解码路径 + 少行数 MoE 整块融合 + indexer 融合内核 + 小批量 lm_head 向量内核 + 小批量线性层向量内核 + top-k / top-p 采样融合 + 稀疏注意力解码内核 + 索引器 top-k 的排序 / 并列定序，要编译 triton / tilelang：编译结果有缓存时 2~3 分钟，新容器里第一次要十几分钟）
      设备：K100_AI  arch=gfx928  sparse_attn=/tmp/qwen4port-preflight-lkl9ry0l/sglang/srt/layers/attention/qsa/sparse_attn.py
      …（12 组，每组几行到几十行，每组的最后一行是「结果： 全部通过」）

结论：没有阻塞项，可以 python3 port.py apply
rc=0
```

`--quick` 跳过 [4/5]、[5/5]（也要十来分钟：[3/5] 是把 24 个模块各起一个进程导一遍，每个约半分钟）；`--static-only` 只做 [1/5]，不 import 任何东西，几秒钟。
第一次建议跑完整的。时间都花在 import（约 12 分钟）和内核编译上：上面「25 分钟」是**新起容器里的第一次**，triton / tilelang 要从头编译；编译结果缓存在容器里，`docker rm` 以后就没了，所以同一个容器里第二次跑约 15 分钟。返回码 0 = 没有阻塞项；1 = 有（按它打印的那一项处理，常见原因见[出问题怎么查](#12-出问题怎么查)）。

> 想先在没卡的机器上看看这个包本身对不对：`cd qwen4-port && python3 -I selftest.py`（48 项自检，只用标准库，在临时目录里拿包里存的镜像原文件模拟一遍核对 / 替换 / 还原）。

## 5. 打补丁

```bash
docker exec -e HIP_VISIBLE_DEVICES=0,1,2,3 qwen4-port python3 /mydata/qwen4-port/port.py apply
```

它把包里的 33 个文件装进镜像里的 sglang（28 个替换 + 5 个新增），原文件先备份到 `qwen4-port/state/`。
可以重复跑：已经打过就不会再写。输出（实测）：

```
  PATCHED     kernels/ops/elementwise/fast_topk.py                            已打补丁
  PATCHED     kernels/ops/quantization/fp4_fake_quant.py                      已打补丁
  PATCHED     srt/configs/qwen4_exp.py                                        已打补丁
  …（33 行）
apply 完成：写入 33 个，共 33 个文件。还原：python3 port.py revert
```

随时可以查状态（33/33 就是打全了）：

```bash
docker exec -e HIP_VISIBLE_DEVICES=0,1,2,3 qwen4-port python3 /mydata/qwen4-port/port.py status
```

还原成镜像原样：`port.py revert`（改过的文件它不敢还原，会先告诉你）。
不想动安装目录也可以用 `port.py overlay` 生成一份覆盖层来跑（`Q4_OVERLAY=1`），见 `qwen4-port/README.md`。

## 6. 起服务

```bash
bash scripts/server.sh start
```

它等权重加载完、解码图建完才返回（实测 2.5~3 分钟），服务留在后台。输出（实测）：

```
服务在后台加载（日志: /tmp/qwen4_server.log），等它就绪，最长 3600 秒……
  已等 1 分钟: 
  已等 2 分钟: Multi-thread loading shards:   3% Completed | 1/33 [00:01<00:32,  1.01s/it] …
服务起来了: http://<服务器地址>:30400   （模型名填请求里的 model 字段不校验，随便写，比如 qwen4）
```

背后执行的是（先 `--dry-run` 看一眼是一样的）：

```bash
docker exec -e HIP_VISIBLE_DEVICES=0,1,2,3 -e MODEL_PATH=/mydata/models/Qwen4-35B-A3B qwen4-port \
  bash -c 'cd /mydata/qwen4-port && bash dcu/start_qwen4.sh --dry-run'
```

```
sglang 目录: /usr/local/lib/python3.10/dist-packages/sglang
HIP_VISIBLE_DEVICES=0,1,2,3  TP=4  PORT=30400  上下文=262144  mem-fraction=0.72
日志: /tmp/qwen4_server.log
MoE 内核配置: /mydata/qwen4-port/dcu/moe_configs
HIP_GRAPH_ACCUMULATE_DISPATCH=1 HIP_GRAPH_USE_CMD_CACHE=0 SGLANG_MOE_CONFIG_DIR=/mydata/qwen4-port/dcu/moe_configs python3 -m sglang.launch_server \
    --model-path /mydata/models/Qwen4-35B-A3B \
    --tp 4 \
    --host 0.0.0.0 \
    --port 30400 \
    --dtype bfloat16 \
    --context-length 262144 \
    --mem-fraction-static 0.72 \
    --max-running-requests 16 \
    --reasoning-parser qwen4 \
    --tool-call-parser qwen4 \
    --page-size 64 \
    --mamba-radix-cache-strategy extra_buffer \
    --disable-custom-all-reduce \
    --trust-remote-code
```

几个关键参数：

| 参数 | 为什么 |
|---|---|
| `--tp 4` | 权重切片到 4 张卡 |
| `--context-length 262144` | 上下文 64k。KV 池约 79 万 token：4 条满长输入占 33%，8 条占 66% |
| `--mem-fraction-static 0.72` | 建完 KV 池和解码图每卡还剩约 19 GB |
| `--max-running-requests 16` | 同时在跑的请求上限 |
| `--reasoning-parser qwen4`、`--tool-call-parser qwen4` | 思考内容进 `reasoning_content`，工具调用解析成结构化 |
| `--page-size 64`、`--mamba-radix-cache-strategy extra_buffer` | 前缀缓存；GDN 层的状态用额外 buffer 存（Qwen3.8 同款） |
| `--disable-custom-all-reduce` | 不关的话，解码图 capture 阶段在 aiter 的 all-reduce 里 SIGSEGV（本镜像实测） |
| `--trust-remote-code` | 分词器是自定义代码 |

不带 `--language-model-only`，也就是**多模态**：图片能用（只起语言模型每卡也只省 0.2 GB，不划算）。
可调的环境变量（`CONTEXT_LENGTH=32768 bash scripts/server.sh start` 这样传）和完整参数表见 `qwen4-port/README.md` 的"启动"。

常用：

```bash
bash scripts/server.sh status     # 健康检查 + 补丁状态
bash scripts/server.sh log        # 跟着看服务日志（Ctrl-C 只是退出 tail）
bash scripts/server.sh stop       # 停服务：逐个进程核对命令行以后再杀
bash scripts/server.sh restart    # 重起。注意：重启后速度会变，见"测速"
```

容器整个删了重来（比如想从镜像原样重新开始）：`docker rm -f qwen4-port`，再走第 3 步。
`docker restart qwen4-port` 只是重启容器，**不会**把服务拉起来，要再 `bash scripts/server.sh start`。

## 7. 用 curl 调用

服务地址 `http://127.0.0.1:30400`。请求里的 `model` 字段不校验，写什么都行（下面写 `qwen4`）。

```bash
curl -s http://127.0.0.1:30400/health -o /dev/null -w '%{http_code}\n'      # 200 = 活着
```

### 7.1 对话（非流式，开思考）

```bash
curl -s http://127.0.0.1:30400/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4",
  "messages": [{"role": "user", "content": "9.11 和 9.9 哪个大？"}],
  "max_tokens": 4096
}'
```

```json
{
  "id": "0ac1d12f7f444ffba5b9542d87975c2c",
  "object": "chat.completion",
  "created": 1796658766,
  "model": "qwen4",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "## 答案：9.9 更大\n\n**比较过程：**\n\n两数整数部分相同（都是 9），所以只需比较小数部分。\n\n比较小数大小时，要**从高位（十分位）开始逐位比较**，而不是看小数点后数字的个数：\n\n| | 十分位 | 百分位 |\n|---|---|---|\n| 9.11 | 1 | 1 |\n| 9.9 | **9** | 0 |\n\n十分位上：9 > 1，所以 **9.9 > 9.11**。\n\n**另一种更直观的方法**——把位数补齐（末尾添 0 不改变大小）：\n\n$$9.9 = 9.90,\\qquad 9.11 = 9.11$$\n\n因为 90 个 0.01 > 11 个 0.01，所以 9.90 > 9.11，即 **9.9 > 9.11**。\n\n> ⚠️ 常见错误：觉得\"11 比 9 大，所以 9.11 比 9.9 大\"。小数不是分数，小数点后的数字不能当成整数来比较。\n>\n> 顺便记一下：9.9 与 9.11 相差 0.79，差距其实不小。",
        "reasoning_content": "The user asks: which is larger, 9.11 or 9.9? Answer: 9.9 > 9.11.\n\nExplain: compare decimal parts: 0.11 vs 0.9 = 0.90, so 0.9 > 0.11. So 9.9 > 9.11.\n\nCommon confusion: people may think 11 > 9 so 9.11 > 9.9, but that's wrong.\n\nAnswer in Chinese.",
        "tool_calls": null
      },
      "logprobs": null,
      "finish_reason": "stop",
      "matched_stop": 248046
    }
  ],
  "usage": {
    "prompt_tokens": 36,
    "total_tokens": 461,
    "completion_tokens": 425,
    "prompt_tokens_details": null,
    "reasoning_tokens": 117
  },
  "metadata": {
    "weight_version": "default"
  }
}
```

思考过程在 `reasoning_content` 里，`content` 只有最终回答，`<think>` 标签不会漏出来。

### 7.2 关思考

加 `"chat_template_kwargs": {"enable_thinking": false}`，直接答，快得多：

```bash
curl -s http://127.0.0.1:30400/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4",
  "messages": [{"role": "user", "content": "用一句话介绍一下海光 DCU。"}],
  "max_tokens": 256,
  "chat_template_kwargs": {"enable_thinking": false}
}'
```

```json
{
  "id": "a363b428b1c14b11b2c2bdba0821144e",
  "object": "chat.completion",
  "created": 1796658776,
  "model": "qwen4",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "海光DCU（Deep Computing Unit，深度计算处理器）是海光信息技术股份有限公司研发的一款通用GPU（GPGPU）加速芯片，基于GPGPU架构设计，主要面向人工智能训练与推理、大数据处理、科学计算等高性能计算场景，能够为数据中心和人工智能应用提供强大的并行计算能力，是国产替代英伟达GPU方案的重要组成部分。",
        "reasoning_content": null,
        "tool_calls": null
      },
      "logprobs": null,
      "finish_reason": "stop",
      "matched_stop": 248046
    }
  ],
  "usage": {
    "prompt_tokens": 31,
    "total_tokens": 107,
    "completion_tokens": 76,
    "prompt_tokens_details": null,
    "reasoning_tokens": 0
  },
  "metadata": {
    "weight_version": "default"
  }
}
```

### 7.3 流式

```bash
curl -N -s http://127.0.0.1:30400/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4",
  "messages": [{"role": "user", "content": "从 1 数到 10，只输出数字。"}],
  "max_tokens": 64,
  "stream": true,
  "chat_template_kwargs": {"enable_thinking": false}
}'
```

```
data: {"id":"138151f070ea47eeaef6092d2962d56d","object":"chat.completion.chunk","created":1796658785,"model":"qwen4","choices":[{"index":0,"delta":{"reasoning_content":null,"role":"assistant","content":""},"logprobs":null,"finish_reason":null,"matched_stop":null}]}

data: {"id":"138151f070ea47eeaef6092d2962d56d","object":"chat.completion.chunk","created":1796658785,"model":"qwen4","choices":[{"index":0,"delta":{"reasoning_content":null,"content":"1"},"logprobs":null,"finish_reason":null,"matched_stop":null}]}

…（中间省略。一个 token 一片：数字和数字之间的换行各一片，数字 2~9 各一片；10 是两个 token，所以是两片）…

data: {"id":"138151f070ea47eeaef6092d2962d56d","object":"chat.completion.chunk","created":1796658785,"model":"qwen4","choices":[{"index":0,"delta":{"reasoning_content":null,"content":"1"},"logprobs":null,"finish_reason":null,"matched_stop":null}]}

data: {"id":"138151f070ea47eeaef6092d2962d56d","object":"chat.completion.chunk","created":1796658785,"model":"qwen4","choices":[{"index":0,"delta":{"reasoning_content":null,"content":"0"},"logprobs":null,"finish_reason":null,"matched_stop":null}]}

data: {"id":"138151f070ea47eeaef6092d2962d56d","object":"chat.completion.chunk","created":1796658785,"model":"qwen4","choices":[{"index":0,"delta":{"reasoning_content":null},"logprobs":null,"finish_reason":"stop","matched_stop":248046}]}

data: [DONE]
```

要算生成了多少 token，加 `"stream_options": {"include_usage": true}`，最后一条 `data:` 里带 `usage`。

### 7.4 图片

OpenAI 格式，图片编成 data URL。`examples/red_blue.png` 是一张 64×64 的测试图，左半红、右半蓝：

```bash
B64=$(tr -d '\n' < examples/red_blue.png.base64)     # 就是 base64 -w0 examples/red_blue.png
curl -s http://127.0.0.1:30400/v1/chat/completions -H 'Content-Type: application/json' -d "{
  \"model\": \"qwen4\",
  \"messages\": [{\"role\": \"user\", \"content\": [
    {\"type\": \"image_url\", \"image_url\": {\"url\": \"data:image/png;base64,$B64\"}},
    {\"type\": \"text\", \"text\": \"这张图左右两半各是什么颜色？\"}]}],
  \"max_tokens\": 2048
}"
```

```json
{
  "id": "273accc45353493f893c27636ce26f22",
  "object": "chat.completion",
  "created": 1796658806,
  "model": "qwen4",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "这张图左半部分是**红色**，右半部分是**蓝色**。",
        "reasoning_content": "用户询问图片左右两半的颜色。我需要观察图像：左侧是红色区块，右侧是蓝色区块，中间有清晰的分界线。直接回答即可，不需要冗长推理。语言用中文。",
        "tool_calls": null
      },
      "logprobs": null,
      "finish_reason": "stop",
      "matched_stop": 248046
    }
  ],
  "usage": {
    "prompt_tokens": 97,
    "total_tokens": 155,
    "completion_tokens": 58,
    "prompt_tokens_details": {
      "cached_tokens": 0,
      "image_tokens": 64
    },
    "reasoning_tokens": 42
  },
  "metadata": {
    "weight_version": "default"
  }
}
```

### 7.5 工具调用

```bash
curl -s http://127.0.0.1:30400/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4",
  "messages": [{"role": "user", "content": "北京现在天气怎么样？"}],
  "max_tokens": 4096,
  "tools": [{"type": "function", "function": {
    "name": "get_weather",
    "description": "查询指定城市当前的天气",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
}'
```

```json
{
  "id": "3539f2950ef1408db7592cd118e80368",
  "object": "chat.completion",
  "created": 1796658807,
  "model": "qwen4",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "",
        "reasoning_content": "The user is asking about the weather in Beijing. I'll use the get_weather function.",
        "tool_calls": [
          {
            "id": "call_3703bdcc83214c2db8c7f566",
            "index": 0,
            "type": "function",
            "function": {
              "name": "get_weather",
              "arguments": "{\"city\": \"北京\"}"
            }
          }
        ]
      },
      "logprobs": null,
      "finish_reason": "tool_calls",
      "matched_stop": null
    }
  ],
  "usage": {
    "prompt_tokens": 181,
    "total_tokens": 226,
    "completion_tokens": 45,
    "prompt_tokens_details": null,
    "reasoning_tokens": 19
  },
  "metadata": {
    "weight_version": "default"
  }
}
```

### 7.6 Anthropic 风格的 `/v1/messages`

镜像自带这个入口，打补丁以后思考内容是独立的 `thinking` 块，图片用 `image` 块：

```bash
B64=$(tr -d '\n' < examples/red_blue.png.base64)
curl -s http://127.0.0.1:30400/v1/messages -H 'Content-Type: application/json' -d "{
  \"model\": \"qwen4\",
  \"max_tokens\": 2048,
  \"messages\": [{\"role\": \"user\", \"content\": [
    {\"type\": \"image\", \"source\": {\"type\": \"base64\", \"media_type\": \"image/png\", \"data\": \"$B64\"}},
    {\"type\": \"text\", \"text\": \"这张图左右两半各是什么颜色？\"}]}]
}"
```

```json
{
  "id": "msg_e707fa1baf264a01aff9bd83231b7a2f",
  "type": "message",
  "role": "assistant",
  "content": [
    {
      "type": "thinking",
      "thinking": "用户询问图片左右两半的颜色。我需要观察图像:左半部分是红色,右半部分是蓝色。这是一个简单的二分布局,没有歧义。直接回答即可,不需要冗长推理。语言用中文。"
    },
    {
      "type": "text",
      "text": "这张图左半部分是**红色**,右半部分是**蓝色**。"
    }
  ],
  "model": "qwen4",
  "stop_reason": "end_turn",
  "usage": {
    "input_tokens": 97,
    "output_tokens": 61
  }
}
```

## 8. 验收：确认"补丁生效、输出没坏"

```bash
docker exec -e HIP_VISIBLE_DEVICES=0,1,2,3 qwen4-port python3 /mydata/qwen4-port/dcu/validate_qwen4.py
```

不是跑分，是 13 项功能检查：解析器登记、普通 / 流式对话里 `<think>` `<tool_call>` 不漏、开关思考、工具调用（非流式 / 流式）、
贪心两次一样、20 道三位数乘法、长文本找针（8192 / 32768 两档 × 3 个深度）、4 并发。实测：

```
目标 127.0.0.1:30400
  ✓ 解析器登记为 qwen4           reasoning=qwen4 tool_call=qwen4，context_length=262144  (0.0s)
  ✓ /v1/models 有模型         模型 /mydata/models/Qwen4-35B-A3B  (0.0s)
  ✓ 普通对话                   100 字，6.0s  (6.0s)
  ✓ 流式对话                   首 token 0.20s，共 0.9s  (0.9s)
  ✓ 开思考                    思考 146 字，答: '9.9'  (1.0s)
  ✓ 关思考                    答: '9.9'  (0.3s)
  ✓ 工具调用（非流式）              get_weather({"city": "杭州"})  (0.6s)
  ✓ 工具调用（开思考）              get_weather({"city": "杭州"})，思考 80 字  (0.8s)
  ✓ 工具调用（流式）               get_weather({"city": "杭州"})，首片 0.00s  (0.5s)
  ✓ temperature=0 可复现      两遍一致，35 字  (2.0s)
  ✓ 算术正确率                  20/20 对（100%）；关思考 10/20（只记录，不判）  (23.7s)
  ✓ 长文本找针                  8192: 实测 7382 prompt token✓@10% 20s，✓@50% 1s，✓@90% 13s，找对 3/3；32768: 实测 29306 prompt token✓@10% 7s，✓@50% 4s，✓@90% 3s，找对 3/3  (48.1s)
  ✓ 并发                     4 个并发都成功，最慢 0.4s，合计 0.4s  (0.4s)
  – 没带 --speed：跳过了速度粗测

```

`--quick` 跳过长文本和并发那几项；`--speed` 另外粗测一下速度。退出码 0 = 该过的都过了。

另有一项单独验的——**客户端中途断开不许把服务打死**（镜像里请求被取消的那条路缺一个函数，一走就是 4 个调度进程全死；移植包补上了）：

```bash
python3 qwen4-port/dcu/abort_check.py        # 在宿主机跑（它要用 docker exec 看容器里的日志和进程）；换了容器名加 Q4_CONTAINER=<名字>
```

输出末尾应当是 `结果： 全部通过`。跑的时候别同时跑别的基准（它自己故意断开两条请求）。

## 9. 测速

三个脚本都只用标准库，在宿主机上跑（`--network host`，直接连 30400）。**测速的规矩**先说三条，不然数会看错：

1. **每次重启后先把要引用的并发各测一遍纯解码，慢的重启。** 这张卡上每次启动会抽到几张慢的解码图（原因见 `qwen4-port/README.md`"性能"），
   同一个并发的速度可能只有正常的一半。这是启动之间的事，不是请求之间的事：同一次启动里是稳定的。
2. **输出 tok/s 不能跨并发直接比**，输入不同、批大小不同。
3. 档和档之间要歇一会儿，排队的请求会影响下一档（脚本里已经歇了）。

### 9.1 短输入纯解码

```bash
python3 benchmarks/decspeed.py                      # c = 1 2 4 8 12 16，每条 256 token
```

```

rep0: 1 条 x 256 tok, 墙钟 3.70s, 输出 tok/s(合计) 69.2, 每条 69.2
rep1: 1 条 x 256 tok, 墙钟 3.71s, 输出 tok/s(合计) 69.0, 每条 69.0
rep2: 1 条 x 256 tok, 墙钟 3.71s, 输出 tok/s(合计) 69.0, 每条 69.0
BEST c1: 69.2 tok/s
rep0: 2 条 x 256 tok, 墙钟 8.72s, 输出 tok/s(合计) 58.7, 每条 29.4
rep1: 2 条 x 256 tok, 墙钟 8.74s, 输出 tok/s(合计) 58.6, 每条 29.3
rep2: 2 条 x 256 tok, 墙钟 8.71s, 输出 tok/s(合计) 58.8, 每条 29.4
BEST c2: 58.8 tok/s
rep0: 4 条 x 256 tok, 墙钟 4.78s, 输出 tok/s(合计) 214.1, 每条 53.5
rep1: 4 条 x 256 tok, 墙钟 4.78s, 输出 tok/s(合计) 214.3, 每条 53.6
rep2: 4 条 x 256 tok, 墙钟 4.77s, 输出 tok/s(合计) 214.8, 每条 53.7
BEST c4: 214.8 tok/s
rep0: 8 条 x 256 tok, 墙钟 7.95s, 输出 tok/s(合计) 257.6, 每条 32.2
rep1: 8 条 x 256 tok, 墙钟 6.15s, 输出 tok/s(合计) 333.0, 每条 41.6
rep2: 8 条 x 256 tok, 墙钟 6.11s, 输出 tok/s(合计) 335.0, 每条 41.9
BEST c8: 335.0 tok/s
rep0: 12 条 x 256 tok, 墙钟 8.94s, 输出 tok/s(合计) 343.7, 每条 28.6
rep1: 12 条 x 256 tok, 墙钟 7.31s, 输出 tok/s(合计) 420.5, 每条 35.0
rep2: 12 条 x 256 tok, 墙钟 7.29s, 输出 tok/s(合计) 421.2, 每条 35.1
BEST c12: 421.2 tok/s
rep0: 16 条 x 256 tok, 墙钟 14.02s, 输出 tok/s(合计) 292.2, 每条 18.3
rep1: 16 条 x 256 tok, 墙钟 13.70s, 输出 tok/s(合计) 299.0, 每条 18.7
rep2: 16 条 x 256 tok, 墙钟 13.58s, 输出 tok/s(合计) 301.7, 每条 18.9
BEST c16: 301.7 tok/s
```

### 9.2 64k 输入并发

```bash
python3 benchmarks/longcontext.py --conc 1,4,8 --prompt-tokens 65000 --max-tokens 512
python3 benchmarks/longcontext.py --conc 4,8 --prompt-tokens 63000 --max-tokens 2048 --seed 7
```

提示是合成的（一长串带随机编号的记录，问第一条和最后一条的编号），每条请求内容都不一样，所以**前缀缓存完全帮不上忙**——
这是 64k 最吃亏的情况。实测（下面的数是原样贴的；照着跑一遍数会略有出入，但量级和 TTFT 逐条递增的样子是一样的）：

```
第 1 条提示 64935 token（目标 65000）。逐条数 token、准备提示要一两分钟……
提示都准备好了（最长 64959 token）。先发一条长请求预热……
c=1  提示约 65000 token  输出上限 512  （第 1 遍）
  req0 prompt=64908 out=512  TTFT=10.51s  输出tok/s=68.95 (首字后)  时延=17.93s  回答开头: '# 数据统计结果\n\n我逐条检查了全部 **1113 条**记录，统计状态为"降级'（应为 817269 和 535998）
  汇总: TTFT 中位 10.51s (min 10.51 / max 10.51)  全部完成用了 17.9s  合计输出 tok/s 28.5  单条输出 tok/s 中位 68.95  时延中位 17.93s  最长 17.93s
c=4  提示约 65000 token  输出上限 512  （第 1 遍）
  req0 prompt=64908 out=512  TTFT=11.68s  输出tok/s=12.56 (首字后)  时延=52.45s  回答开头: "I don't see a question or task associate"（应为 817269 和 535998）
  req1 prompt=64909 out=512  TTFT=22.12s  输出tok/s=16.88 (首字后)  时延=52.45s  回答开头: '# 数据统计分析\n\n## 按状态分类统计\n\n| 状态 | 数量 | 占比 |\n|'（应为 593297 和 193852）
  req2 prompt=64909 out=512  TTFT=32.47s  输出tok/s=25.64 (首字后)  时延=52.44s  回答开头: '# 数据分析报告\n\n## 数据集概览\n\n共 **1112 条**记录，每条包含：'（应为 681242 和 561331）
  req3 prompt=64925 out=512  TTFT=41.51s  输出tok/s=46.85 (首字后)  时延=52.44s  回答开头: '我来仔细分析这个请求。用户提供了1114条记录，但没有明确的提问。让我看看这些记'（应为 137884 和 287055）
  汇总: TTFT 中位 32.47s (min 11.68 / max 41.51)  全部完成用了 52.4s  合计输出 tok/s 39.0  单条输出 tok/s 中位 25.64  时延中位 52.45s  最长 52.45s
c=8  提示约 65000 token  输出上限 512  （第 1 遍）
  req0 prompt=64908 out=512  TTFT=11.70s  输出tok/s=5.89 (首字后)  时延=98.67s  回答开头: "I'll analyze these 1113 records systemat"（应为 817269 和 535998）
  req1 prompt=64909 out=512  TTFT=22.15s  输出tok/s=6.69 (首字后)  时延=98.67s  回答开头: '# 数据统计总览\n\n共 **1115 条**记录，按状态分类统计如下：\n\n| 状'（应为 593297 和 193852）
  req2 prompt=64909 out=512  TTFT=42.83s  输出tok/s=9.17 (首字后)  时延=98.66s  回答开头: "I've analyzed this dataset of 1,111 reco"（应为 681242 和 561331）
  req3 prompt=64925 out=512  TTFT=32.52s  输出tok/s=7.74 (首字后)  时延=98.66s  回答开头: '# 数据统计分析\n\n经过逐条扫描全部 **1114 条记录**，按状态分类统计如'（应为 137884 和 287055）
  req4 prompt=64907 out=512  TTFT=53.14s  输出tok/s=11.25 (首字后)  时延=98.66s  回答开头: "I've received 1,117 records containing s"（应为 220094 和 902375）
  req5 prompt=64886 out=512  TTFT=63.57s  输出tok/s=14.59 (首字后)  时延=98.66s  回答开头: '# 数据分析报告\n\n我从全部 **1113 条**记录中进行了系统统计分析。\n\n'（应为 226896 和 440612）
  req6 prompt=64922 out=512  TTFT=74.08s  输出tok/s=20.83 (首字后)  时延=98.66s  回答开头: '# 数据分析报告\n\n我已仔细阅读全部 **1118 条**记录，以下是按状态分类'（应为 268953 和 280273）
  req7 prompt=64932 out=512  TTFT=82.89s  输出tok/s=32.48 (首字后)  时延=98.66s  回答开头: '经过对您提供的 1116 条日志数据的详细分析和统计，以下是各维度的汇总报告：\n'（应为 374827 和 545937）
  汇总: TTFT 中位 53.14s (min 11.70 / max 82.89)  全部完成用了 98.7s  合计输出 tok/s 41.5  单条输出 tok/s 中位 11.25  时延中位 98.66s  最长 98.67s
第 1 条提示 62930 token（目标 63000）。逐条数 token、准备提示要一两分钟……
提示都准备好了（最长 62955 token）。先发一条长请求预热……
c=4  提示约 63000 token  输出上限 2048  （第 1 遍）
  req0 prompt=62903 out=2048  TTFT=11.50s  输出tok/s=28.09 (首字后)  时延=84.42s  回答开头: '# 数据分析报告\n\n我对这 1081 条记录进行了系统统计分析。每条记录包含：编'（应为 459954 和 703366）
  req1 prompt=62928 out=2048  TTFT=21.79s  输出tok/s=32.70 (首字后)  时延=84.42s  回答开头: '# 数据分析结果\n\n## 数据结构识别\n\n每条记录包含：**编号**、**关键词'（应为 399865 和 260235）
  req2 prompt=62910 out=2048  TTFT=32.21s  输出tok/s=39.22 (首字后)  时延=84.42s  回答开头: 'I have received and processed the datase'（应为 938504 和 123345）
  req3 prompt=62928 out=2048  TTFT=40.07s  输出tok/s=46.18 (首字后)  时延=84.42s  回答开头: "I've read through all 1081 entries. Each"（应为 896960 和 608455）
  汇总: TTFT 中位 32.21s (min 11.50 / max 40.07)  全部完成用了 84.4s  合计输出 tok/s 97.0  单条输出 tok/s 中位 39.22  时延中位 84.42s  最长 84.42s
c=8  提示约 63000 token  输出上限 2048  （第 1 遍）
  req0 prompt=62903 out=2048  TTFT=11.50s  输出tok/s=15.31 (首字后)  时延=145.23s  回答开头: "I've reviewed all 1081 entries. Each fol"（应为 459954 和 703366）
  req1 prompt=62928 out=2048  TTFT=21.77s  输出tok/s=16.59 (首字后)  时延=145.23s  回答开头: '# 数据统计分析\n\n我对这 1079 条记录进行了逐一统计，结果如下：\n\n## '（应为 399865 和 260235）
  req2 prompt=62910 out=2048  TTFT=32.19s  输出tok/s=18.12 (首字后)  时延=145.23s  回答开头: '经过对您提供的 1083 条日志数据的仔细统计与分析，结果如下：\n\n### 统计'（应为 938504 和 123345）
  req3 prompt=62928 out=2048  TTFT=41.41s  输出tok/s=19.73 (首字后)  时延=145.23s  回答开头: "I've analyzed all 1,081 records. Here is"（应为 896960 和 608455）
  req4 prompt=62897 out=2048  TTFT=51.65s  输出tok/s=21.89 (首字后)  时延=145.22s  回答开头: "I've analyzed all 1083 entries. Here is "（应为 631274 和 106587）
  req5 prompt=62891 out=2048  TTFT=61.99s  输出tok/s=24.61 (首字后)  时延=145.22s  回答开头: '# 数据分析结果\n\n我对这1080条记录进行了统计分析，以下是关键发现：\n\n--'（应为 641357 和 652563）
  req6 prompt=62911 out=2048  TTFT=71.19s  输出tok/s=27.67 (首字后)  时延=145.22s  回答开头: '# 数据分析报告\n\n## 总览统计\n\n| 状态 | 数量 |\n|------|-'（应为 304422 和 752024）
  req7 prompt=62915 out=2048  TTFT=79.77s  输出tok/s=31.29 (首字后)  时延=145.22s  回答开头: '经过对您提供的 1080 条运维日志数据的详细分析和统计，结果如下：\n\n### '（应为 891103 和 360234）
  汇总: TTFT 中位 51.65s (min 11.50 / max 79.77)  全部完成用了 145.2s  合计输出 tok/s 112.8  单条输出 tok/s 中位 21.89  时延中位 145.23s  最长 145.23s
```

怎么看：服务是**串行 prefill** 的，一条 65k 的输入要约 10.51 s，所以第 k 条请求的 TTFT ≈ k × 这个数；
4 并发"全部完成"的时间差不多就是 4 条的 prefill 加上解码。真实使用里多轮对话只有新增的部分要算（前缀缓存命中），比这个快得多。
每一行里 `输出tok/s` 是这一条在首字之后的速率；「合计输出 tok/s」是总输出 token ÷ 墙钟。

### 9.3 gsm8k

数据：HF `openai/gsm8k`（配置 `main`，split `test`，1319 题）或 ModelScope `AI-ModelScope/gsm8k` 的 parquet，转成 JSON：

```bash
# 下 main/test 的 parquet（文件名形如 test-00000-of-00001.parquet），放到 data/ 下。要 pyarrow——镜像里有，借容器用一下：
docker run --rm --entrypoint python3 -v "$PWD/benchmarks":/b:ro -v "$PWD/data":/d \
  harbor.sourcefind.cn:5443/hcu/admin/base/custom:sglang0.5.18-ubuntu22.04-dtk2604-py3.10-20260921-qwen3.8flashnext \
  /b/gsm8k_from_hf.py -o /d/gsm8k.json /d/test-00000-of-00001.parquet
```

输出应当是 `1319 题 -> /d/gsm8k.json`。也可以自己准备一份同格式的（JSON 列表，每项 `{"question", "answer"}`，`answer` 最后一行是 `#### <数字>`）。

```bash
python3 benchmarks/gsm8k.py --data data/gsm8k.json --n 100 --conc 4 --tag qwen4 --out-dir results
```

参数 temperature 1.0、top_p 1.0、max_tokens 4096、开思考。实测：

```
health 200
port=30400 model=qwen4 n=100 并发=4 seed=42  前几个下标内容: ['52', '5', '83', '10', '70', '36', '48', '16']
准确率 98/100 = 98.0%   出错/没答完 0   总墙钟 159.1s   合计输出 tok/s 174.6
输出 token: 中位 240 均值 278 最大 1033   其中思考 token 中位 76
TTFT 中位 0.23s (min 0.19 / max 3.29)   时延中位 5.3s (max 22.7s)   每条纯解码 tok/s 中位 47.8
--- 样例 i=0 gold=52 pred=52.0 思考结尾: 'First: 47, second: 52, third: 52 + 5 = 57. Average = (47+52+57)/3 = 156/3 = 52.' | 正文: '## Step 1: Identify the three measurements\n\n- **First test:** 47 WPM\n- **Second test:** increased to 52 WPM\n- **Third test:** increases by 5 more WPM from the second test → 52 + 5 = **57 WPM**\n\n## Ste'
--- 样例 i=1 gold=5 pred=5.0 思考结尾: '2 children × 5 changes per day = 10 changes per day. Wife changes half: 5. Jordan changes 5.' | 正文: '## Step 1: Find the total number of diaper changes per day\n\nJordan has 2 children, and each child needs 5 diaper changes per day.\n\n2 children × 5 changes = **10 diaper changes per day**\n\n## Step 2: Fi'
判错的 2 条（人工复核这些；逐条结果在 results/gsm8k_result_qwen4.jsonl）：
  i=42 gold=150 pred=240.0 出错=None 正文结尾: 's**\n\n(Check another way: Marin eats 4 × 30 = 120 apples, Nancy eats 4 × 30 = 120 apples, and 120 + 120 = 240.)\n\n#### 240'
  i=47 gold=2 pred=1.0 出错=None 正文结尾: 'n)\n- After Tuesday: 1.75 in → must recycle\n\nSo he gets exactly **one more day** of writing before recycling.\n\n#### 1 day'
```

**自动判分会低估**：`#### 42` 后面还跟着解释的会被判错。脚本会把判错的题号列出来，报分之前把这几条人工看一遍
（逐条结果在 `results/gsm8k_result_qwen4.jsonl`，每条带正文结尾）。上面这次判错的 2 条人工看过，都是真算错了。再跑一遍会差一两分（temperature 1.0）：我们上一次跑是 97，多出来的那条判错是第 3 题（鞋盒那道），模型算对了，只是 `####` 后面没写单个数字。

## 10. 这个包做了什么

一句话：海光版 SGLang 0.5.18 不认识 Qwen4，而且它自带的几个内核在 gfx928 上有问题或者慢。移植包做两类事。

**正确性 / 能跑**（不带这些跑不了或会算错）：

- **Qwen4 支持**：把上游 [PR #55182](https://github.com/sgl-project/sglang/pull/55182) 里 DCU 用得上的部分手工移到海光版的源码上（解析器、配置、接口，15 个文件约 520 行）。
- **修镜像自带的崩溃**：QSA 稀疏注意力的 Triton 内核在 gfx928 上申请的共享内存超过硬件上限，**任何超过 32 个 token 的请求都会把 4 个调度进程全部打死**。
- **修镜像自带的不可复现**：hyper-connection 的融合内核用原子加，求和顺序不固定，同一个提示贪心解码结果会漂。
- **修"客户端断开打死服务"**：调度进程里有个函数没带进镜像，请求被取消就 NameError 退出。
- **长上下文贪心解码可复现**：索引器 top-k 内核的输出顺序和并列时的选择不固定，序列超过约 2052 个 token 以后结果每次不一样；加了定序。

**提速**（每条都可以用一个环境变量关掉做 A/B）：MoE GEMM 调参表、解码时 MoE 整块融合（16 个内核 → 5 个）、
hyper-connection 的归一化 + 门控 + combine 融合、indexer 的归一化 / RoPE / 写缓存融合（一层 45 → 4 个内核）、
indexer 打分换 Triton 内核（prefill）、K/V FP4 舍入融合、lm_head 和小批量线性层的向量内核、top-k / top-p 采样融合、稀疏注意力的解码内核（每层 390 → 15~72 µs）。

累计效果（同一台机器，纯解码）：c1 30 → 69、c4 95 → 215、c8 165 → 335、c12 218 → 421 tok/s。

每一项的原理、数值上和原路径差多少、量过的数、开关名，都在 `qwen4-port/README.md`（"它做十六件事"、"移植和改了什么"、"性能"）。
常动的开关：

| 环境变量 | 默认 | 设成 0 以后 |
|---|---|---|
| `SGLANG_HC_SMALL_MOE` | 开 | 解码时 MoE 走原来的一串内核 |
| `SGLANG_HC_NORM_GATE` | 开 | hyper-connection 的归一化 + 门控 + combine 走原来的两头 |
| `SGLANG_QSA_IDX_FUSED` | 开 | indexer 的归一化 / RoPE / 写缓存走 torch 拆开算的路 |
| `SGLANG_QSA_IDX_FAST` | 开 | indexer 打分走镜像原来的 tilelang 内核（prefill 慢 3~18 倍） |
| `SGLANG_HC_LM_HEAD_VEC` / `SGLANG_HC_LINEAR_VEC` | 开 | lm_head / 小批量线性层走库里的 GEMM |
| `SGLANG_HC_TOPK_SAMPLE` | 开 | 采样走原来的"整行排序"路径 |
| `SGLANG_HC_SPARSE_DECODE` | 开 | 稀疏注意力解码走镜像原来的内核 |
| `SGLANG_HC_TOPK_SORT` | 开 | 索引器 top-k 用镜像内核的原样输出（长上下文贪心解码不再可复现） |
| `SGLANG_KV_FP4_FAST` | 开 | K/V 的 FP4 舍入走 torch 版 |
| `SGLANG_HC_MIX_ATOMIC` | 关 | 用回镜像原来的原子加内核（结果会漂） |
| `SGLANG_HC_MIX_FAST` | 开 | prefill 的 mix 走原来的干法 |

给服务带开关：`EXTRA_DOCKER_ARGS='-e SGLANG_HC_TOPK_SAMPLE=0' bash scripts/server.sh restart`。

## 11. 已知的限制

- **只在这一个镜像、这一种卡上验证过**。调参表和内核配置表都是按 `K100_AI` / gfx928 选的，别的卡要重新调。
- **64k 的瓶颈在 prefill**：prefill 是串行的，4 条 65k 的输入就是 4 × 10 s 的 TTFT 递增。解码侧的优化对这一档帮助有限。
- 视觉塔的数值正确性没有专门验过，只有"模型看懂了图片"这个旁证；视频输入没测。
- 没移植上游 PR 里的 attention 优化（GDN / attention 后端改动、FP4-KV cache 等都挂在 CUDA / Blackwell 条件后面），DCU 走海光自己的实现。
- 多个新内核的累加顺序和原路径不同，**不逐位相同**（误差量级在各内核的自检里给了）；关思考、贪心（temperature 0）下结果可复现。
- 启动日志里这几行是噪声，不用管：`multimodal all-gather disabled (CUDA error: invalid argument)`、tilelang 的 `Data race detected`。

## 12. 出问题怎么查

| 现象 | 多半是 | 怎么办 |
|---|---|---|
| `run_container.sh`：`本地没有镜像` | 没 pull，或者 tag 写错（要带 `harbor.sourcefind.cn:5443/` 前缀） | 回第 1 步 |
| `run_container.sh`：`宿主机上没有 /opt/hyhal` | 宿主机没装海光驱动 | 先装驱动 |
| `run_container.sh`：同名容器已经存在 | 之前起过 | `docker rm -f qwen4-port` 再来（里面打过补丁也没了，正好从镜像原样开始） |
| preflight 报 `MODIFIED` / `对不上` | 容器里的 sglang 被别的东西改过，或者镜像不是那一个 | `docker rm -f` 重新起容器；核对镜像 ID |
| preflight [5/5] 某一项内核自检没过 | 卡被别人占着，或者不是 gfx928 | 看 `hy-smi`；等卡空了再跑 |
| `server.sh start` 打印"服务没起来"和日志最后 40 行 | 常见：端口被占、显存不够（别人在用这几张卡）、`MODEL_PATH` 不对 | 按日志那一行处理；`bash scripts/server.sh log` 看全的 |
| 起服务卡在加载权重 | 106 GB 权重在慢盘上要很久 | 等；`LOAD_TIMEOUT=7200 bash scripts/server.sh start` |
| 请求超过 32 个 token 服务整个退出 | `sparse_attn.py` 那个修复没打上 | `port.py status` 看 33/33；重跑 `apply` |
| 客户端断开以后服务没响应 | `scheduler.py` 那个修复没打上 | 同上 |
| 同一个提示贪心解码结果不一样 | 序列超过约 2052 token 且 `SGLANG_HC_TOPK_SORT=0`；或者开了 `SGLANG_HC_MIX_ATOMIC` | 把开关改回默认 |
| 速度只有别人的一半 | 启动抽到了慢的解码图 | 重启，再测纯解码 |
| `docker exec … python3 port.py` 报环境错误 | 在宿主机跑了 | 要在容器里跑，而且不要加 `-I` |

更多见 `qwen4-port/README.md` 的"出问题怎么查"。
