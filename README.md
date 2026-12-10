# 在 4 张海光 K100_AI 上跑 Qwen4-35B-A3B（海光版 SGLang 0.5.18：移植 + 内核优化）

这个仓库让 **Qwen4-35B-A3B** 在海光 DCU **K100_AI**（gfx928）上、用海光官方的 SGLang 0.5.18 镜像跑起来，
带上针对这张卡的内核优化（解码和 prefill 两边都有）。照着本文从 `docker pull` 开始走，到能用 `curl` 调用为止。

- 全程在**宿主机**上敲命令，要进容器的地方都用 `docker exec` 写好了。
- 读者需要的：4 张 K100_AI 的机器（root 或 docker 权限）、能访问海光镜像仓库、Qwen4-35B-A3B 的权重、约 220 GB 磁盘。
- 做完是：一个 OpenAI 兼容的接口（`/v1/chat/completions` 等）在 **30400** 端口，支持思考内容、工具调用、图片输入、256k 上下文。
- 镜像本身**不动**：所有改动只在容器里生效，删掉容器就还原；镜像里的 sglang 也可以用 `port.py revert` 一键还原。

> 本文里所有命令和输出都是在一台 4 张 K100_AI 的机器上从零走一遍记下来的（2026-12-10，移植包 40 个文件这一版；拉镜像、起容器那两段的输出是 12-08 记的），
> 不是照着记忆写的。标"实测"的数字都来自那一次。
> 有一处例外：录完以后包里又加了一条解码优化（第 26 条，稀疏注意力的解码直接从池子里取数，见第 10 节）。它只在长上下文的解码上有收益
> （另一次启动量的，64k 输入的四档快 0.3%~1.5%），短输入的纯解码开关前后量过没差别。本文的输出没有按它重录，还是上面那一次的；这一条自己的数在 `qwen4-port/README.md`。

## 结果一览（实测）

| 场景 | 结果 |
|---|---|
| 短输入纯解码（每条固定输出 256 token，取 3 次里最好的一次） | c1 70.6  c2 111.0  c4 216.4  c8 338.1  c12 421.5  c16 505.0 tok/s |
| 64k 输入，4 并发，每条输出 512 token | 全部完成 39.3 s，TTFT 中位 22.76 s，合计输出 52.2 tok/s |
| 64k 输入，8 并发，每条输出 512 token | 全部完成 72.2 s，TTFT 中位 37.37 s，合计输出 56.7 tok/s |
| 64k 输入，4 并发，每条输出 2048 token | 全部完成 69.5 s，TTFT 中位 22.72 s，合计输出 117.9 tok/s |
| 64k 输入，8 并发，每条输出 2048 token | 全部完成 114.5 s，TTFT 中位 36.41 s，合计输出 143.0 tok/s |
| gsm8k 抽 100 题，4 并发（temperature 1.0，开思考） | 墙钟 160.9 s，输出 184.3 tok/s，自动判分 96/100（人工复核 99/100） |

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
qwen4-port/          移植包本体：40 个文件 + 打补丁的工具 + 自检 + 验收脚本（功能验收、取消请求、/v1/messages 各一个），说明见 qwen4-port/README.md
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
41:apply 完成：写入 40 个，共 40 个文件。还原：python3 port.py revert
83:40/40 已打补丁；sglang：/usr/local/lib/python3.10/dist-packages/sglang（version 0.5.18）
84:已经是打过补丁的状态（40 个文件），没有要写的。
126:40/40 已打补丁；sglang：/usr/local/lib/python3.10/dist-packages/sglang（version 0.5.18）
127:sglang 目录: /usr/local/lib/python3.10/dist-packages/sglang
== 13:10:46 step start
  PATCHED     srt/models/qwen2_moe.py                                         已打补丁
  PATCHED     srt/models/qwen4_exp.py                                         已打补丁
  PATCHED     srt/multimodal/processors/qwen_vl.py                            已打补丁
  PATCHED     srt/parser/reasoning_parser.py                                  已打补丁
  PATCHED     srt/parser/template_detection.py                                已打补丁
  PATCHED     srt/parser/template_manager.py                                  已打补丁
  PATCHED     srt/sampling/sampling_batch_info.py                             已打补丁
  PATCHED     srt/utils/hf_transformers/common.py                             已打补丁
  PATCHED     srt/utils/hf_transformers/config.py                             已打补丁
40/40 已打补丁；sglang：/usr/local/lib/python3.10/dist-packages/sglang（version 0.5.18）
 (ms/step) bs1=12.9 bs2=16.3 bs4=15.5 bs6=17.9 bs8=19.3 bs12=22.7 bs16=25.2; slow []; replay on larger graph none   ← 解码图每步耗时（ms），slow = 慢的那张，-> = 改到哪张图上
就绪以后现编的 Triton 内核: 0 次（TP0 上数；0 最好，见 README 第 3 步编译缓存）
现编行数 76
== 13:15:04 step decspeed
try 1: timing: (ms/step) bs1=12.9 bs2=16.3 bs4=15.5 bs6=17.9 bs8=19.3 bs12=22.7 bs16=25.2; slow []; replay on larger graph none | BEST c1: 70.6 tok/s BEST c2: 111.0 tok/s BEST c4: 216.4 tok/s BEST c8: 338.1 tok/s BEST c12: 421.5 tok/s BEST c16: 505.0 tok/s 
现编行数 88
== 13:17:16 step validate
exit=0
  – 没带 --speed：跳过了速度粗测

PASS：13 项通过，0 项没过
== 13:18:32 step abort
exit=0
  ok   3) 整份日志里没有 Scheduler hit an exception
  ok   3) 调度进程自始至终是同一批
结果： 全部通过
== 13:20:13 step check_api
exit=0
ALLDONE
16/16 HTTP 200，流式的 message_delta 里 usage 都带输入和输出
== 13:20:28 step curl
exit=0
7
== 13:20:38 step long512
exit=0
  汇总: TTFT 中位 7.31s (min 7.31 / max 7.31)  全部完成用了 14.4s  合计输出 tok/s 35.5  单条输出 tok/s 中位 71.83  时延中位 14.44s  最长 14.44s
c=4  提示约 65000 token  输出上限 512  （第 1 遍）
  req0 prompt=64908 out=512  TTFT=8.19s  输出tok/s=16.48 (首字后)  时延=39.27s  回答开头: '# 数据分析结果\n\n我对这1113条记录进行了统计分析，以下是各维度的汇总：\n\n'（应为 817269 和 535998）
  req1 prompt=64909 out=512  TTFT=15.48s  输出tok/s=21.52 (首字后)  时延=39.27s  回答开头: "I've read through all 1,115 entries. How"（应为 593297 和 193852）
--
  汇总: TTFT 中位 22.76s (min 8.19 / max 29.00)  全部完成用了 39.3s  合计输出 tok/s 52.2  单条输出 tok/s 中位 31.02  时延中位 39.27s  最长 39.27s
c=8  提示约 65000 token  输出上限 512  （第 1 遍）
--
  req2 prompt=64909 out=512  TTFT=15.48s  输出tok/s=9.03 (首字后)  时延=72.18s  回答开头: '# 数据统计分析\n\n我统计了所有 **1112 条**记录，按状态分类汇总如下：'（应为 681242 和 561331）
  req3 prompt=64925 out=512  TTFT=30.07s  输出tok/s=12.16 (首字后)  时延=72.18s  回答开头: "I've analyzed all 1,114 entries. Here is"（应为 137884 和 287055）
--
  req5 prompt=64886 out=512  TTFT=37.37s  输出tok/s=14.71 (首字后)  时延=72.17s  回答开头: '# 数据统计汇总\n\n## 一、按状态分布统计\n\n| 状态 | 数量 | 占比 |'（应为 226896 和 440612）
  req6 prompt=64922 out=512  TTFT=52.01s  输出tok/s=25.39 (首字后)  时延=72.17s  回答开头: '# 数据分析报告\n\n我从这1118条记录中完成了以下维度的统计分析：\n\n---\n'（应为 268953 和 280273）
--
  汇总: TTFT 中位 37.37s (min 8.20 / max 58.03)  全部完成用了 72.2s  合计输出 tok/s 56.7  单条输出 tok/s 中位 14.71  时延中位 72.18s  最长 72.18s
== 13:26:11 step long2048
exit=0
  汇总: TTFT 中位 22.72s (min 8.13 / max 28.07)  全部完成用了 69.5s  合计输出 tok/s 117.9  单条输出 tok/s 中位 43.82  时延中位 69.46s  最长 69.46s
c=8  提示约 63000 token  输出上限 2048  （第 1 遍）
--
  汇总: TTFT 中位 36.41s (min 8.19 / max 56.11)  全部完成用了 114.5s  合计输出 tok/s 143.0  单条输出 tok/s 中位 26.21  时延中位 114.54s  最长 114.54s
== 13:31:39 step gsm8k
exit=0
准确率 96/100 = 96.0%   出错/没答完 0   总墙钟 160.9s   合计输出 tok/s 184.3
  i=3 gold=10 pred=4.0 出错=None 正文结尾: 'm has **4 blue and 6 red shoe boxes** left — 10 shoe boxes in total.\n\n#### 4 blue and 6 red shoe boxes remain (10 total)'
  i=25 gold=250 pred=3000.0 出错=None 正文结尾: 's $500 per month:\n\n$750 − $500 = **$250**\n\n#### He makes a profit of $250 per month (which would be $3,000 over a year).'
  i=29 gold=106 pred=6.0 出错=None 正文结尾: '100 she borrowed plus $6 in interest.\n\n#### Mandy should give Benedict **$106** (that is, $100 principal + $6 interest).'
  i=42 gold=150 pred=240.0 出错=None 正文结尾: ' days = **240 apples**\n\n(Check another way: each person eats 4 × 30 = 120 apples, and 120 + 120 = 240.)\n\n#### 240 apples'
现编行数 135；timing: (ms/step) bs1=12.9 bs2=16.3 bs4=15.5 bs6=17.9 bs8=19.3 bs12=22.7 bs16=25.2; slow []; replay on larger graph none
== 13:34:20 step DONE
== 13:34:20 step restore_gateway
pub 服务 stop rc=0
网关服务启动脚本已在后台拉起，输出在 <录输出的目录>/gw_restart.txt
ALLDONE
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
- **编译缓存**（可选，长期用建议挂出来）：sglang 把 Triton / inductor 的编译缓存放容器里的 `/root/.cache/sglang`，`docker rm` 以后就没了。
  不挂的话，换容器以后的第一次启动要现编 30 多次内核（一个进程上一分多钟），而且其中一部分是服务就绪以后、头几条新形状的请求来了才编的——
  编的时候引擎停住，第一条不命中的 64k 输入首字要多等约 10 秒（之后同样的形状不再编）。要挂出来：

  ```bash
  EXTRA_DOCKER_ARGS='-v <宿主机目录>:/root/.cache/sglang' MODEL_DIR=<模型目录> bash scripts/run_container.sh
  ```

  下面录输出时没挂。照着本文从头走到第 6 步，容器里的缓存是冷的，所以启动输出里有现编内核的行：这次启动用了 233 s，服务就绪以前 TP0 上现编了 19 个内核（合计 35.5 s）。就绪以后头一轮走第 7~9 步时还有——头一次遇到的新形状各编一次、编的时候引擎停住（每个 1~6 s）；记录脚本在三个时点数过日志里 `took … to compile after serving started` 的行数（4 个进程合计）：刚就绪 76 行，跑完解码测速 88 行，跑完 gsm8k 135 行。同一个容器紧接着再启动一次（缓存热了）是 163 s，把验收、取消请求自检、接口 16 条重跑一遍以后这个数还是 0（见第 6 步末尾）。
  所以 `scripts/server.sh status` 末尾那行“就绪以后现编的 Triton 内核”要跑过一轮请求以后再看：新容器里刚就绪时是 0 不算数。

下文进容器的命令统一写作 `docker exec -e HIP_VISIBLE_DEVICES=0,1,2,3 qwen4-port …`，下文不再重复说明。

## 4. 体检（只读，约 21 分钟）

```bash
docker exec -e HIP_VISIBLE_DEVICES=0,1,2,3 qwen4-port python3 /mydata/qwen4-port/port.py preflight
```

它不改任何东西，只回答"这台机器、这个镜像能不能打这个包"：

| 步骤 | 查什么 |
|---|---|
| [1/5] 静态核对 | 40 个文件：镜像里的原文件和包里存的副本逐字节比（`PRISTINE`）、已经打过补丁（`PATCHED`）、新增文件的位置是不是空的（`NEW_ABSENT`）。对不上的报 `MODIFIED`，是阻塞项 |
| [2/5] 环境 | 能不能 import torch / sglang，是不是 HIP、gfx928，版本对不对 |
| [3/5] 导入 | 改动到的模块在打补丁之前 / 之后都能 import，Qwen4 的解析器登记上了没有 |
| [4/5] 上游单测 | SGLang 自带的配置 / 工具调用 / 内容格式单测 |
| [5/5] 内核自检 | 每个新内核上卡对参考实现比一遍（[5/5] 要编译 triton / tilelang，要占一下卡） |

输出很长（静态核对每个文件一行），看最后几行就行（实测）：

```
[1/5] 静态核对  sglang：/usr/local/lib/python3.10/dist-packages/sglang（version 0.5.18）
  PRISTINE    kernels/ops/elementwise/fast_topk.py                            镜像原文件，可以替换
  NEW_ABSENT  kernels/ops/quantization/fp4_fake_quant.py                      新增文件，位置是空的
  …（40 个文件各一行）
[2/5] 已生成临时覆盖层（体检用完即删，安装目录不动）
[3/5] 导入探针
      27/27 个模块都能导入，qwen4 解析器已登记
[4/5] 上游单测（Qwen4 配置 / 工具调用 / 内容格式）
      312 passed, 1 deselected in 31.88s
[5/5] 内核自检（QSA 稀疏注意力 + indexer 打分 + hc_mix 混合 + K/V FP4 舍入 + MoE 解码路径 + 少行数 MoE 整块融合 + indexer 融合内核 + indexer 解码打分 + 小批量 lm_head 向量内核 + 小批量线性层向量内核 + top-k / top-p 采样融合 + 稀疏注意力解码内核 + PLE 短卷积的 prefill 内核 + 索引器 top-k 的排序 / 并列定序 + 慢图改道的判定，要编译 triton / tilelang，要占一下卡；19 个自检脚本各起一个进程）
      设备：K100_AI  arch=gfx928  sparse_attn=/tmp/qwen4port-preflight-az_3pha7/sglang/srt/layers/attention/qsa/sparse_attn.py
      …（14 组，每组几行到几十行，每组的最后一行是「结果： 全部通过」）

结论：没有阻塞项，可以 python3 port.py apply
```

`--quick` 跳过 [4/5]、[5/5]（本文这次同一条命令 87 秒）；`--static-only` 只做 [1/5]，不 import 任何东西（实测 23 秒）。
第一次建议跑完整的。本文贴的这一次是 21 分钟（容器里的编译缓存已经是热的；缓存是空的第一次 24 分钟），同一个容器里紧接着再跑一遍也是 20 分钟：[3/5] 62 秒（27 个模块放在一个进程里导入；有模块失败了才单独再起进程重跑一遍，分清是它自己导不进、还是和别的模块一起导入时才失败），[4/5] 42 秒，[5/5] 约 19 分钟。`--quick` 就是只跑到 [3/5]。时间主要花在 [5/5]：19 个自检脚本各起一个进程，每个都先把 torch 和 sglang 导一遍。内核编译的结果缓存在容器里，`docker rm` 以后就没了（见第 3 步「编译缓存」）。返回码 0 = 没有阻塞项；1 = 有（按它打印的那一项处理，常见原因见[出问题怎么查](#12-出问题怎么查)）。

> 想先在没卡的机器上看看这个包本身对不对：`cd qwen4-port && python3 -I selftest.py`（78 项自检，只用标准库，在临时目录里拿包里存的镜像原文件模拟一遍核对 / 替换 / 还原）。

## 5. 打补丁

```bash
docker exec -e HIP_VISIBLE_DEVICES=0,1,2,3 qwen4-port python3 /mydata/qwen4-port/port.py apply
```

它把包里的 40 个文件装进镜像里的 sglang（33 个替换 + 7 个新增），原文件先备份到 `qwen4-port/state/`。
可以重复跑：已经打过就不会再写。输出（实测）：

```
  PATCHED     kernels/ops/elementwise/fast_topk.py                            已打补丁
  PATCHED     kernels/ops/quantization/fp4_fake_quant.py                      已打补丁
  PATCHED     srt/configs/qwen4_exp.py                                        已打补丁
  …（40 行）
apply 完成：写入 40 个，共 40 个文件。还原：python3 port.py revert
```

随时可以查状态（40/40 就是打全了）：

```bash
docker exec -e HIP_VISIBLE_DEVICES=0,1,2,3 qwen4-port python3 /mydata/qwen4-port/port.py status
```

还原成镜像原样：`port.py revert`（改过的文件它不敢还原，会先告诉你）。
不想动安装目录也可以用 `port.py overlay` 生成一份覆盖层来跑（`Q4_OVERLAY=1`），见 `qwen4-port/README.md`。

## 6. 起服务

```bash
bash scripts/server.sh start
```

它等权重加载完、解码图建完才返回（233 s，编译缓存是冷的；缓存热了以后是 163 s，差的是编内核的时间），服务留在后台。输出（实测）：

```
服务在后台加载（日志: /tmp/qwen4_server.log），等它就绪，最长 3600 秒……
  已等 1 分钟: 
  已等 2 分钟: Multi-thread loading shards:   3% Completed | 1/33 [00:01<00:32,  1.01s/it] …
  已等 3 分钟: [2026-12-10 13:13:46 TP2] Triton kernel 'triton_poi_fused__to_copy_add_cat_mul_neg_slice_unsqueeze_0' took 1.07 s to compile after serving started. Se
服务起来了: http://<服务器地址>:30400   （模型名填请求里的 model 字段不校验，随便写，比如 qwen4）
start rc=0
start 用时 233 s
status:
健康检查: 正常（端口 30400）
  PATCHED     kernels/ops/elementwise/fast_topk.py                            已打补丁
  PATCHED     kernels/ops/quantization/fp4_fake_quant.py                      已打补丁
  PATCHED     srt/configs/qwen4_exp.py                                        已打补丁
  …（中间 37 行略）
40/40 已打补丁；sglang：/usr/local/lib/python3.10/dist-packages/sglang（version 0.5.18）
 (ms/step) bs1=12.9 bs2=16.3 bs4=15.5 bs6=17.9 bs8=19.3 bs12=22.7 bs16=25.2; slow []; replay on larger graph none   ← 解码图每步耗时（ms），slow = 慢的那张，-> = 改到哪张图上
就绪以后现编的 Triton 内核: 0 次（TP0 上数；0 最好，见 README 第 3 步编译缓存）
```

上面是容器里第一次起服务（编译缓存是冷的）。同一个容器紧接着再 `bash scripts/server.sh start` 一次、再跑一遍第 8 步的验收和取消请求自检、第 7 步的接口 16 条以后，`bash scripts/server.sh status` 的输出：

```
服务在后台加载（日志: /tmp/qwen4_server.log），等它就绪，最长 3600 秒……
  已等 2 分钟: Multi-thread loading shards:   3% Completed | 1/33 [00:01<00:33,  1.05s/it] …
服务起来了: http://<服务器地址>:30400   （模型名填请求里的 model 字段不校验，随便写，比如 qwen4）
start 用时 163 s
健康检查: 正常（端口 30400）
40/40 已打补丁；sglang：/usr/local/lib/python3.10/dist-packages/sglang（version 0.5.18）
 (ms/step) bs1=12.8 bs2=16.1 bs4=15.5 bs6=17.9 bs8=19.5 bs12=22.6 bs16=25.3; slow []; replay on larger graph none   ← 解码图每步耗时（ms），slow = 慢的那张，-> = 改到哪张图上
就绪以后现编的 Triton 内核: 0 次（TP0 上数；0 最好，见 README 第 3 步编译缓存）

# 跑完验收、取消请求自检、接口 16 条以后再执行一次 status：
健康检查: 正常（端口 30400）
40/40 已打补丁；sglang：/usr/local/lib/python3.10/dist-packages/sglang（version 0.5.18）
 (ms/step) bs1=12.8 bs2=16.1 bs4=15.5 bs6=17.9 bs8=19.5 bs12=22.6 bs16=25.3; slow []; replay on larger graph none   ← 解码图每步耗时（ms），slow = 慢的那张，-> = 改到哪张图上
就绪以后现编的 Triton 内核: 0 次（TP0 上数；0 最好，见 README 第 3 步编译缓存）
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
解码图的批大小: 1 2 4 6 8 12 16
K/V 池: K、V 都按 token 存（SGLANG_USE_HND_KVCACHE=1）
GDN 卷积: 镜像自带的厂商内核（SGLANG_USE_CAUSAL_CONV1D=1）
HIP_GRAPH_ACCUMULATE_DISPATCH=1 HIP_GRAPH_USE_CMD_CACHE=0 SGLANG_MOE_CONFIG_DIR=/mydata/qwen4-port/dcu/moe_configs SGLANG_USE_CAUSAL_CONV1D=1 SGLANG_USE_HND_KVCACHE=1 python3 -m sglang.launch_server \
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
    --enable-cache-report \
    --decode-log-interval 40 \
    --trust-remote-code \
    --cuda-graph-bs-decode 1 2 4 6 8 12 16
```

几个关键参数：

| 参数 | 为什么 |
|---|---|
| `--tp 4` | 权重切片到 4 张卡 |
| `--context-length 262144` | 上下文 256k。KV 池约 79 万 token：4 条 64k 输入占 33%，8 条占 66%；满长输入同时只放得下 3 条，第 4 条排队 |
| `--mem-fraction-static 0.72` | 建完 KV 池和解码图每卡还剩约 19 GB |
| `--max-running-requests 16` | 同时在跑的请求上限 |
| `--cuda-graph-bs-decode 1 2 4 6 8 12 16` | 解码图抓哪几个批大小。`6` 平时用不到，是故意加的：这张卡的镜像上每次启动总有一张解码图慢一倍，抓图时**第 4 张抓的那张**总是它（机制没查到，是二十来次启动的经验规律），让它落在 bs6 上，再由包里的改道（第 10 节）把垫到它上面的批次改到 bs8 的图上 |
| `--reasoning-parser qwen4`、`--tool-call-parser qwen4` | 思考内容进 `reasoning_content`，工具调用解析成结构化 |
| `--page-size 64`、`--mamba-radix-cache-strategy extra_buffer` | 前缀缓存；GDN 层的状态用额外 buffer 存（Qwen3.8 同款） |
| `--disable-custom-all-reduce` | 不关的话，解码图 capture 阶段在 aiter 的 all-reduce 里 SIGSEGV（本镜像实测） |
| `--trust-remote-code` | 分词器是自定义代码 |
| `--enable-cache-report` | `usage` 里带前缀缓存命中的 token 数（`prompt_tokens_details.cached_tokens`；`/v1/messages` 里是 `cache_read_input_tokens`） |
| `--decode-log-interval 40` | 解码日志多少步打一行（sglang 的默认值）。长期开着嫌密可以调到 200：`EXTRA_ARGS='--decode-log-interval 200' bash scripts/server.sh restart` |
| 环境变量 `SGLANG_USE_HND_KVCACHE=1` | 启动脚本默认设（`Q4_HND_KV=1`）：K/V 池按 token 连续存，解码时取选中的 K/V 快一点（64k 上下文档快 0.3%~2%，输出逐位相同） |
| 环境变量 `SGLANG_USE_CAUSAL_CONV1D=1` | 启动脚本默认设（`Q4_HCU_CONV1D=1`）：GDN 的因果卷积走镜像自带的厂商内核，比 sglang 自己的 Triton 内核快（几万 token 的输入快 3%~4%） |

不带 `--language-model-only`，也就是**多模态**：图片能用（只起语言模型每卡也只省 0.2 GB，不划算）。
可调的环境变量（`CONTEXT_LENGTH=32768 bash scripts/server.sh start` 这样传）和完整参数表见 `qwen4-port/README.md` 的"启动"。

常用：

```bash
bash scripts/server.sh status     # 健康检查 + 补丁状态 + 解码图每步耗时（慢图，见"测速"）+ 就绪以后现编的内核数
bash scripts/server.sh log        # 跟着看服务日志（Ctrl-C 只是退出 tail）
bash scripts/server.sh stop       # 停服务：逐个进程核对命令行以后再杀
bash scripts/server.sh restart    # 重起。注意：重启后速度会变，见"测速"；想换启动参数也走它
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
  "id": "2eb9578dc33c47a18601a5c8feda3736",
  "object": "chat.completion",
  "created": 1796836023,
  "model": "qwen4",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "## 答案：9.9 更大\n\n**比较方法：从高位到低位逐位比较**\n\n| | 个位 | 十分位 | 百分位 |\n|---|---|---|---|\n| 9.11 | 9 | 1 | 1 |\n| 9.9 | 9 | **9** | 0 |\n\n- 个位都是 9，相同，继续比下一位\n- 十分位：9.9 是 **9**，9.11 是 **1**，因为 9 > 1\n\n所以 **9.9 > 9.11**，两者相差 9.90 − 9.11 = **0.79**\n\n**常见误区**\n\n很多人会因为看到 \"11 > 9\" 就误以为 9.11 > 9.9。这是因为混淆了小数和版本号（比如软件版本 v9.11 确实比 v9.9 新），但作为**数值**比较时，小数位数多不代表数值大。\n\n**另一个直观理解**\n\n把小数补齐成相同位数：\n- 9.9 = 9.90（表示 990 个百分之一）\n- 9.11 = 9.11（表示 911 个百分之一）\n\n990 > 911，所以 9.9 更大。",
        "reasoning_content": "The user asks in Chinese: \"Which is bigger, 9.11 or 9.9?\" Answer: 9.9 is bigger, because 9.9 = 9.90 > 9.11.\n\nLet me explain clearly with comparison: compare decimal parts: 0.9 vs 0.11. 0.9 = 0.90, which is 90 hundredths; 0.11 is 11 hundredths. So 9.9 > 9.11.\n\nCommon misconception: thinking 9.11 > 9.9 because 11 > 9 (like version numbers). Explain that decimals compare digit by digit after decimal point.\n\nProvide answer.",
        "tool_calls": null
      },
      "logprobs": null,
      "finish_reason": "stop",
      "matched_stop": 248046
    }
  ],
  "usage": {
    "prompt_tokens": 36,
    "total_tokens": 506,
    "completion_tokens": 470,
    "prompt_tokens_details": null,
    "reasoning_tokens": 158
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
  "id": "f6537430a2914aa98218bc9a7603d8a4",
  "object": "chat.completion",
  "created": 1796836025,
  "model": "qwen4",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "海光 DCU（Deep Computing Unit，深度计算处理器）是海光信息技术股份有限公司研发的一种通用GPU（GPGPU）芯片，主要面向人工智能计算、大数据处理和科学计算等高性能计算场景，采用\"类CUDA\"的编程生态，兼容国际主流商业计算和人工智能软件，旨在为国内数据中心和智算中心提供自主可控的异构计算加速方案。其产品定位类似于AMD的Instinct系列GPU加速卡（海光技术的早期来源与AMD有技术合作背景）。",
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
    "total_tokens": 134,
    "completion_tokens": 103,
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
data: {"id":"2189954cd32e4fcb976339a71192722c","object":"chat.completion.chunk","created":1796836025,"model":"qwen4","choices":[{"index":0,"delta":{"reasoning_content":null,"role":"assistant","content":""},"logprobs":null,"finish_reason":null,"matched_stop":null}]}

data: {"id":"2189954cd32e4fcb976339a71192722c","object":"chat.completion.chunk","created":1796836025,"model":"qwen4","choices":[{"index":0,"delta":{"reasoning_content":null,"content":"1"},"logprobs":null,"finish_reason":null,"matched_stop":null}]}

…（中间省略。一个 token 一片：数字和数字之间的换行各一片，数字 2~9 各一片；10 是两个 token，所以是两片）…

data: {"id":"2189954cd32e4fcb976339a71192722c","object":"chat.completion.chunk","created":1796836025,"model":"qwen4","choices":[{"index":0,"delta":{"reasoning_content":null,"content":"1"},"logprobs":null,"finish_reason":null,"matched_stop":null}]}

data: {"id":"2189954cd32e4fcb976339a71192722c","object":"chat.completion.chunk","created":1796836025,"model":"qwen4","choices":[{"index":0,"delta":{"reasoning_content":null,"content":"0"},"logprobs":null,"finish_reason":null,"matched_stop":null}]}

data: {"id":"2189954cd32e4fcb976339a71192722c","object":"chat.completion.chunk","created":1796836025,"model":"qwen4","choices":[{"index":0,"delta":{"reasoning_content":null},"logprobs":null,"finish_reason":"stop","matched_stop":248046}]}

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
  "id": "a926389df12749b098d68b2282d670c3",
  "object": "chat.completion",
  "created": 1796836026,
  "model": "qwen4",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "这张图左半部分是**红色**,右半部分是**蓝色**。",
        "reasoning_content": "用户询问图片左右两半的颜色。我需要观察图像:左半部分是红色,右半部分是蓝色。这是一个简单的颜色识别问题,无需复杂推理。直接回答即可,语言用中文。",
        "tool_calls": null
      },
      "logprobs": null,
      "finish_reason": "stop",
      "matched_stop": 248046
    }
  ],
  "usage": {
    "prompt_tokens": 97,
    "total_tokens": 153,
    "completion_tokens": 56,
    "prompt_tokens_details": {
      "cached_tokens": 0,
      "image_tokens": 64
    },
    "reasoning_tokens": 41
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
  "id": "480fe5f3df384f0f9786d072443ce715",
  "object": "chat.completion",
  "created": 1796836027,
  "model": "qwen4",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "",
        "reasoning_content": "The user is asking about the weather in Beijing. I should call the get_weather function with the city \"北京\".",
        "tool_calls": [
          {
            "id": "call_063843f3be7644118c7fb17c",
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
    "total_tokens": 231,
    "completion_tokens": 50,
    "prompt_tokens_details": null,
    "reasoning_tokens": 24
  },
  "metadata": {
    "weight_version": "default"
  }
}
```

### 7.6 Anthropic 风格的 `/v1/messages`

镜像自带这个入口，打补丁以后思考内容是独立的 `thinking` 块，图片用 `image` 块。下面这条开了思考、带一张图：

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
  "id": "msg_e3a6012773bf4163ba01576a527d9931",
  "type": "message",
  "role": "assistant",
  "content": [
    {
      "type": "thinking",
      "thinking": "用户询问图片左右两半的颜色。我需要观察图像：左半部分是红色，右半部分是蓝色。这是一个简单的颜色识别问题，不需要复杂推理。直接回答即可，语言用中文。"
    },
    {
      "type": "text",
      "text": "这张图左半部分是**红色**，右半部分是**蓝色**。"
    }
  ],
  "model": "qwen4",
  "stop_reason": "end_turn",
  "usage": {
    "input_tokens": 33,
    "output_tokens": 57,
    "cache_read_input_tokens": 64
  }
}
```

真实的 agent 客户端发过来的请求比这复杂。镜像原版有四处对不上，都是接到真实客户端的流量以后才发现的，移植包里改掉了（第 23 条）：

| 镜像原版 | 现在 |
|---|---|
| `thinking: {type: adaptive, display: updates}` → 400（`display` 只收 `summarized` / `omitted`；有的客户端固定发前一种） | `thinking`、`output_config` 里不认识的值丢掉、记一条日志，请求照常。`thinking.type` 不在 `enabled` / `disabled` / `adaptive` 里的仍然 400 |
| 工具结果里带 `tool_reference` 项 → 500（对话模板不认这个类型） | 转成一行文字 `[tool: 名字]` |
| 正文里字面量写了 `<|image_pad|>` / `<|video_pad|>`：带图片时 400（多出一个占位符），不带图片时被当成图片占位符悄悄丢掉，模型看到的正文缺一截 | 当成普通文字 |
| 流式的最后一个 `message_delta` 里 `usage` 只有 `output_tokens`，输入和缓存命中只在 `message_start` 里 | 三个都带（`message_start` 里照原样保留；按用量做统计的网关通常只读 `message_delta`） |

照着真实请求里出现过的字段形状发 16 条，逐项看结果：

```bash
docker exec qwen4-port python3 /mydata/qwen4-port/dcu/check_messages_api.py 30400 qwen4
```

```
a adaptive+updates+effort medium（最常见）          HTTP 200  0.27s  ev={"message_start": 1, "content_block_start": 2, "content_block_delta": 2, "content_block_stop": 2, "message_delta": 1, "message_stop": 1} text='2' think=1字 usage={"input_tokens": 32, "output_tokens": 4} err=None
b adaptive（无 display）                          HTTP 200  0.54s  ev={"message_start": 1, "content_block_start": 2, "content_block_delta": 23, "content_block_stop": 2, "message_delta": 1, "message_stop": 1} text='2' think=69字 usage={"input_tokens": 32, "output_tokens": 25} err=None
c disabled                                     HTTP 200  0.22s  ev={"message_start": 1, "content_block_start": 1, "content_block_delta": 1, "content_block_stop": 1, "message_delta": 1, "message_stop": 1} text='2' think=0字 usage={"input_tokens": 33, "output_tokens": 2} err=None
d disabled + effort medium                     HTTP 200  0.22s  ev={"message_start": 1, "content_block_start": 1, "content_block_delta": 1, "content_block_stop": 1, "message_delta": 1, "message_stop": 1} text='2' think=0字 usage={"input_tokens": 33, "output_tokens": 2} err=None
e adaptive+updates+effort high                 HTTP 200  0.54s  ev={"message_start": 1, "content_block_start": 2, "content_block_delta": 23, "content_block_stop": 2, "message_delta": 1, "message_stop": 1} text='2' think=67字 usage={"input_tokens": 32, "output_tokens": 25} err=None
f a + format json_schema                       HTTP 200  0.52s  ev={"message_start": 1, "content_block_start": 2, "content_block_delta": 22, "content_block_stop": 2, "message_delta": 1, "message_stop": 1} text='2' think=68字 usage={"input_tokens": 32, "output_tokens": 24} err=None
g a + context_management                       HTTP 200  0.52s  ev={"message_start": 1, "content_block_start": 2, "content_block_delta": 22, "content_block_stop": 2, "message_delta": 1, "message_stop": 1} text='2' think=74字 usage={"input_tokens": 32, "output_tokens": 24} err=None
h a + tools + system 列表 + tool_choice auto     HTTP 200  0.57s  ev={"message_start": 1, "content_block_start": 1, "content_block_delta": 1, "content_block_stop": 1, "message_delta": 1, "message_stop": 1} text='' think=0字 usage={"input_tokens": 184, "output_tokens": 27} err=None
i a + 非流式                                      HTTP 200  0.60s  {"id":"msg_7c114c717a704c9a8834452855265c39","type":"message","role":"assistant","content":[{"type":"thinking","thinking":"The user asks: \"1+1 等于几，只回答数字\" — answer just a number.\n\nAnswer: 2"},{"type":"text","text":"2"}],"model":"qwen4","stop_reason":"end_turn","usage":{"input_tokens":32,"output_tokens":30}}
j a + top_k / top_p / stop_sequences           HTTP 200  0.54s  ev={"message_start": 1, "content_block_start": 2, "content_block_delta": 23, "content_block_stop": 2, "message_delta": 1, "message_stop": 1} text='2' think=71字 usage={"input_tokens": 32, "output_tokens": 25} err=None
k a + 多轮（带 thinking 历史 + tool_use/tool_result） HTTP 200  1.11s  ev={"message_start": 1, "content_block_start": 2, "content_block_delta": 65, "content_block_stop": 2, "message_delta": 1, "message_stop": 1} text='北京今天晴，气温 5℃。天气晴朗但气温较低，出门注意保暖。' think=172字 usage={"input_tokens": 72, "output_tokens": 67} err=None
l a + tool_result is_error + tool_reference    HTTP 200  1.82s  ev={"message_start": 1, "content_block_start": 1, "content_block_delta": 120, "content_block_stop": 1, "message_delta": 1, "message_stop": 1} text='' think=500字 usage={"input_tokens": 71, "output_tokens": 120} err=None
m a + 裸 <|image_pad|>                          HTTP 200  0.85s  ev={"message_start": 1, "content_block_start": 1, "content_block_delta": 48, "content_block_stop": 1, "message_delta": 1, "message_stop": 1} text='' think=183字 usage={"input_tokens": 30, "output_tokens": 48} err=None
n a + 空文本块 / 纯 system                          HTTP 200  5.79s  ev={"message_start": 1, "content_block_start": 2, "content_block_delta": 45, "content_block_stop": 2, "message_delta": 1, "message_stop": 1} text='你好!👋 有什么我可以帮你的吗?\n\n无论是写作、翻译、编程、解答问题，' think=103字 usage={"input_tokens": 23, "output_tokens": 48} err=None
o enabled + budget 16000                       HTTP 200  0.59s  ev={"message_start": 1, "content_block_start": 2, "content_block_delta": 27, "content_block_stop": 2, "message_delta": 1, "message_stop": 1} text='2' think=66字 usage={"input_tokens": 32, "output_tokens": 29} err=None
p 无 thinking 无 output_config                   HTTP 200  0.53s  ev={"message_start": 1, "content_block_start": 2, "content_block_delta": 23, "content_block_stop": 2, "message_delta": 1, "message_stop": 1} text='2' think=78字 usage={"input_tokens": 32, "output_tokens": 25} err=None
ALLDONE
16/16 HTTP 200，流式的 message_delta 里 usage 都带输入和输出
```

16 条都是 HTTP 200，最后一行是 `16/16 HTTP 200，…`；有不对的会列在 `没过的 N 条：` 下面，退出码 1。流式那几条顺带核对了事件顺序、`stop_reason`、工具调用的事件和 `message_delta` 里的 `usage`。

## 8. 验收：确认"补丁生效、输出没坏"

```bash
docker exec -e HIP_VISIBLE_DEVICES=0,1,2,3 qwen4-port python3 /mydata/qwen4-port/dcu/validate_qwen4.py
```

不是跑分，是 13 项功能检查：解析器登记、普通 / 流式对话里 `<think>` `<tool_call>` 不漏、开关思考、工具调用（非流式 / 流式）、
贪心两次一样、20 道三位数乘法、长文本找针（8192 / 32768 两档 × 3 个深度）、4 并发。实测：

```
  ✓ 解析器登记为 qwen4           reasoning=qwen4 tool_call=qwen4，context_length=262144  (0.0s)
  ✓ /v1/models 有模型         模型 /mydata/models/Qwen4-35B-A3B  (0.0s)
  ✓ 普通对话                   112 字，8.9s  (8.9s)
  ✓ 流式对话                   首 token 0.21s，共 0.9s  (0.9s)
  ✓ 开思考                    思考 146 字，答: '9.9'  (1.5s)
  ✓ 关思考                    答: '9.9'  (0.3s)
  ✓ 工具调用（非流式）              get_weather({"city": "杭州"})  (0.6s)
  ✓ 工具调用（开思考）              get_weather({"city": "杭州"})，思考 80 字  (0.8s)
  ✓ 工具调用（流式）               get_weather({"city": "杭州"})，首片 0.00s  (1.1s)
  ✓ temperature=0 可复现      两遍一致，35 字  (2.2s)
  ✓ 算术正确率                  20/20 对（100%）；关思考 9/20（只记录，不判）  (14.2s)
  ✓ 长文本找针                  8192: 实测 7382 prompt token✓@10% 20s，✓@50% 1s，✓@90% 13s，找对 3/3；32768: 实测 29306 prompt token✓@10% 6s，✓@50% 3s，✓@90% 3s，找对 3/3  (45.3s)
  ✓ 并发                     4 个并发都成功，最慢 0.3s，合计 0.3s  (0.3s)
  – 没带 --speed：跳过了速度粗测
```

`--quick` 跳过长文本和并发那几项。退出码 0 = 该过的都过了。

另有一个单独验的——**请求被取消的三条路径**。镜像里这三条都有问题，都是服务接到真实客户端的流量以后才暴露的：排队中被取消、分块 prefill 中途被取消，这两条在调度进程里
一个缺函数、一个调用了不存在的属性，一走就是 4 个调度进程全死；流式请求被客户端断开那条，取消被吞掉，没人要的请求照常解码到 `max_tokens`
（实测 8 条收到第一个 token 就断开的请求，16 秒后都还在跑）。移植包里都改了，这个脚本把三条路径各走一遍，**每条都要在日志里看到它真的走到了**：

```bash
python3 qwen4-port/dcu/abort_check.py 30400
```

在宿主机跑（它要用 `docker exec` 看容器里的日志和进程；换了容器名加 `Q4_CONTAINER=<名字>`）。

```
日志: /tmp/qwen4_server.log（容器里）
长提示 40000 个 token；调度进程 361799 361800 361801 361802；运行位 16
  ok   1) 长请求的分块 prefill 开跑了
  ok   1) 断开以后这条请求停了（日志里带它 rid 的输出事件不超过 4 行；不停的话每步一行）
  ok   1) 断开以后 10 秒内日志里没有 Traceback / NameError / AttributeError
  ok   1) 调度进程还是原来那 4 个
  ok   2a) /generate 流式 16 条占位请求同时在跑
  ok   2a) /generate 流式 断开以后日志里有 'abort of a queued request'（排队中取消这条路真的走到了）
  ok   2a) /generate 流式 占位请求都正常跑完
  ok   2a) /generate 流式 没有 Traceback / NameError / AttributeError
  ok   2a) /generate 流式 调度进程还是原来那 4 个
  ok   2b) /generate 非流式 16 条占位请求同时在跑
  ok   2b) /generate 非流式 断开以后日志里有 'abort of a queued request'（排队中取消这条路真的走到了）
  ok   2b) /generate 非流式 占位请求都正常跑完
  ok   2b) /generate 非流式 没有 Traceback / NameError / AttributeError
  ok   2b) /generate 非流式 调度进程还是原来那 4 个
  ok   2c) /v1/messages 16 条占位请求同时在跑
  ok   2c) /v1/messages 断开以后日志里有 'abort of a queued request'（排队中取消这条路真的走到了）
  ok   2c) /v1/messages 占位请求都正常跑完
  ok   2c) /v1/messages 没有 Traceback / NameError / AttributeError
  ok   2c) /v1/messages 调度进程还是原来那 4 个
  ok   2d) /v1/chat/completions 16 条占位请求同时在跑
  ok   2d) /v1/chat/completions 断开以后日志里有 'abort of a queued request'（排队中取消这条路真的走到了）
  ok   2d) /v1/chat/completions 占位请求都正常跑完
  ok   2d) /v1/chat/completions 没有 Traceback / NameError / AttributeError
  ok   2d) /v1/chat/completions 调度进程还是原来那 4 个
  ok   3) 取消之后下一条 /v1/chat/completions 正常（回答里有 81）
  ok   3) 取消之后下一条 /v1/messages 正常（回答里有 64）
  ok   4) 在跑的流式请求断开以后停了（收到过输出；断开以后日志里带它 rid 的输出事件不超过 4 行）
  ok   4) 没有 Traceback
  ok   3) 整份日志里没有 Scheduler hit an exception
  ok   3) 调度进程自始至终是同一批
结果： 全部通过
```

末尾是 `结果： 全部通过`。它自己故意断开几条请求、还会把运行位占满约一分钟，跑的时候别同时跑别的基准。

## 9. 测速

三个脚本都只用标准库，在宿主机上跑（`--network host`，直接连 30400）。**测速的规矩**先说三条，不然数会看错：

1. **每次重启后先把要引用的并发各测一遍纯解码，慢的重启。** 这张卡的镜像上启动时常常有一张解码图慢一倍（原因没查到）。
   包里做了两件事对付它（第 21 条）：抓图列表里故意多抓一个 bs6 让慢的落在它上面，启动时再逐张计时，把垫到慢图上的批次改到更大的图上。
   所以正常情况下 1 / 2 / 4 / 8 / 12 / 16 这六档都是快的；`bash scripts/server.sh status` 里那行"解码图每步耗时"如果是
   `slow [6]`、并且有 `bs6->bs8`，是正常的（慢的那张已经绕开了）；`slow []` 是这次启动没有慢图，更好——下面第 6 节录的那一次（上一版，比这一版少第 26 条）就是 `slow []`。
   如果慢的恰好是最大的那张图（bs16），没法改道，那一档并发只有一半速度——重启一次再测。
这是启动之间的事，不是请求之间的事：同一次启动里是稳定的。
2. **输出 tok/s 不能跨并发直接比**，输入不同、批大小不同。
3. 档和档之间要歇一会儿，排队的请求会影响下一档（脚本里已经歇了）。

### 9.1 短输入纯解码

```bash
python3 benchmarks/decspeed.py                      # c = 1 2 4 8 12 16，每条 256 token
```

```
rep0: 1 条 x 256 tok, 墙钟 3.63s, 输出 tok/s(合计) 70.6, 每条 70.6
rep1: 1 条 x 256 tok, 墙钟 3.64s, 输出 tok/s(合计) 70.4, 每条 70.4
rep2: 1 条 x 256 tok, 墙钟 3.63s, 输出 tok/s(合计) 70.6, 每条 70.6
BEST c1: 70.6 tok/s
rep0: 2 条 x 256 tok, 墙钟 9.20s, 输出 tok/s(合计) 55.6, 每条 27.8
rep1: 2 条 x 256 tok, 墙钟 4.65s, 输出 tok/s(合计) 110.1, 每条 55.1
rep2: 2 条 x 256 tok, 墙钟 4.61s, 输出 tok/s(合计) 111.0, 每条 55.5
BEST c2: 111.0 tok/s
rep0: 4 条 x 256 tok, 墙钟 4.73s, 输出 tok/s(合计) 216.4, 每条 54.1
rep1: 4 条 x 256 tok, 墙钟 4.78s, 输出 tok/s(合计) 214.2, 每条 53.6
rep2: 4 条 x 256 tok, 墙钟 4.74s, 输出 tok/s(合计) 216.1, 每条 54.0
BEST c4: 216.4 tok/s
rep0: 8 条 x 256 tok, 墙钟 7.83s, 输出 tok/s(合计) 261.5, 每条 32.7
rep1: 8 条 x 256 tok, 墙钟 6.08s, 输出 tok/s(合计) 336.9, 每条 42.1
rep2: 8 条 x 256 tok, 墙钟 6.06s, 输出 tok/s(合计) 338.1, 每条 42.3
BEST c8: 338.1 tok/s
rep0: 12 条 x 256 tok, 墙钟 9.39s, 输出 tok/s(合计) 327.1, 每条 27.3
rep1: 12 条 x 256 tok, 墙钟 8.04s, 输出 tok/s(合计) 382.0, 每条 31.8
rep2: 12 条 x 256 tok, 墙钟 7.29s, 输出 tok/s(合计) 421.5, 每条 35.1
BEST c12: 421.5 tok/s
rep0: 16 条 x 256 tok, 墙钟 8.36s, 输出 tok/s(合计) 489.7, 每条 30.6
rep1: 16 条 x 256 tok, 墙钟 8.11s, 输出 tok/s(合计) 505.0, 每条 31.6
rep2: 16 条 x 256 tok, 墙钟 8.18s, 输出 tok/s(合计) 500.8, 每条 31.3
BEST c16: 505.0 tok/s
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
  req0 prompt=64908 out=512  TTFT=7.31s  输出tok/s=71.83 (首字后)  时延=14.44s  回答开头: '# 数据分析报告\n\n我已仔细阅读全部 **1113 条记录**。以下是对数据的系'（应为 817269 和 535998）
  汇总: TTFT 中位 7.31s (min 7.31 / max 7.31)  全部完成用了 14.4s  合计输出 tok/s 35.5  单条输出 tok/s 中位 71.83  时延中位 14.44s  最长 14.44s
c=4  提示约 65000 token  输出上限 512  （第 1 遍）
  req0 prompt=64908 out=512  TTFT=8.19s  输出tok/s=16.48 (首字后)  时延=39.27s  回答开头: '# 数据分析结果\n\n我对这1113条记录进行了统计分析，以下是各维度的汇总：\n\n'（应为 817269 和 535998）
  req1 prompt=64909 out=512  TTFT=15.48s  输出tok/s=21.52 (首字后)  时延=39.27s  回答开头: "I've read through all 1,115 entries. How"（应为 593297 和 193852）
  req2 prompt=64909 out=512  TTFT=22.76s  输出tok/s=31.02 (首字后)  时延=39.26s  回答开头: 'I need to analyze this dataset of 1112 r'（应为 681242 和 561331）
  req3 prompt=64925 out=512  TTFT=29.00s  输出tok/s=49.91 (首字后)  时延=39.26s  回答开头: '我已经阅读了您提供的 **1114 条记录**。每条记录包含以下字段：\n\n| 字'（应为 137884 和 287055）
  汇总: TTFT 中位 22.76s (min 8.19 / max 29.00)  全部完成用了 39.3s  合计输出 tok/s 52.2  单条输出 tok/s 中位 31.02  时延中位 39.27s  最长 39.27s
c=8  提示约 65000 token  输出上限 512  （第 1 遍）
  req0 prompt=64908 out=512  TTFT=8.20s  输出tok/s=8.00 (首字后)  时延=72.18s  回答开头: "I've reviewed all 1113 records. Since yo"（应为 817269 和 535998）
  req1 prompt=64909 out=512  TTFT=22.78s  输出tok/s=10.36 (首字后)  时延=72.18s  回答开头: '# 数据分析概览\n\n您好！这是一份包含 **1115 条记录**的数据集，每条记'（应为 593297 和 193852）
  req2 prompt=64909 out=512  TTFT=15.48s  输出tok/s=9.03 (首字后)  时延=72.18s  回答开头: '# 数据统计分析\n\n我统计了所有 **1112 条**记录，按状态分类汇总如下：'（应为 681242 和 561331）
  req3 prompt=64925 out=512  TTFT=30.07s  输出tok/s=12.16 (首字后)  时延=72.18s  回答开头: "I've analyzed all 1,114 entries. Here is"（应为 137884 和 287055）
  req4 prompt=64907 out=512  TTFT=44.69s  输出tok/s=18.63 (首字后)  时延=72.17s  回答开头: '我来分析这个数据集中的关键模式和统计信息。\n\n首先，让我统计各状态的数量：\n\n#'（应为 220094 和 902375）
  req5 prompt=64886 out=512  TTFT=37.37s  输出tok/s=14.71 (首字后)  时延=72.17s  回答开头: '# 数据统计汇总\n\n## 一、按状态分布统计\n\n| 状态 | 数量 | 占比 |'（应为 226896 和 440612）
  req6 prompt=64922 out=512  TTFT=52.01s  输出tok/s=25.39 (首字后)  时延=72.17s  回答开头: '# 数据分析报告\n\n我从这1118条记录中完成了以下维度的统计分析：\n\n---\n'（应为 268953 和 280273）
  req7 prompt=64932 out=512  TTFT=58.03s  输出tok/s=36.22 (首字后)  时延=72.17s  回答开头: '# 数据分析摘要\n\n由于您未提出具体问题，我对这 **1116 条记录** 进行'（应为 374827 和 545937）
  汇总: TTFT 中位 37.37s (min 8.20 / max 58.03)  全部完成用了 72.2s  合计输出 tok/s 56.7  单条输出 tok/s 中位 14.71  时延中位 72.18s  最长 72.18s
第 1 条提示 62930 token（目标 63000）。逐条数 token、准备提示要一两分钟……
提示都准备好了（最长 62955 token）。先发一条长请求预热……
c=4  提示约 63000 token  输出上限 2048  （第 1 遍）
  req0 prompt=62903 out=2048  TTFT=15.40s  输出tok/s=37.88 (首字后)  时延=69.46s  回答开头: '# 数据分析报告\n\n我已仔细审查了全部 **1081 条**记录。以下是按状态分'（应为 459954 和 703366）
  req1 prompt=62928 out=2048  TTFT=8.13s  输出tok/s=33.39 (首字后)  时延=69.46s  回答开头: 'I have received the dataset containing 1'（应为 399865 和 260235）
  req2 prompt=62910 out=2048  TTFT=22.72s  输出tok/s=43.82 (首字后)  时延=69.46s  回答开头: "I've reviewed all 1,083 records you prov"（应为 938504 和 123345）
  req3 prompt=62928 out=2048  TTFT=28.07s  输出tok/s=49.49 (首字后)  时延=69.46s  回答开头: '# 数据分析报告\n\n我从这 1081 条记录中提取了关键信息，以下是按**状态*'（应为 896960 和 608455）
  汇总: TTFT 中位 22.72s (min 8.13 / max 28.07)  全部完成用了 69.5s  合计输出 tok/s 117.9  单条输出 tok/s 中位 43.82  时延中位 69.46s  最长 69.46s
c=8  提示约 63000 token  输出上限 2048  （第 1 遍）
  req0 prompt=62903 out=2048  TTFT=29.17s  输出tok/s=23.99 (首字后)  时延=114.54s  回答开头: '# 数据统计结果\n\n| 状态 | 数量 |\n|------|------|\n| '（应为 459954 和 703366）
  req1 prompt=62928 out=2048  TTFT=15.47s  输出tok/s=20.67 (首字后)  时延=114.54s  回答开头: '# 数据分析报告\n\n## 一、总体概况\n\n共 **1079** 条记录，涵盖分布'（应为 399865 和 260235）
  req2 prompt=62910 out=2048  TTFT=8.19s  输出tok/s=19.26 (首字后)  时延=114.54s  回答开头: '根据您提供的1083条记录数据，我进行了全面的统计和分析。以下是详细的分析报告。'（应为 938504 和 123345）
  req3 prompt=62928 out=2048  TTFT=22.76s  输出tok/s=22.32 (首字后)  时延=114.54s  回答开头: '# 数据分析报告（1081 条记录）\n\n## 总览\n\n| 指标 | 值 |\n|-'（应为 896960 和 608455）
  req4 prompt=62897 out=2048  TTFT=36.41s  输出tok/s=26.21 (首字后)  时延=114.53s  回答开头: "I've analyzed all 1,083 entries. Here is"（应为 631274 和 106587）
  req5 prompt=62891 out=2048  TTFT=43.71s  输出tok/s=28.92 (首字后)  时延=114.53s  回答开头: '# 数据统计分析结果\n\n## 按状态分类统计\n\n| 状态 | 数量 |\n|---'（应为 641357 和 652563）
  req6 prompt=62911 out=2048  TTFT=50.10s  输出tok/s=31.78 (首字后)  时延=114.53s  回答开头: '# 数据处理结果\n\n## 总览统计\n\n共 **1082 条**记录。\n\n---\n'（应为 304422 和 752024）
  req7 prompt=62915 out=2048  TTFT=56.11s  输出tok/s=35.06 (首字后)  时延=114.53s  回答开头: 'I have read and understood the list of 1'（应为 891103 和 360234）
  汇总: TTFT 中位 36.41s (min 8.19 / max 56.11)  全部完成用了 114.5s  合计输出 tok/s 143.0  单条输出 tok/s 中位 26.21  时延中位 114.54s  最长 114.54s
```

怎么看：服务是**串行 prefill** 的，一条 65k 的输入要约 7.31 s，所以第 k 条请求的 TTFT ≈ k × 这个数；
4 并发"全部完成"的时间差不多就是 4 条的 prefill 加上解码。真实使用里多轮对话只有新增的部分要算（前缀缓存命中），比这个快得多。
每一行里 `输出tok/s` 是这一条在首字之后的速率；「合计输出 tok/s」是总输出 token ÷ 墙钟。
prefill 侧做了四项优化（hyper-connection 按行分片、GDN 的因果卷积换镜像自带的厂商内核、PLE 短卷积的 prefill 内核、稀疏注意力的 prefill 内核，见第 10 节）。四项之前、同样这两条命令的数是：4 并发 × 512 输出 52.4 s（TTFT 中位 32.5 s）、8 并发 98.7 s；只开第一项时是 47.5 s（TTFT 中位 28.55 s）、88.7 s（中位 46.82 s）；上一版交付目录（比这一版少最后一项，另一次启动）用同样两条命令录的是 45.2 s（TTFT 中位 26.94 s）、84.5 s（中位 44.01 s）；加上最后一项以后另一次启动录的是 39.9 s（22.75 s）、74.1 s（37.40 s），和这次的 39.3 s（22.76 s）、72.2 s（37.37 s） 差不多。想自己对照就 `EXTRA_DOCKER_ARGS='-e SGLANG_HC_ROW_SHARD=0 -e SGLANG_USE_CAUSAL_CONV1D=0 -e SGLANG_HC_PLE_CONV=0 -e SGLANG_HC_SPARSE_PREFILL=0' bash scripts/server.sh restart` 再跑一遍。
**prefill 的时间跟提示内容有关**。这里的提示是随机编号的合成记录，属于偏慢的一种：同一条服务上，把 gsm8k 的题目（自然语言）拼接成同样 65k token 的提示，单条的 TTFT 是 7.97 s（三次 7.96 ~ 7.99），合成提示是 8.64 ~ 8.66 s（这两组是在早先一版上量的，不是这一版；这一版在这组合成提示上是 7.29 s，所以那两个数只说明差别的方向，大小别照搬）。实际内容偏自然语言 / 代码时，下面这组数是偏保守的。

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
port=30400 model=qwen4 n=100 并发=4 seed=42  前几个下标内容: ['52', '5', '83', '10', '70', '36', '48', '16']
准确率 96/100 = 96.0%   出错/没答完 0   总墙钟 160.9s   合计输出 tok/s 184.3
输出 token: 中位 232 均值 296 最大 3728   其中思考 token 中位 77
TTFT 中位 0.25s (min 0.23 / max 0.45)   时延中位 5.1s (max 78.7s)   每条纯解码 tok/s 中位 48.8
--- 样例 i=0 gold=52 pred=52.0 思考结尾: 'Measurements: 47, 52, 57. Sum = 156, average = 52.' | 正文: '## Step 1: Identify the three measurements\n\n- **First test:** 47 WPM\n- **Second test:** 52 WPM (an increase of 5 from 47)\n- **Third test:** increases by 5 more, so 52 + 5 = **57 WPM**\n\n## Step 2: Add '
--- 样例 i=1 gold=5 pred=5.0 思考结尾: '2 children × 5 changes/day = 10 diapers per day total. Wife changes half = 5. Jordan changes 5.' | 正文: '## Step 1: Find the total number of diaper changes per day\n\n- Jordan has **2 children**\n- Each child needs **5 diaper changes per day**\n\nTotal changes per day:\n$$2 \\times 5 = 10 \\text{ diapers}$$\n\n## '
判错的 4 条（人工复核这些；逐条结果在 results/gsm8k_result_qwen4.jsonl）：
  i=3 gold=10 pred=4.0 出错=None 正文结尾: 'm has **4 blue and 6 red shoe boxes** left — 10 shoe boxes in total.\n\n#### 4 blue and 6 red shoe boxes remain (10 total)'
  i=25 gold=250 pred=3000.0 出错=None 正文结尾: 's $500 per month:\n\n$750 − $500 = **$250**\n\n#### He makes a profit of $250 per month (which would be $3,000 over a year).'
  i=29 gold=106 pred=6.0 出错=None 正文结尾: '100 she borrowed plus $6 in interest.\n\n#### Mandy should give Benedict **$106** (that is, $100 principal + $6 interest).'
  i=42 gold=150 pred=240.0 出错=None 正文结尾: ' days = **240 apples**\n\n(Check another way: each person eats 4 × 30 = 120 apples, and 120 + 120 = 240.)\n\n#### 240 apples'
```

**自动判分会低估**：`#### 42` 后面还跟着解释的会被判错。脚本会把判错的题号列出来，报分之前把这几条人工看一遍
（逐条结果在 `results/gsm8k_result_qwen4.jsonl`，每条带正文结尾）。上面"人工复核"就是这一步的结果。
人工复核：第 3、25、29 条答对了，`####` 后面带了一句解释，脚本取的是句末的数；第 42 条的题面有噪声、和标准答案对不上，模型答的是按题面能读出来的数。此前几次启动的原始分在 95~99 之间，复核 98~99。

## 10. 这个包做了什么

一句话：海光版 SGLang 0.5.18 不认识 Qwen4，而且它自带的几个内核在 gfx928 上有问题或者慢。移植包做两类事。

**正确性 / 能跑**（不带这些跑不了或会算错）：

- **Qwen4 支持**：把上游 [PR #55182](https://github.com/sgl-project/sglang/pull/55182) 里 DCU 用得上的部分手工移到海光版的源码上（解析器、配置、接口，15 个文件约 520 行）。
- **修镜像自带的崩溃**：QSA 稀疏注意力的 Triton 内核在 gfx928 上申请的共享内存超过硬件上限，**任何超过 32 个 token 的请求都会把 4 个调度进程全部打死**。
- **修镜像自带的不可复现**：hyper-connection 的融合内核用原子加，求和顺序不固定，同一个提示贪心解码结果会漂。
- **修"客户端断开打死服务"**：调度进程里请求被取消的两条路径，一条缺个函数、一条调用了不存在的属性，一走就是 4 个调度进程全死。
- **修"客户端断开以后请求停不下来"**：流式请求断开以后，原版的取消被吞掉，这条请求照常解码到 `max_tokens`，白占运行位；现在断开的那一下取消就发出去，
  服务日志里那条 `state was deleted` 也从每步一行变成每条请求一行。
- **`/v1/messages` 和真实客户端对得上**：四处，见 7.6。
- **慢的解码图改道**：这张卡的镜像上每次启动总有一张解码图慢一倍；启动时逐张计时，垫到慢图上的批次改到更大的健康图上（解码的算术没动）。
- **长上下文贪心解码可复现**：索引器 top-k 内核的输出顺序和并列时的选择不固定，序列超过约 2052 个 token 以后结果每次不一样；加了定序。

**提速**（每条都可以用一个环境变量关掉做 A/B）：MoE GEMM 调参表、解码时 MoE 整块融合（16 个内核 → 5 个）、
hyper-connection 的归一化 + 门控 + combine 融合、indexer 的归一化 / RoPE / 写缓存融合（一层 45 → 4 个内核）、
indexer 打分换 Triton 内核（prefill；解码时也是，结果和镜像原来的 tilelang 内核对得上——自检判的是相对误差不超过 1e-5，这次录出来 14 种情形都逐位相同；短上下文没差别，64k 上下文的解码每步快 1%~6%）、K/V FP4 舍入融合、lm_head 和小批量线性层的向量内核、top-k / top-p 采样融合、稀疏注意力的解码内核（每层 390 → 15~72 µs）、K/V 池按 token 连续存（启动脚本默认设 `SGLANG_USE_HND_KVCACHE=1`；解码取 K/V 之前的压实快一点，输出逐位相同）、
prefill 的 hyper-connection 按行分片（每层两次 AllReduce 换成 reduce-scatter + all-gather，逐元素的活每张卡只算 1/4）、
GDN 的因果卷积换镜像自带的厂商内核（启动脚本默认设 `SGLANG_USE_CAUSAL_CONV1D=1`；一块 8192 token 每层 1.56 → 0.29 ms）、
PLE 短卷积的 prefill 内核（原路径一块 8192 token 约 27.9 ms 里搬数据占大头，换成一个按行算的内核后 2.0 ms；**这一项对原路径逐位相同**）、
稀疏注意力的 prefill 内核（全注意力层：相邻 16 行共用一份 key，只在并集上算一遍，一条 65k 的请求十层 1.69 → 0.46 s；结果和逐行算的一样，**但不逐位相同**，和原内核相差不超过一个 bf16 台阶）。
最后四项（按行分片、因果卷积、PLE 短卷积、稀疏注意力的 prefill 内核）都是 prefill 侧的；不做量化的 prefill 优化到这里基本到头了（剩下的候选每一项不到一个 prefill 块的 1.5%）。
最后加的一条（第 26 条）是解码侧的：稀疏注意力的解码直接从 K/V 池子里取数——原来是先把这一步选中的 2051 个 token 的 K/V 压实到一块连续的缓冲区、
再算注意力，现在两步合成一个内核；输出和原来两步逐位相同（卡上自检判的）。短上下文没差别，64k 上下文 8 并发的解码每步快 2~3%。

累计效果（同一台机器，纯解码）：c1 30 → 71、c4 95 → 216、c8 165 → 338、c12 218 → 422 tok/s。
长输入的瓶颈在 prefill，prefill 这四项之前的数是 4 并发 × 65k × 512 输出 52.4 s、8 并发 98.7 s（这两个数和 25 万 token 那个是早先一版上量的，之后 prefill 侧没有再动）；一条 25 万 token 的输入 TTFT 从约 46 s（只开按行分片时 40 s）降到约 33 s。

每一项的原理、数值上和原路径差多少、量过的数、开关名，都在 `qwen4-port/README.md`（"它做二十六件事"、"移植和改了什么"、"性能"）。
常动的开关：

| 环境变量 | 默认 | 设成 0 以后 |
|---|---|---|
| `SGLANG_HC_SMALL_MOE` | 开 | 解码时 MoE 走原来的一串内核 |
| `SGLANG_HC_NORM_GATE` | 开 | hyper-connection 的归一化 + 门控 + combine 走原来的两头 |
| `SGLANG_QSA_IDX_FUSED` | 开 | indexer 的归一化 / RoPE / 写缓存走 torch 拆开算的路 |
| `SGLANG_QSA_IDX_FAST` | 开 | indexer 打分走镜像原来的 tilelang 内核（prefill 慢 3~18 倍） |
| `SGLANG_QSA_IDX_DEC_FAST` | 开 | indexer 解码时的打分走镜像原来的 tilelang 内核（64k 上下文的解码每步慢 1%~6%） |
| `SGLANG_HC_LM_HEAD_VEC` / `SGLANG_HC_LINEAR_VEC` | 开 | lm_head / 小批量线性层走库里的 GEMM |
| `SGLANG_HC_TOPK_SAMPLE` | 开 | 采样走原来的"整行排序"路径 |
| `SGLANG_HC_SPARSE_DECODE` | 开 | 稀疏注意力解码走镜像原来的内核 |
| `SGLANG_HC_SPARSE_DECODE_FUSED` | 开 | 解码的稀疏注意力走回"先压实、再注意力"两步（只在 K/V 池按 token 连续存时接管；只用来做 A/B） |
| `SGLANG_HC_TOPK_SORT` | 开 | 索引器 top-k 用镜像内核的原样输出（长上下文贪心解码不再可复现） |
| `SGLANG_KV_FP4_FAST` | 开 | K/V 的 FP4 舍入走 torch 版 |
| `SGLANG_HC_MIX_ATOMIC` | 关 | 用回镜像原来的原子加内核（结果会漂） |
| `SGLANG_HC_MIX_FAST` | 开 | prefill 的 mix 走原来的干法 |
| `SGLANG_HC_ROW_SHARD` | 开 | prefill 的 hyper-connection 走原路径（几万 token 的输入慢一成左右；只用来做 A/B） |
| `SGLANG_HC_PLE_CONV` | 开 | PLE 短卷积的 prefill 走镜像原来的路径（几万 token 的输入慢 2%~3%；只用来做 A/B） |
| `SGLANG_HC_SPARSE_PREFILL` | 开 | 稀疏注意力的 prefill 走镜像原来的内核（几万 token 的输入慢 5% 左右；只用来做 A/B） |
| `Q4_HCU_CONV1D`（启动脚本的，第 6 节） | 开 | GDN 的因果卷积走 sglang 自己的 Triton 内核（几万 token 的输入慢 3%~4%；只用来做 A/B） |
| `Q4_HND_KV`（启动脚本的，第 6 节） | 开 | K/V 池用镜像默认的排布（64k 上下文的解码慢 0.3%~2%；只用来做 A/B） |
| `SGLANG_HC_GRAPH_ROUTING` | 开 | 不计时、不改道。慢图落在哪个批大小上，那个批大小的并发就只有一半速度 |

给服务带开关：`EXTRA_DOCKER_ARGS='-e SGLANG_HC_TOPK_SAMPLE=0' bash scripts/server.sh restart`。

## 11. 已知的限制

- **只在这一个镜像、这一种卡上验证过**。调参表和内核配置表都是按 `K100_AI` / gfx928 选的，别的卡要重新调。
- **64k 的瓶颈在 prefill**：prefill 是串行的，4 条 65k 的输入就是 4 × 8 s 的 TTFT 递增。解码侧的优化对这一档帮助有限；prefill 侧不做量化的优化已经做到头了（见第 10 节）。
- **一条不命中的长输入在做 prefill 时，别的正在解码的请求停住不出字**（64k 约 7 秒）。prefill 是一块 8192 token 一块排队的，解码请求等着它。前缀命中的请求不做 prefill，所以只有新会话、或者缓存被挤掉的时候才碰到。`--enable-mixed-chunk` 本来是缓解这个的，但**不能带**：Qwen4 的稀疏注意力后端要求 prefill 批里每一行的前缀长度是压缩比的整数倍，mixed 批不满足，设备端断言、调度进程全死（移植包的启动脚本会拒绝这个参数）。
- **256k 上下文跑起来了，但输出质量没验过**：一条 25 万 token 的输入 TTFT 约 33 s，不爆显存；找针、长文本任务没在这一档做过。65536 这一档的找针也没测（8192 / 32768 测了）。
- `/v1/messages` 的 `thinking.type` 只认 `enabled` / `disabled` / `adaptive`，别的值仍然 400。
- 正文里别的特殊 token 的字面量（比如 `<|im_end|>`）仍会被当成真正的控制符：sglang 是先把对话模板渲染成字符串再重新分词的，分不清模板的和正文里的（只处理了 `<|image_pad|>` / `<|video_pad|>` 两个）。
- 慢图为什么总是第 4 张抓的那张，没查到机制。
- 视觉塔的数值正确性没有专门验过，只有"模型看懂了图片"这个旁证；视频输入没测。
- 没移植上游 PR 里的 attention 优化（GDN / attention 后端改动、FP4-KV cache 等都挂在 CUDA / Blackwell 条件后面），DCU 走海光自己的实现。
- 多个新内核的累加顺序和原路径不同，**不逐位相同**（误差量级在各内核的自检里给了）；关思考、贪心（temperature 0）下**一条请求单独发**结果可复现。
  同一个提示和别的请求挤在同一批里发，结果可能和单独发的不逐字相同（批量算的舍入不一样）——镜像原路径、没打补丁的 Qwen3.8-27B 也这样，不是补丁带来的。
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
| 请求超过 32 个 token 服务整个退出 | `sparse_attn.py` 那个修复没打上 | `port.py status` 看 40/40；重跑 `apply` |
| 客户端断开以后服务没响应 | `scheduler.py` 那个修复没打上 | 同上 |
| 流式请求断开以后还在跑（日志里一串 `state was deleted`） | `tokenizer_manager.py` 不是包里的版本 | 同上；`python3 qwen4-port/dcu/abort_check.py` 能直接验 |
| `/v1/messages` 报 400：`thinking.display: Input should be 'summarized' or 'omitted'` | `anthropic/protocol.py` 不是包里的版本 | 同上；`dcu/check_messages_api.py` 能直接验 |
| `/v1/messages` 报 500：`unsupported content part type: 'tool_reference'` | `anthropic/serving.py` 不是包里的版本 | 同上 |
| 起服务时报 `EXTRA_ARGS 里不能带 --enable-mixed-chunk` | 带了 `--enable-mixed-chunk`，Qwen4 不能用（见"已知的限制"） | 去掉它 |
| 换了容器以后第一次启动慢（本文这次 233 s，缓存热了以后 163 s）；就绪后头一轮请求里还会停几次，头一条不命中的 64k 输入首字多等约 10 秒 | 编译缓存是冷的，内核在现编（日志里有 `took … to compile after serving started`；`server.sh status` 末行不是 0） | 同一个容器里再 `restart` 一次；长期用按第 3 步把编译缓存挂出来 |
| 同一个提示贪心解码结果不一样 | 序列超过约 2052 token 且 `SGLANG_HC_TOPK_SORT=0`；或者开了 `SGLANG_HC_MIX_ATOMIC` | 把开关改回默认 |
| 速度只有别人的一半（某个批大小） | 慢的解码图是最大的那张，没法改道（`server.sh status` 那行里 `slow [16]`） | 重启，再测纯解码 |
| 长上下文的解码比表里慢 1%~6%（短请求不慢） | 服务进程带了 `SGLANG_QSA_IDX_DEC_FAST=0` | 去掉它，重启 |
| 几万 token 的输入比 7.31 s 慢一成左右 | 服务进程带了 `SGLANG_HC_ROW_SHARD=0` | 去掉它，重启 |
| 64k 上下文的解码比表里慢一点、命中的 64k 单条不到 70 tok/s | `Q4_HND_KV=0`，或者服务进程带了 `SGLANG_USE_HND_KVCACHE=0` | 去掉它，重启 |
| 几万 token 的输入比 7.31 s 慢 3%~4% | `Q4_HCU_CONV1D=0`，或者服务进程带了 `SGLANG_USE_CAUSAL_CONV1D=0` | 去掉它，重启 |
| 几万 token 的输入比 7.31 s 慢 2%~3% | 服务进程带了 `SGLANG_HC_PLE_CONV=0` | 去掉它，重启 |
| 几万 token 的输入比 7.31 s 慢 5% 左右 | 服务进程带了 `SGLANG_HC_SPARSE_PREFILL=0` | 去掉它，重启 |
| 服务日志里有 `Triton kernel '…' took … to compile after serving started`，长请求的首字里夹着几秒的停顿 | 装的不是包里的版本（第 20 条的内核只编一份、启动时已经编好），或者有人往服务里加了新的 Triton 内核 | `port.py status` 看是不是 40/40；自己加的 Triton 内核要在后端初始化时先编好 |
| `docker exec … python3 port.py` 报环境错误 | 在宿主机跑了 | 要在容器里跑，而且不要加 `-I` |

更多见 `qwen4-port/README.md` 的"出问题怎么查"。
