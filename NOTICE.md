# 许可与出处

## 镜像

`harbor.sourcefind.cn:5443/hcu/admin/base/custom:sglang0.5.18-ubuntu22.04-dtk2604-py3.10-20260921-qwen3.8flashnext` 是海光（Hygon / 光合社区）发布的镜像，
**不在本仓库里，也不由本仓库再分发**。请自己 `docker pull`，使用遵守海光的许可。镜像里的 SGLang 是海光基于开源 SGLang 做的发行版。

## 代码

- `qwen4-port/files/`、`qwen4-port/base/` 里的文件派生自该镜像里的 SGLang（SGLang 采用 [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)）。
- Qwen4 的支持部分移植自 SGLang 上游的 [PR #55182](https://github.com/sgl-project/sglang/pull/55182)（提交记录见 SGLang 仓库；Apache License 2.0）。
  移植时只取了与硬件无关的改动，手工对到海光版的源码文件上，不是原样拷贝。
- 针对这张卡新写的内核、打补丁的工具、测速脚本随本仓库发布，采用 Apache License 2.0。

## 模型

Qwen4-35B-A3B 的权重归阿里（Qwen 团队），**不在本仓库里**，请到 Hugging Face 或 ModelScope 下载，使用遵守模型的许可。

## 数据

gsm8k 的数据不在本仓库里；`benchmarks/gsm8k_from_hf.py` 只是把下载好的 parquet 转成 JSON。

## 免责声明

按"现状"提供，不作任何担保。只在一种镜像、一种卡（K100_AI / gfx928）上验证过；在别的环境上的结果不作保证。
