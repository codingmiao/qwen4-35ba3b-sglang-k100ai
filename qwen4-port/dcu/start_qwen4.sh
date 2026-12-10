#!/usr/bin/env bash
# 容器内跑：起 Qwen4-35B-A3B 服务。前提：镜像对得上，并且已经 python3 port.py apply（本脚本会先查）。
# 默认值就是在 4 张 K100_AI 上用真权重实测过的那一套：TP=4、多模态、上下文 262144（256k，实际使用要用的长度）。
#
# 用法:
#   cd /mydata/qwen4-port && HIP_VISIBLE_DEVICES=0,1,2,3 MODEL_PATH=<模型目录> bash dcu/start_qwen4.sh
#   bash dcu/start_qwen4.sh --dry-run      # 只打印命令，不起服务
#
# 可改的环境变量（只有 MODEL_PATH / HIP_VISIBLE_DEVICES 必须给）:
#   MODEL_PATH               模型目录（要有 config.json）
#   HIP_VISIBLE_DEVICES      用哪几张卡（如 0,1,2,3），张数必须等于 TP。机器是多人共用的，不给就不替你做主
#   TP                       默认 4（BF16 权重约 127 GB，64 GB 的卡 4 张起）
#   PORT                     默认 30400（30000 容易和别的实例撞）
#   CONTEXT_LENGTH           默认 262144（实际使用的长度）。KV 池约 79 万 token：4 条 64k 输入占 33%、8 条占 66%；满长（262144）输入同时只放得下 3 条，第 4 条要等前面的做完。
#                            gsm8k、CC 记录抽样和 64k 并发那批数是在 65536 下测的（CONTEXT_LENGTH=65536 回到那一套）；262144 下另外测过，见 README
#   MEM_FRACTION             --mem-fraction-static，默认 0.72（真权重、TP4 实测：上下文 262144 和 65536 建完 KV 池和解码图后每卡都还剩约 19 GB；3 条 25 万 token 的输入同时在跑时每卡再涨约 3 GB）
#   MAX_RUNNING              --max-running-requests，默认 16
#   DTYPE                    默认 bfloat16
#   TOKENIZER_PATH           另指一个分词器目录（--tokenizer-path）。不给就用 MODEL_PATH 里的
#   TRUST_REMOTE_CODE=0      不加 --trust-remote-code。默认加：模型目录里的分词器是自定义代码（原生 Qwen4Tokenizer），验收就是这么加载的
#   Q4_OVERLAY=1             不要求打过补丁：用 port.py overlay 生成覆盖层来跑（试运行用，不改安装目录）
#   LOAD_FORMAT=dummy        不读权重，用随机数起服务（只用来确认"起得来"，输出没有意义）
#   EXTRA_ARGS                额外启动参数，原样加在最后（试参数用）
#   Q4_LM_ONLY=1             加 --language-model-only，只起语言模型（不收图片）。默认 0 = 多模态（实际使用要图片）。假权重下不带 --skip-tokenizer-init 起不来多模态
#   Q4_GRAPH_ENV=0           不设 HIP_GRAPH_ACCUMULATE_DISPATCH=1 / HIP_GRAPH_USE_CMD_CACHE=0。默认设（海光 Qwen3.8 配方同款；外面已经设了的以外面为准）
#   Q4_HCU_CONV1D=0          GDN 层的因果卷积不走镜像自带的厂商内核（SGLANG_USE_CAUSAL_CONV1D），用 sglang 自己的 Triton 内核。默认 1 = 走（长输入 prefill 快 3~4%，只作 A/B）
#   Q4_GRAPH_BS              解码 CUDA graph 抓哪些批大小（--cuda-graph-bs-decode），默认 "1 2 4 6 8 12 16"：bs6 平时用不到，是故意加进去的——这张卡的镜像上每次启动
#                            总有一张解码图慢一倍。开着第 21 条（启动时量过每张图）时实测慢的总是"第 4 张抓的那张"（两种列表、二十来次启动；不量时不是这样，
#                            所以第 21 条的改道是保底），让它落在 bs6 上，1 / 2 / 4 / 8 / 12 / 16 都是快的（慢了启动脚本会提示；
#                            第 21 条还会把慢图上的批次改到更大的图上）。MAX_RUNNING 改小的话这个列表也要跟着改；设成空串用 sglang 自己的默认列表
#   Q4_HND_KV=0              不设 SGLANG_USE_HND_KVCACHE：K/V 池用镜像默认的排布（V 按维度存）。默认 1 = 设成 1（K、V 都按 token 存，
#                            解码取 K/V 之前的压实快一点；长上下文档快 0.3%~2%，输出逐位相同；只作 A/B）
#   Q4_MOE_CONFIG_DIR        MoE 内核（fused_moe_kernel）的调参配置目录，默认 <包>/dcu/moe_configs（K100_AI、TP=4 的形状上调的）。
#                            设成空串就不用，回到 sglang 的内置默认配置
#   LOAD_TIMEOUT             等服务起来的最长时间（秒），默认 3600
#   LOG                      服务日志，默认 /tmp/qwen4_server.log
#   DECODE_LOG_INTERVAL       多少个解码步打一行 "Decode batch"，默认 40（sglang 的默认值）。长期开着的服务嫌日志密可以调到 200
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-}"
TP="${TP:-4}"
PORT="${PORT:-30400}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-262144}"
MEM_FRACTION="${MEM_FRACTION-0.72}"
MAX_RUNNING="${MAX_RUNNING:-16}"
DTYPE="${DTYPE:-bfloat16}"
TOKENIZER_PATH="${TOKENIZER_PATH:-}"
TRUST_REMOTE_CODE="${TRUST_REMOTE_CODE:-1}"
Q4_OVERLAY="${Q4_OVERLAY:-0}"
LOAD_FORMAT="${LOAD_FORMAT:-}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
DECODE_LOG_INTERVAL="${DECODE_LOG_INTERVAL:-40}"   # 多少个解码步打一行 Decode batch（sglang 默认 40）
SKIP_PORT_CHECK="${SKIP_PORT_CHECK:-0}"
Q4_LM_ONLY="${Q4_LM_ONLY:-0}"
Q4_GRAPH_ENV="${Q4_GRAPH_ENV:-1}"
Q4_HCU_CONV1D="${Q4_HCU_CONV1D:-1}"
Q4_HND_KV="${Q4_HND_KV:-1}"
# 用 - 而不是 :- ：设成空串就是"不传这个参数"
Q4_GRAPH_BS="${Q4_GRAPH_BS-1 2 4 6 8 12 16}"
LOAD_TIMEOUT="${LOAD_TIMEOUT:-3600}"
LOG="${LOG:-/tmp/qwen4_server.log}"
OVERLAY_DIR="${OVERLAY_DIR:-/tmp/qwen4-overlay}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
Q4_MOE_CONFIG_DIR="${Q4_MOE_CONFIG_DIR-$KIT/dcu/moe_configs}"

DRY_RUN=0
for a in "$@"; do
  case "$a" in
    --dry-run) DRY_RUN=1 ;;
    *) echo "不认识的参数: $a（只支持 --dry-run）" >&2; exit 2 ;;
  esac
done

die() { echo "起不来: $*" >&2; exit 2; }
[ -n "$MODEL_PATH" ] || die "没给 MODEL_PATH（模型目录）"
[ -f "$MODEL_PATH/config.json" ] || die "$MODEL_PATH 下没有 config.json"
case "$TP" in ''|*[!0-9]*) die "TP 要是数字（现在是 '$TP'）" ;; esac
[ "$TP" -ge 1 ] || die "TP 至少是 1"
if [ -z "${HIP_VISIBLE_DEVICES:-}" ]; then
  die "没给 HIP_VISIBLE_DEVICES。机器上有多张卡、有别人在用，请写明用哪几张，例如 HIP_VISIBLE_DEVICES=0,1,2,3"
fi
export HIP_VISIBLE_DEVICES
n_dev=$(echo "$HIP_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .)
[ "$n_dev" = "$TP" ] || die "HIP_VISIBLE_DEVICES 给了 $n_dev 张卡，TP=$TP，两个要一致"
if [ -n "$TOKENIZER_PATH" ] && [ ! -f "$TOKENIZER_PATH/tokenizer_config.json" ]; then
  die "TOKENIZER_PATH=$TOKENIZER_PATH 下没有 tokenizer_config.json"
fi

# ---- sglang 在哪、补丁打全了没有
# 工作目录里如果有叫 sglang/ 或 aiter/ 的源码目录，会遮住已安装的包，所以一律到 /tmp 里去查、去起。
cd /tmp
SGLANG_ROOT="${SGLANG_ROOT:-$("$PYTHON_BIN" -c 'import sglang, os; print(os.path.dirname(os.path.abspath(sglang.__file__)))' 2>/dev/null || true)}"
[ -n "$SGLANG_ROOT" ] || die "这个环境里 import 不到 sglang（先 source /opt/dtk/env.sh？）"

unset PYTHONPATH   # 容器里若设了别的 PYTHONPATH，会盖住我们要用的 sglang
if [ "$Q4_OVERLAY" = "1" ]; then
  "$PYTHON_BIN" "$KIT/port.py" --sglang-root "$SGLANG_ROOT" overlay --overlay-dir "$OVERLAY_DIR" || die "生成覆盖层失败"
  export PYTHONPATH="$OVERLAY_DIR"
elif [ "$SKIP_PORT_CHECK" != "1" ]; then
  if ! "$PYTHON_BIN" "$KIT/port.py" --sglang-root "$SGLANG_ROOT" status > /tmp/qwen4_port_status.txt 2>&1; then
    cat /tmp/qwen4_port_status.txt >&2
    die "补丁没打全（见上面的 status 输出）。先跑: python3 $KIT/port.py apply"
  fi
fi

# ---- 端口有没有被占（连接成功 = 有人在这听）
if timeout 3 bash -c "exec 3<>/dev/tcp/127.0.0.1/$PORT" 2>/dev/null; then
  die "端口 $PORT 已经有服务在听（已经起过一个？要换端口用 PORT=...）"
fi

# ---- 命令行
ARGS=(
  --model-path "$MODEL_PATH"
  --tp "$TP"
  --host 0.0.0.0 --port "$PORT"
  --dtype "$DTYPE"
  --context-length "$CONTEXT_LENGTH"
  --mem-fraction-static "$MEM_FRACTION"
  --max-running-requests "$MAX_RUNNING"
  --reasoning-parser qwen4            # 思考内容（<think>…</think>）单独放进 reasoning_content
  --tool-call-parser qwen4            # 工具调用解析
  --page-size 64
  --mamba-radix-cache-strategy extra_buffer   # Qwen3.8 同款：GDN 层的前缀缓存用额外 buffer
  --disable-custom-all-reduce         # 不关的话 decode 的 cuda graph capture 阶段在 aiter all-reduce 里 SIGSEGV（本镜像实测）
  --enable-cache-report               # usage 里带前缀缓存命中数（cached_tokens / cache_read_input_tokens）。有的 API 网关统计用量时从这里读缓存命中，要用
  --decode-log-interval "${DECODE_LOG_INTERVAL}"
)
# Qwen4 在这个镜像上不能用 --enable-mixed-chunk：稀疏注意力后端要求 prefill 批里每一行的前缀长度是压缩比的整数倍，
# mixed 把正在解码的请求（前缀是任意长度）并进 prefill 批，设备端断言不成立，4 个调度进程全死。放开那条断言以后第一批还是崩，
# 没继续查——它对卡顿的收益本来就小。这里直接拦住。
case "${EXTRA_ARGS}" in
  *--enable-mixed-chunk*) die "EXTRA_ARGS 里不能带 --enable-mixed-chunk（Qwen4 在这个镜像上不支持，见 README 的"启动"一节）" ;;
esac
# --language-model-only 只是为了假权重试跑（假权重 + --skip-tokenizer-init 时，多模态模式会卡在建 processor 上）。
# 它不省显存（PLE 嵌入表两种模式都在卡上，每卡只差视觉塔的 0.2 GB），实际部署用多模态（Q4_LM_ONLY=0）。
[ "$Q4_LM_ONLY" = "1" ] && ARGS+=(--language-model-only)
[ -n "$TOKENIZER_PATH" ] && ARGS+=(--tokenizer-path "$TOKENIZER_PATH")
[ "$TRUST_REMOTE_CODE" = "1" ] && ARGS+=(--trust-remote-code)
[ -n "$LOAD_FORMAT" ] && ARGS+=(--load-format "$LOAD_FORMAT")
# 解码图的批大小：默认多抓一张用不到的 bs6（见文件头的 Q4_GRAPH_BS）
# shellcheck disable=SC2206
[ -n "$Q4_GRAPH_BS" ] && ARGS+=(--cuda-graph-bs-decode $Q4_GRAPH_BS)
# shellcheck disable=SC2206
[ -n "$EXTRA_ARGS" ] && ARGS+=($EXTRA_ARGS)

# HIP 图分发开关：验收时一直带着，本文档里的速度都是带着测的
if [ "$Q4_GRAPH_ENV" = "1" ]; then
  export HIP_GRAPH_ACCUMULATE_DISPATCH="${HIP_GRAPH_ACCUMULATE_DISPATCH:-1}"
  export HIP_GRAPH_USE_CMD_CACHE="${HIP_GRAPH_USE_CMD_CACHE:-0}"
fi
# GDN 层的因果卷积：镜像里带着海光的 causal_conv1d 包（causal_conv1d_fn_hcu），比 sglang 自己的 Triton 内核快 5 倍多（1 条 8192 token 的块、每层每卡 1.56 → 0.29 ms），
# sglang 默认不用它。开了以后长输入的 prefill 快 3~4%（单条 65k 的 TTFT 8.15 → 7.85 s），解码不变。外面已经设了 SGLANG_USE_CAUSAL_CONV1D 的以外面为准
if [ "$Q4_HCU_CONV1D" = "1" ]; then
  export SGLANG_USE_CAUSAL_CONV1D="${SGLANG_USE_CAUSAL_CONV1D:-1}"
else
  unset SGLANG_USE_CAUSAL_CONV1D
fi
# K/V 池的排布：镜像的池子带一个开关，开了 K、V 都按 token 连续存（第 24 条）。解码时取选中的 K/V 前要压实一遍，V 按维度存的话一个 token 的
# 256 个数散在 256 条缓存行里。服务里的 A/B（12-10）：64k 上下文 c4 × 512 39.35 → 38.86 s、c8 × 2048 120.6 → 118.6 s，短请求没差别，
# 输出逐位相同。外面已经设了 SGLANG_USE_HND_KVCACHE 的以外面为准
if [ "$Q4_HND_KV" = "1" ]; then
  export SGLANG_USE_HND_KVCACHE="${SGLANG_USE_HND_KVCACHE:-1}"
else
  unset SGLANG_USE_HND_KVCACHE
fi
# MoE 内核配置：sglang 按 SGLANG_MOE_CONFIG_DIR/configs/<triton 版本>/ 找调参结果；这个变量一旦设了它就只认这个目录
if [ -n "$Q4_MOE_CONFIG_DIR" ]; then
  [ -d "$Q4_MOE_CONFIG_DIR/configs" ] || die "Q4_MOE_CONFIG_DIR=$Q4_MOE_CONFIG_DIR 下没有 configs/ 目录"
  export SGLANG_MOE_CONFIG_DIR="$Q4_MOE_CONFIG_DIR"
else
  unset SGLANG_MOE_CONFIG_DIR
fi
export HSA_COREDUMP_PATTERN=/dev/null   # 出错挂死时别往磁盘上写巨大的 coredump
export PYTHONWARNINGS=ignore

if [ "$Q4_OVERLAY" = "1" ]; then note="   （覆盖层 $OVERLAY_DIR，安装目录没打补丁也能跑）"; else note=""; fi
echo "sglang 目录: $SGLANG_ROOT$note"
echo "HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES  TP=$TP  PORT=$PORT  上下文=$CONTEXT_LENGTH  mem-fraction=$MEM_FRACTION${LOAD_FORMAT:+  load-format=$LOAD_FORMAT}"
echo "日志: $LOG"
echo "MoE 内核配置: ${Q4_MOE_CONFIG_DIR:-无（sglang 内置默认）}"
echo "解码图的批大小: ${Q4_GRAPH_BS:-sglang 默认}"
echo "K/V 池: $([ "$Q4_HND_KV" = "1" ] && echo "K、V 都按 token 存（SGLANG_USE_HND_KVCACHE=$SGLANG_USE_HND_KVCACHE）" || echo "镜像默认排布（Q4_HND_KV=0）")"
echo "GDN 卷积: $([ "$Q4_HCU_CONV1D" = "1" ] && echo "镜像自带的厂商内核（SGLANG_USE_CAUSAL_CONV1D=$SGLANG_USE_CAUSAL_CONV1D）" || echo "sglang 的 Triton 内核（Q4_HCU_CONV1D=0）")"
if [ "$DRY_RUN" = "1" ]; then
  # 打成一整行（带引号），可以直接复制去跑；开关换行，值跟着开关
  line="${HIP_GRAPH_ACCUMULATE_DISPATCH:+HIP_GRAPH_ACCUMULATE_DISPATCH=$HIP_GRAPH_ACCUMULATE_DISPATCH }${HIP_GRAPH_USE_CMD_CACHE:+HIP_GRAPH_USE_CMD_CACHE=$HIP_GRAPH_USE_CMD_CACHE }${SGLANG_MOE_CONFIG_DIR:+SGLANG_MOE_CONFIG_DIR=$SGLANG_MOE_CONFIG_DIR }${SGLANG_USE_CAUSAL_CONV1D:+SGLANG_USE_CAUSAL_CONV1D=$SGLANG_USE_CAUSAL_CONV1D }${SGLANG_USE_HND_KVCACHE:+SGLANG_USE_HND_KVCACHE=$SGLANG_USE_HND_KVCACHE }${PYTHONPATH:+PYTHONPATH=$PYTHONPATH }$PYTHON_BIN -m sglang.launch_server"
  for x in "${ARGS[@]}"; do
    case "$x" in --*) line+=$' \\\n    ' ;; *) line+=" " ;; esac
    line+=$(printf '%q' "$x")
  done
  echo "$line"
  exit 0
fi

nohup "$PYTHON_BIN" -m sglang.launch_server "${ARGS[@]}" > "$LOG" 2>&1 &
SERVER_PID=$!
echo "服务进程 $SERVER_PID，等它加载权重（最长 $LOAD_TIMEOUT 秒）……"

t=0
while [ "$t" -lt "$LOAD_TIMEOUT" ]; do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "服务进程退出了。日志最后 40 行:" >&2
    tail -n 40 "$LOG" >&2
    exit 1
  fi
  if curl -fsS -m 5 "http://127.0.0.1:$PORT/health" > /dev/null 2>&1; then
    echo
    echo "服务起来了: http://<服务器地址>:$PORT  （日志: tail -f $LOG）"
    echo "接下来跑验收: $PYTHON_BIN $KIT/dcu/validate_qwen4.py --port $PORT"
    # 第 21 条：每张解码图启动时量过一次。有慢图又没有更大的图可以改道（或者没开改道）时提示重启
    tline=$(grep -a 'HC decode graph timing' "$LOG" | head -n 1 | sed 's/^.*HC decode graph timing/解码图每步耗时/')
    [ -n "$tline" ] && echo "$tline"
    if grep -aq 'HC decode graph bs[0-9]* is slow .* has no larger graph\|HC decode graphs could not be timed' "$LOG"; then
      echo "提示: 有解码图是慢的而且没法改道（见日志里的 HC decode graph 行），这个批大小的并发会慢一半，在意的话重启一次。"
    fi
    exit 0
  fi
  sleep 10; t=$((t + 10))
  if [ $((t % 120)) = 0 ]; then
    printf '  已等 %d 分钟，日志最后一行: %s\n' "$((t / 60))" "$(tail -n 1 "$LOG" | cut -c1-160)"
  fi
done
echo "等了 $LOAD_TIMEOUT 秒还没就绪。服务进程 $SERVER_PID 还在跑，日志在 $LOG。日志最后 20 行:" >&2
tail -n 20 "$LOG" >&2
exit 1
