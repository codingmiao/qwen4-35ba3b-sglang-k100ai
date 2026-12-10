#!/usr/bin/env bash
# 在宿主机跑：管容器里那个 Qwen4-35B-A3B 服务。
#
#   bash scripts/server.sh start      起服务，等到就绪（加载权重 + 建解码图要几分钟），然后退出，服务留在后台
#   bash scripts/server.sh stop       停服务（按进程号逐个核对命令行以后再杀，不按名字乱杀）
#   bash scripts/server.sh restart
#   bash scripts/server.sh status     健康检查 + 补丁打了没有（40/40）+ 解码图有没有慢的
#   bash scripts/server.sh log        跟着看服务日志（Ctrl-C 只退出 tail，服务不受影响）
#
# 可改的环境变量：NAME（容器名，默认 qwen4-port）、GPUS（默认 0,1,2,3）、PORT（默认 30400）、
#   TIMEOUT（等就绪的最长秒数，默认 3600）、KIT_DIR_IN（移植包在容器里的目录，默认 /mydata/qwen4-port）、
#   MODEL_PATH（模型在容器里的目录，默认 /mydata/models/Qwen4-35B-A3B）
# 起服务时还可以给 dcu/start_qwen4.sh 传环境变量（如 CONTEXT_LENGTH=32768 bash scripts/server.sh start），
# 以及用 EXTRA_DOCKER_ARGS 给 docker exec 加参数（如给服务进程带开关：EXTRA_DOCKER_ARGS='-e SGLANG_HC_TOPK_SAMPLE=0'）。
set -euo pipefail

NAME="${NAME:-qwen4-port}"
GPUS="${GPUS:-0,1,2,3}"
PORT="${PORT:-30400}"
TIMEOUT="${TIMEOUT:-3600}"
KIT="${KIT_DIR_IN:-/mydata/qwen4-port}"
MODEL_PATH="${MODEL_PATH:-/mydata/models/Qwen4-35B-A3B}"
EXTRA_DOCKER_ARGS="${EXTRA_DOCKER_ARGS:-}"
LOG=/tmp/qwen4_server.log   # 容器里的路径

# 把"给 start_qwen4.sh 的环境变量"原样传进去：TP PORT CONTEXT_LENGTH MEM_FRACTION MAX_RUNNING DTYPE Q4_LM_ONLY …
pass_env() {
  local out=() n
  for n in "$@"; do
    [ -n "${!n:-}" ] && out+=(-e "$n=${!n}")
  done
  printf '%s\n' "${out[@]:-}"
}

server_pids() {   # 容器里这个服务的 launch_server 进程 + 调度 / 其它子进程
  docker exec "$NAME" ps -eo pid,args | awk '/sglang\.launch_serve[r]|sglang::/ && !/awk/ && !/<defunct>/ {print $1}'
}

cmd="${1:-}"
case "$cmd" in
start)
  if curl -fsS -m 5 "http://127.0.0.1:$PORT/health" > /dev/null 2>&1; then
    echo "端口 $PORT 上已经有服务在响应，不重复起。要重起先: bash scripts/server.sh stop"; exit 1
  fi
  MAP=$(pass_env TP CONTEXT_LENGTH MEM_FRACTION MAX_RUNNING DTYPE TOKENIZER_PATH TRUST_REMOTE_CODE LOAD_FORMAT EXTRA_ARGS \
                        Q4_LM_ONLY Q4_GRAPH_ENV Q4_HND_KV Q4_MOE_CONFIG_DIR LOG)
  docker exec "$NAME" rm -f "$LOG"
  # shellcheck disable=SC2086
  docker exec -d -w "$KIT" -e HIP_VISIBLE_DEVICES="$GPUS" -e MODEL_PATH="$MODEL_PATH" $MAP $EXTRA_DOCKER_ARGS \
    "$NAME" bash dcu/start_qwen4.sh
  echo "服务在后台加载（日志: $LOG），等它就绪，最长 $TIMEOUT 秒……"
  t=0
  while [ "$t" -lt "$TIMEOUT" ]; do
    if docker exec "$NAME" grep -qE 'fired up|Traceback \(most recent call last\)' "$LOG" 2>/dev/null; then break; fi
    # 起不来的话 start_qwen4.sh 自己会退出（头一分钟它还在做补丁检查，没退是正常的，所以 60 秒以后才看）
    if [ "$t" -ge 60 ] && [ -z "$(docker exec "$NAME" pgrep -f 'start_qwen4\.s[h]|sglang\.launch_serve[r]' 2>/dev/null)" ]; then
      sleep 5; break   # 进程没了
    fi
    sleep 10; t=$((t + 10))
    if [ $((t % 60)) = 0 ]; then
      printf '  已等 %d 分钟: %s\n' "$((t / 60))" "$(docker exec "$NAME" tail -n 1 "$LOG" | tr -d '\r' | cut -c1-150)"
    fi
  done
  if docker exec "$NAME" grep -q "fired up" "$LOG" 2>/dev/null; then
    echo "服务起来了: http://<服务器地址>:$PORT   （模型名填请求里的 model 字段不校验，随便写，比如 qwen4）"
  else
    echo "服务没起来。日志最后 40 行:" >&2
    docker exec "$NAME" tail -n 40 "$LOG" >&2
    exit 1
  fi
  ;;
stop)
  n=0
  for p in $(server_pids); do
    a=$(docker exec "$NAME" cat "/proc/$p/cmdline" 2>/dev/null | tr '\0' ' ' || true)
    case "$a" in
      *launch_server*|*sglang::*) echo "kill $p: $(echo "$a" | cut -c1-90)"; docker exec "$NAME" kill "$p" 2>/dev/null || true; n=$((n + 1)) ;;
      *) echo "skip $p: $(echo "$a" | cut -c1-90)" ;;
    esac
  done
  for _ in $(seq 1 30); do
    [ -z "$(server_pids)" ] && break
    sleep 2
  done
  left=$(server_pids | wc -l)
  if [ "$left" != 0 ]; then
    echo "还有 $left 个进程没退出，kill -9"
    for p in $(server_pids); do docker exec "$NAME" kill -9 "$p" 2>/dev/null || true; done
    sleep 3
  fi
  echo "服务已停（kill 了 $n 个进程）"
  ;;
restart)
  "$0" stop; "$0" start
  ;;
status)
  if curl -fsS -m 5 "http://127.0.0.1:$PORT/health" > /dev/null 2>&1; then echo "健康检查: 正常（端口 $PORT）"; else echo "健康检查: 没有响应（端口 $PORT）"; fi
  # shellcheck disable=SC2086
  docker exec -e HIP_VISIBLE_DEVICES="$GPUS" -w /tmp "$NAME" python3 "$KIT/port.py" status
  # 解码图每步耗时（每张图启动时量的一次）。slow 里只有 bs6、并且有 "bs6->bs8" 才是正常的；
  # 慢的是最大的那张图（bs16，没法改道）时那一档并发只有一半速度，restart 一次。见 README"测速"。
  tline="$(docker exec "$NAME" bash -c "grep -a 'HC decode graph timing' '$LOG' 2>/dev/null | head -n 1" || true)"
  if [ -n "$tline" ]; then echo "${tline#*HC decode graph timing}   ← 解码图每步耗时（ms），slow = 慢的那张，-> = 改到哪张图上"; fi
  n="$(docker exec "$NAME" bash -c "awk '/fired up/{f = 1} f && /to compile after serving started/ && /TP0\\]/' '$LOG' 2>/dev/null | wc -l" || true)"
  echo "就绪以后现编的 Triton 内核: ${n:-?} 次（TP0 上数；0 最好，见 README 第 3 步"编译缓存"）"
  ;;
log)
  docker exec "$NAME" tail -n 100 -f "$LOG"
  ;;
*)
  sed -n '2,14p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
  exit 2
  ;;
esac
