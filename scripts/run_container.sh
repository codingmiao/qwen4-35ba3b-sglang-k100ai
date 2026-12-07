#!/usr/bin/env bash
# 在宿主机跑：起一个装好了海光版 SGLang 0.5.18 的容器（只起容器，不起服务）。镜像要已经 docker pull 下来。
#
#   MODEL_DIR=/path/to/Qwen4-35B-A3B bash scripts/run_container.sh
#
# 可改的环境变量：
#   NAME        容器名，默认 qwen4-port
#   GPUS        用哪几张卡，默认 0,1,2,3（4 张，TP=4）
#   MODEL_DIR   宿主机上 Qwen4-35B-A3B 的模型目录（只读挂进容器）
#   KIT_DIR     宿主机上的移植包目录，默认 本仓库/qwen4-port（读写挂进容器：备份写到它的 state/ 下）
#   EXTRA_DOCKER_ARGS  额外给 docker run 的参数，原样加在最后（一般用不到）
set -euo pipefail

IMAGE_DEFAULT="harbor.sourcefind.cn:5443/hcu/admin/base/custom:sglang0.5.18-ubuntu22.04-dtk2604-py3.10-20260921-qwen3.8flashnext"
IMAGE="${IMAGE:-$IMAGE_DEFAULT}"
NAME="${NAME:-qwen4-port}"
GPUS="${GPUS:-0,1,2,3}"
MODEL_DIR="${MODEL_DIR:?没给 MODEL_DIR（Qwen4-35B-A3B 的模型目录）}"
KIT_DIR="${KIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../qwen4-port" && pwd)}"
EXTRA_DOCKER_ARGS="${EXTRA_DOCKER_ARGS:-}"
IN_CONTAINER_KIT=/mydata/qwen4-port
IN_CONTAINER_MODEL=/mydata/models/Qwen4-35B-A3B

die() { echo "起不来: $*" >&2; exit 2; }
[ -f "$MODEL_DIR/config.json" ] || die "MODEL_DIR=$MODEL_DIR 下没有 config.json"
[ -f "$KIT_DIR/port.py" ] || die "KIT_DIR=$KIT_DIR 下没有 port.py（要指到本仓库的 qwen4-port 目录）"
[ -e /opt/hyhal ] || die "宿主机上没有 /opt/hyhal：要先装海光 DCU 的驱动"
[ -e /dev/kfd ] || die "宿主机上没有 /dev/kfd：驱动没装好，或者这台机器没有海光卡"
[ "$(echo "$GPUS" | tr ',' '\n' | grep -c .)" = 4 ] || die "这套配置是按 4 张卡调的，GPUS 现在是 '$GPUS'"
if docker container inspect "$NAME" > /dev/null 2>&1; then
  die "已经有叫 $NAME 的容器。要重建先 docker rm -f $NAME（容器里的改动会丢；打过补丁的话先看 README 的'回滚'）"
fi
if ! docker image inspect "$IMAGE" > /dev/null 2>&1; then
  die "本地没有镜像 $IMAGE，先 docker pull（见 README）"
fi

# 容器里的路径是固定的（移植包的脚本和文档都按这两个路径写的），宿主机上的路径可以随便放
# shellcheck disable=SC2086
docker run -d --name "$NAME" --init \
  --network host --ipc host --privileged --shm-size 64g \
  --device /dev/kfd --device /dev/dri --group-add video --cap-add CAP_SYS_PTRACE \
  -v /opt/hyhal:/opt/hyhal:ro \
  -v "$KIT_DIR":"$IN_CONTAINER_KIT" \
  -v "$MODEL_DIR":"$IN_CONTAINER_MODEL":ro \
  -e HIP_VISIBLE_DEVICES="$GPUS" \
  -e TZ=Asia/Shanghai -e LC_ALL=en_US.UTF-8 -e LANG=en_US.UTF-8 -e LANGUAGE=en_US.UTF-8 \
  --entrypoint sleep \
  $EXTRA_DOCKER_ARGS \
  "$IMAGE" infinity

echo "容器 $NAME 起来了（里面还没有服务）。"
echo "  移植包（容器内）: $IN_CONTAINER_KIT   ← 宿主机 $KIT_DIR"
echo "  模型（容器内）:   $IN_CONTAINER_MODEL   ← 宿主机 $MODEL_DIR（只读）"
echo "  卡: $GPUS"
echo "下一步: docker exec -e HIP_VISIBLE_DEVICES=$GPUS $NAME python3 $IN_CONTAINER_KIT/port.py preflight"
