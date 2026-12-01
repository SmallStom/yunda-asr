#!/usr/bin/env bash
# 离线部署：镜像 tar、.env、docker-compose.yaml、data/src、本脚本放在同一级目录，执行 bash deploy.sh 即可。
# 可选：
#   bash deploy.sh <镜像包.tar.gz>   指定镜像包（默认自动查找同目录下唯一的 *.tar.gz）
#   IMAGE_BASE=<镜像名>              覆盖镜像名，默认 railway-asr-correction
set -euo pipefail

# 只使用脚本所在目录（交付目录为单级结构）
cd "$(dirname "$0")"

IMAGE_BASE="${IMAGE_BASE:-railway-asr-correction}"
ARCHIVE="${1:-}"

# 识别 compose 文件（优先 docker-compose.yaml，兼容其他默认文件名）
COMPOSE_FILE=""
for f in docker-compose.yaml docker-compose.yml compose.yaml compose.yml; do
    if [ -f "${f}" ]; then
        COMPOSE_FILE="${f}"
        break
    fi
done
if [ -z "${COMPOSE_FILE}" ]; then
    echo "错误：当前目录未找到 compose 文件（docker-compose.yaml / docker-compose.yml）" >&2
    exit 1
fi

if [ ! -f .env ]; then
    echo "警告：当前目录缺少 .env，LLM/ASR 配置可能为空" >&2
fi

if [ ! -f data/lexicon/hotwords.json ] || [ ! -f src/prompts/registry.json ]; then
    echo "警告：data/ 或 src/prompts/ 不完整，容器会挂载空目录导致热词/提示词缺失" >&2
fi

# 未指定镜像包时，自动使用同目录下唯一的 *.tar.gz
if [ -z "${ARCHIVE}" ]; then
    TAR_COUNT=$(find . -maxdepth 1 -type f -name '*.tar.gz' | wc -l | tr -d ' ')
    if [ "${TAR_COUNT}" -eq 1 ]; then
        ARCHIVE=$(find . -maxdepth 1 -type f -name '*.tar.gz')
    elif [ "${TAR_COUNT}" -gt 1 ]; then
        echo "当前目录存在多个镜像包，请显式指定：bash deploy.sh <镜像包>" >&2
        exit 1
    fi
fi

if [ -n "${ARCHIVE}" ]; then
    echo ">>> 加载离线包 ${ARCHIVE}"
    docker load -i "${ARCHIVE}"
fi

case "$(uname -m)" in
    x86_64 | amd64) SUFFIX=amd64 ;;
    aarch64 | arm64) SUFFIX=arm64 ;;
    *)
        echo "不支持的架构：$(uname -m)" >&2
        exit 1
        ;;
esac

if ! docker image inspect "${IMAGE_BASE}:${SUFFIX}" >/dev/null 2>&1; then
    echo "未找到 ${IMAGE_BASE}:${SUFFIX}，请确认镜像包已随本脚本放在同一目录并成功加载" >&2
    exit 1
fi

echo ">>> 宿主架构 $(uname -m)，使用 ${IMAGE_BASE}:${SUFFIX}"
docker tag "${IMAGE_BASE}:${SUFFIX}" "${IMAGE_BASE}:latest"
# 覆盖 compose 中的默认镜像名，确保使用当前架构的标签
export IMAGE_NAME="${IMAGE_BASE}:latest"

COMPOSE="docker compose"
docker compose version >/dev/null 2>&1 || COMPOSE="docker-compose"

$COMPOSE -f "${COMPOSE_FILE}" up -d
$COMPOSE -f "${COMPOSE_FILE}" ps
