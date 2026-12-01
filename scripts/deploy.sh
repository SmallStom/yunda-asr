#!/usr/bin/env bash
# 加载离线包，按宿主架构选择镜像，然后启动 docker compose。
# 用法：
#   bash scripts/deploy.sh                                  # 镜像已导入，直接启动
#   bash scripts/deploy.sh railway-asr-correction-multiarch.tar.gz   # 先导入离线包再启动
set -euo pipefail

# 切到仓库根目录，保证 compose 文件与 .env 路径正确
cd "$(dirname "$0")/.."

IMAGE_BASE="${IMAGE_BASE:-railway-asr-correction}"
ARCHIVE="${1:-}"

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
    echo "未找到 ${IMAGE_BASE}:${SUFFIX}，请先加载与宿主架构匹配的离线包" >&2
    exit 1
fi

echo ">>> 宿主架构 $(uname -m)，使用 ${IMAGE_BASE}:${SUFFIX}"
docker tag "${IMAGE_BASE}:${SUFFIX}" "${IMAGE_BASE}:latest"
# 覆盖 compose 中的默认镜像名，确保使用当前架构的标签
export IMAGE_NAME="${IMAGE_BASE}:latest"

if [ ! -f .env ]; then
    echo "警告：当前目录缺少 .env，LLM/ASR 配置可能为空（可参考 .env.example）" >&2
fi

COMPOSE="docker compose"
docker compose version >/dev/null 2>&1 || COMPOSE="docker-compose"

# 必须强制重建：compose 只按镜像名判断是否需重建，
# 重新 tag :latest 或仅修改 .env 都不会触发容器重建，会导致新配置/新镜像不生效
$COMPOSE up -d --force-recreate --remove-orphans
$COMPOSE ps
