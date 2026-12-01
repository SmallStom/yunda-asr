#!/usr/bin/env bash
# 构建 amd64/arm64 双架构镜像，并导出为单个离线包。
# 用法：bash scripts/build-images.sh
# 可选环境变量：
#   IMAGE_BASE  镜像名，默认 railway-asr-correction
#   OUTPUT      离线包输出路径，默认 deploy/${IMAGE_BASE}-multiarch.tar.gz
set -euo pipefail

# 切到仓库根目录，保证 docker build 的上下文正确
cd "$(dirname "$0")/.."

IMAGE_BASE="${IMAGE_BASE:-railway-asr-correction}"
OUTPUT="${OUTPUT:-deploy/${IMAGE_BASE}-multiarch.tar.gz}"

if ! docker buildx version >/dev/null 2>&1; then
    echo "错误：未安装 docker buildx，无法跨架构构建" >&2
    exit 1
fi

# 跨架构构建需要 QEMU binfmt；若未安装可先执行（国内可加镜像前缀下载）：
#   docker run --privileged --rm tonistiigi/binfmt --install arm64
echo ">>> 构建 ${IMAGE_BASE}:amd64"
docker buildx build --platform linux/amd64 -t "${IMAGE_BASE}:amd64" --load .

echo ">>> 构建 ${IMAGE_BASE}:arm64"
docker buildx build --platform linux/arm64 -t "${IMAGE_BASE}:arm64" --load .

echo ">>> 导出离线包 ${OUTPUT}"
mkdir -p "$(dirname "${OUTPUT}")"
docker save "${IMAGE_BASE}:amd64" "${IMAGE_BASE}:arm64" | gzip > "${OUTPUT}"

echo "完成：${OUTPUT}"
echo "把 deploy/ 整个目录拷贝到目标服务器，执行：bash deploy.sh"
