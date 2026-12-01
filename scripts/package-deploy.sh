#!/usr/bin/env bash
# 刷新 deploy/ 交付目录中的数据、提示词与脚本（不处理镜像包与 .env 内容）
# 用法：bash scripts/package-deploy.sh
set -euo pipefail

cd "$(dirname "$0")/.."
DEST="${DEST:-deploy}"

mkdir -p "${DEST}/src"

# 数据：排除仅评测使用的 asr_testset
rm -rf "${DEST}/data"
cp -a data "${DEST}/data"
rm -rf "${DEST}/data/asr_testset"

# 提示词
rm -rf "${DEST}/src/prompts"
cp -a src/prompts "${DEST}/src/prompts"

# .env：不存在时从仓库根复制，已存在则保留现场配置
if [ ! -f "${DEST}/.env" ]; then
    cp -f .env "${DEST}/.env"
    echo "已复制 .env，请按现场环境确认后再交付"
fi

echo "deploy/ 已刷新"
echo "镜像包：bash scripts/build-images.sh 会输出到 deploy/"
