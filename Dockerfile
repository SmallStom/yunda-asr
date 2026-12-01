# 轨道交通 ASR 后处理纠错服务 Docker 镜像
# 基础镜像为官方多架构镜像，同一 Dockerfile 同时支持 x86_64(amd64) 与 ARM64(arm64)
# 跨架构构建请使用 docker buildx --platform，详见 docs/deployment.md
# 构建阶段
FROM python:3.12-slim-bookworm AS builder

# buildx 交叉构建时自动注入目标平台；普通 docker build 时为空，按宿主机架构构建
ARG TARGETPLATFORM
ARG TARGETARCH

WORKDIR /app

# 使用国内镜像加速 apt/pip（如服务器在海外，可注释下一行或替换为其他镜像）
ARG APT_MIRROR=mirrors.tuna.tsinghua.edu.cn
ARG PIP_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple

RUN if [ -n "$APT_MIRROR" ]; then \
        sed -i "s|deb.debian.org|$APT_MIRROR|g" /etc/apt/sources.list.d/debian.sources 2>/dev/null || true; \
        sed -i "s|security.debian.org|$APT_MIRROR|g" /etc/apt/sources.list.d/debian.sources 2>/dev/null || true; \
        sed -i "s|deb.debian.org|$APT_MIRROR|g" /etc/apt/sources.list 2>/dev/null || true; \
        sed -i "s|security.debian.org|$APT_MIRROR|g" /etc/apt/sources.list 2>/dev/null || true; \
    fi

# 安装构建依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 复制依赖配置并安装
# 打印目标架构便于排查 x86/ARM 构建问题
# 安装按 extras 逐级降级：audio,dify,denoise -> audio,dify -> dify -> base
# （个别 extras 在目标架构装不上时服务仍可启动，仅损失降噪等对应能力）
COPY pyproject.toml ./
RUN echo "==> build target: TARGETPLATFORM=${TARGETPLATFORM:-auto(host)} TARGETARCH=${TARGETARCH:-auto(host)} host=$(uname -m)" && \
    pip install --no-cache-dir --upgrade pip --index-url "$PIP_INDEX" && \
    if pip install --no-cache-dir -e ".[audio,dify,denoise]" --index-url "$PIP_INDEX"; then \
        echo "==> extras installed: audio,dify,denoise"; \
    elif pip install --no-cache-dir -e ".[audio,dify]" --index-url "$PIP_INDEX"; then \
        echo "==> WARNING: denoise(deepfilternet/torch) unavailable on this arch, installed extras: audio,dify"; \
    elif pip install --no-cache-dir -e ".[dify]" --index-url "$PIP_INDEX"; then \
        echo "==> WARNING: audio/denoise unavailable on this arch, installed extras: dify"; \
    elif pip install --no-cache-dir -e "." --index-url "$PIP_INDEX"; then \
        echo "==> WARNING: only base dependencies installed"; \
    else \
        echo "==> ERROR: base dependency install failed" && exit 1; \
    fi

# 运行阶段
FROM python:3.12-slim-bookworm

WORKDIR /app

ARG APT_MIRROR=mirrors.tuna.tsinghua.edu.cn

RUN if [ -n "$APT_MIRROR" ]; then \
        sed -i "s|deb.debian.org|$APT_MIRROR|g" /etc/apt/sources.list.d/debian.sources 2>/dev/null || true; \
        sed -i "s|security.debian.org|$APT_MIRROR|g" /etc/apt/sources.list.d/debian.sources 2>/dev/null || true; \
        sed -i "s|deb.debian.org|$APT_MIRROR|g" /etc/apt/sources.list 2>/dev/null || true; \
        sed -i "s|security.debian.org|$APT_MIRROR|g" /etc/apt/sources.list 2>/dev/null || true; \
    fi

# 安装运行时依赖（ffmpeg 用于音频处理）
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# 从构建阶段复制已安装的 Python 包
COPY --from=builder /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# 复制项目代码（仅运行时所需内容，评测脚本/测试/数据集由 .dockerignore 排除）
COPY src ./src
COPY scripts/start_api.py ./scripts/start_api.py
COPY data ./data
COPY pyproject.toml ./

# 暴露端口
EXPOSE 8000

# 健康检查
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# 启动命令
CMD ["python", "scripts/start_api.py"]
