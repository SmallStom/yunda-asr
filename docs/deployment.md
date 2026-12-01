# ASR 后处理纠错服务部署文档

## 1. 环境要求

- Python >= 3.9（推荐 3.11）
- 可选：Docker / Docker Compose
- 服务器架构：x86_64（amd64）与 ARM64（arm64，如鲲鹏/飞腾等）均支持
- 内网可访问的 LLM 服务（OpenAI 兼容接口）
- 可选：Dify（用于 Prompt/热词/知识库管理）

## 2. 本地直接部署

### 2.1 安装依赖

```bash
cd asr
pip install -e .
```

如果需要音频处理能力：

```bash
pip install -e ".[audio]"
```

### 2.2 配置环境变量

复制 `.env.example` 为 `.env`，并根据实际情况修改：

```bash
cp .env.example .env
```

关键配置项：

| 变量 | 说明 | 默认值 |
|---|---|---|
| `LLM_BASE_URL` | LLM OpenAI 兼容接口地址 | `http://192.168.1.119:8012/v1` |
| `LLM_MODEL` | LLM 模型名 | `Qwen3.6-27B` |
| `LLM_PROMPT_VERSION` | 默认 Prompt 版本 | `v2` |
| `API_HOST` | API 服务监听地址 | `0.0.0.0` |
| `API_PORT` | API 服务端口 | `8000` |
| `API_KEY` | 可选的 API Key 鉴权 | 空（不鉴权） |

### 2.3 启动服务

```bash
python scripts/start_api.py
```

服务启动后访问：

- API 文档：`http://localhost:8000/docs`
- 健康检查：`http://localhost:8000/health`

### 2.4 测试纠错接口

```bash
curl -X POST "http://localhost:8000/api/v1/correct" \
  -H "Content-Type: application/json" \
  -d '{"text": "十八号道差开通反位，信号好了", "layers": [1, 2, 3]}'
```

## 3. Docker 部署

### 3.1 构建并启动

```bash
docker-compose up -d --build
```

### 3.2 查看日志

```bash
docker-compose logs -f asr-correction
```

### 3.3 停止服务

```bash
docker-compose down
```

### 3.4 修改 .env 后如何生效

`env_file` 只在容器创建时注入环境变量，`docker compose restart` 不会重新读取 `.env`。修改后执行 `docker compose up -d`，Compose 检测到服务配置变化会自动重建容器：

```bash
docker compose up -d
# 或者直接重跑部署脚本
bash deploy/deploy.sh
```

排查配置未生效：

```bash
docker compose config | grep LLM_BASE_URL      # 确认 compose 解析到的值
docker exec railway-asr-correction printenv | grep LLM_BASE_URL   # 确认容器进程实际拿到的值
curl -s http://localhost:${HOST_PORT:-8000}/api/v1/config          # 确认服务生效的配置
```

若 `docker compose config` 的值不对，说明当前目录的 `.env` 不是你在改的那个文件；若容器内值不对但 config 正确，说明容器没有重建（检查 `up` 输出中的 Recreate 字样及容器名/端口冲突）。

## 4. 多架构部署（x86_64 / ARM64）

本服务同时支持 x86_64（amd64）与 ARM64（arm64）服务器，代码与 Dockerfile 无需按架构区分。

### 4.1 依赖兼容性说明

- 基础镜像 `python:3.12-slim-bookworm` 为官方多架构镜像，amd64 / arm64 均可直接拉取。
- 核心依赖（fastapi、httpx、rapidfuzz、pandas、numpy、librosa 等）在 PyPI 均提供 aarch64 预编译 wheel，ARM 服务器可直接安装，无需编译环境。
- 降噪依赖 torch：自 2.3 起 PyPI 官方提供 linux/aarch64 预编译 wheel（`pyproject.toml` 已约束 `torch>=2.3`），ARM 上直接安装。
- 降级策略：`audio`/`dify` 安装失败会直接中断构建（避免音频能力缺失却显示“构建成功”）；仅 `denoise`（deepfilternet/torch）在目标架构不可用时降级，构建日志输出 WARNING，服务仍可启动，仅损失降噪能力。
- 32 位 ARM（armv7）不在 torch 官方支持范围内，构建时会自动降级为基础依赖。

### 4.2 查看服务器架构

```bash
uname -m
# x86_64  -> amd64
# aarch64 -> arm64
```

### 4.3 同架构构建（推荐）

在与目标服务器相同架构的机器（或目标服务器本身）上构建，Docker 自动匹配宿主机架构，x86 与 ARM 操作完全相同：

```bash
docker-compose up -d --build
```

### 4.4 生成交付目录 deploy/ 与离线镜像包

仓库里的 `deploy/` 就是最终交付目录：

```text
deploy/
├── docker-compose.yaml   # 离线部署专用 compose（无 build，镜像来自离线包）
├── deploy.sh             # 一键部署脚本
├── .env                  # 现场配置（不入库）
├── .env.example          # 配置模板（占位符）
├── data/              # 运行时数据（随系统同步，已排除评测集）
├── src/prompts/       # 提示词版本（随系统同步）
└── railway-asr-correction-multiarch.tar.gz   # 镜像包
```

修改了代码、热词或提示词后，先同步内容（`.env` 已存在则保留）：

```bash
bash scripts/package-deploy.sh
```

再构建双架构镜像包，产物直接写入 `deploy/`：

```bash
# 一次性准备 QEMU 模拟器（跨架构构建必需，已安装可跳过；国内可给镜像加加速前缀）
docker run --privileged --rm tonistiigi/binfmt --install arm64

bash scripts/build-images.sh
# 可覆盖：IMAGE_BASE=xxx OUTPUT=xxx.tar.gz bash scripts/build-images.sh
```

之后重建镜像时，只替换 `deploy/` 里的 tar 包即可，其余文件不动。

`docker save` 无法携带多架构 manifest，因此离线包内同时存放 `amd64` 与 `arm64` 两个标签，由部署脚本按宿主架构选择。

### 4.5 目标服务器离线部署

把整个 `deploy/` 目录拷贝到服务器，进入该目录执行：

```bash
bash deploy.sh
```

脚本流程：自动查找同目录唯一的 `*.tar.gz` → `docker load` 导入 → `uname -m` 判定 `amd64/arm64` → 打 `:latest` 标签 → 导出 `IMAGE_NAME` 覆盖 compose 默认值 → `docker compose up -d`。

说明：

- 目录内只允许有一个 `*.tar.gz`；若有多个，用 `bash deploy.sh <镜像包>` 显式指定。
- compose 文件名支持 `docker-compose.yaml`、`docker-compose.yml`，也兼容 `compose.yml`/`compose.yaml`。
- `data/` 与 `src/prompts/` 会挂载进容器覆盖镜像内同名目录，必须随目录一起拷贝；修改 `.env` 后重新执行 `bash deploy.sh`。

部署后验证：

```bash
docker image inspect railway-asr-correction:latest --format '{{.Architecture}}'
docker compose ps
curl -s http://localhost:${HOST_PORT:-8000}/api/v1/config
```

### 4.6 私有镜像仓库方式（联网环境推荐）

```bash
docker buildx build \
    --platform linux/amd64,linux/arm64 \
    -t your-registry/railway-asr-correction:latest \
    --push .
```

推送后，x86 与 ARM 服务器执行 `docker-compose up -d` 会自动拉取匹配当前架构的镜像。

### 4.7 在 ARM 服务器上强制运行 x86 镜像（应急，不推荐）

已有 amd64 镜像且无法重建时，可在 `docker-compose.yml` 中取消 `platform: linux/amd64` 的注释，通过 QEMU 模拟运行。性能有明显损耗，仅作应急手段。

## 5. 热词推送到上游 ASR

当前 `/api/v1/hotwords/push-to-asr` 仅生成 ASR 可用的热词格式，具体推送需根据上游 ASR 协议实现。

示例返回：

```json
{
  "status": "prepared",
  "count": 874,
  "payload": {
    "hotwords": ["30kPa单阀缓解量", "6502电气集中联锁"],
    "categories": {
      "default": ["30kPa单阀缓解量"],
      "locomotives": ["DF11G型内燃机车"]
    }
  }
}
```

## 6. 生产建议

- 建议设置 `API_KEY` 进行基础鉴权。
- 建议配置反向代理（Nginx）并启用 HTTPS。
- 建议通过日志收集器采集 JSON 日志。
- 建议定期备份 `data/lexicon/hotwords.json` 和 `src/prompts/`。
