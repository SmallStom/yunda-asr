"""日志配置.

默认输出人类可读文本日志；设置 LOG_FORMAT=json 可切换为机器可读 JSON。
所有自定义 extra 字段（file/hotwords/segments/latency_ms 等）都会附加输出。
"""

import json
import logging
import sys
from datetime import datetime
from typing import Any, Dict, Optional

from src.config import get_settings


# LogRecord 自带字段，不作为业务 extra 输出
_STANDARD_ATTRS = {
    "name", "msg", "args", "levelname", "levelno", "pathname", "filename",
    "module", "exc_info", "exc_text", "stack_info", "lineno", "funcName",
    "created", "msecs", "relativeCreated", "thread", "threadName",
    "processName", "process", "message", "asctime", "taskName",
}


def _get_extras(record: logging.LogRecord) -> Dict[str, Any]:
    return {
        key: value
        for key, value in record.__dict__.items()
        if key not in _STANDARD_ATTRS and not key.startswith("_")
    }


class TextFormatter(logging.Formatter):
    """中文人类可读格式：时间 级别 [模块] 消息 | 字段=值."""

    _LEVEL_LABELS = {
        "DEBUG": "调试",
        "INFO": "信息",
        "WARNING": "警告",
        "ERROR": "错误",
        "CRITICAL": "严重",
    }

    _LOGGER_LABELS = {
        "src.asr_client": "ASR客户端",
        "src.audio_segmenter": "语音分段",
        "src.api.routers.transcribe": "转写接口",
        "src.api.main": "API主程序",
        "src.prompt_manager": "提示词管理",
        "src.hotword_manager": "热词管理",
        "gradio_demo": "Gradio界面",
    }

    _FIELD_LABELS = {
        "file": "文件",
        "file_mb": "文件MB",
        "path": "路径",
        "method": "方法",
        "url": "地址",
        "model": "模型",
        "hotwords": "热词数",
        "segmented": "分段模式",
        "mode": "模式",
        "threshold_s": "切分阈值秒",
        "concurrency": "并发数",
        "segment_threshold_s": "切分阈值秒",
        "segment_concurrency": "分段并发数",
        "failed_segments": "失败段数",
        "max_seg_s": "最长段秒",
        "min_seg_s": "最短段秒",
        "max_gap_s": "最大间隔秒",
        "segments": "段数",
        "segments_detected": "检出段数",
        "segments_kept": "保留段数",
        "total_seconds": "总时长秒",
        "speech_seconds": "语音时长秒",
        "speech_ratio": "语音占比",
        "text_chars": "文本字数",
        "text_len": "文本长度",
        "raw_chars": "原始字数",
        "fixed_chars": "修复后字数",
        "elapsed_s": "总耗时秒",
        "realtime_factor": "实时因子",
        "index": "序号",
        "start_s": "开始秒",
        "end_s": "结束秒",
        "duration_s": "时长秒",
        "latency_s": "耗时秒",
        "latency_ms": "耗时毫秒",
        "total_latency_ms": "总耗时毫秒",
        "max_tokens": "最大token",
        "kept": "保留",
        "status_code": "状态码",
        "decoder": "解码器",
        "sr": "采样率",
        "from_sr": "原采样率",
        "to_sr": "目标采样率",
        "samples": "采样点数",
        "noise_floor_db": "噪声底dB",
        "threshold_db": "阈值dB",
        "frames": "帧数",
        "frame_ms": "帧长毫秒",
        "intervals": "区间数",
        "exceptions": "异常数",
        "error": "错误",
        "enable_denoise": "启用降噪",
        "enable_semantic": "启用语义精修",
        "semantic_mode": "语义模式",
        "layers_applied": "应用层",
        "layers": "层",
        "count": "数量",
        "original_chars": "原文字数",
        "corrected_chars": "纠错后字数",
        "changed": "有修改",
        "request_id": "请求ID",
        "trace_id": "追踪ID",
    }

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        level = self._LEVEL_LABELS.get(record.levelname, record.levelname)
        logger_name = self._LOGGER_LABELS.get(record.name, record.name)
        line = f"{ts} {level} [{logger_name}] {record.getMessage()}"

        extras = _get_extras(record)
        if extras:
            pairs = []
            for key, value in extras.items():
                label = self._FIELD_LABELS.get(key, key)
                if isinstance(value, bool):
                    text = "是" if value else "否"
                elif value is None:
                    text = "无"
                elif key == "mode" and value in ("direct", "segmented"):
                    text = "直连" if value == "direct" else "分段"
                else:
                    text = str(value)
                if " " in text:
                    text = f'"{text}"'
                pairs.append(f"{label}：{text}")
            line += " ｜ " + "，".join(pairs)

        if record.exc_info:
            line += "\n异常堆栈：\n" + self.formatException(record.exc_info)
        return line


class JSONFormatter(logging.Formatter):
    """机器可读 JSON 格式，设置 LOG_FORMAT=json 时启用."""

    def format(self, record: logging.LogRecord) -> str:
        log_entry: Dict[str, Any] = {
            "timestamp": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }
        for key, value in _get_extras(record).items():
            if key not in log_entry:
                log_entry[key] = value

        if record.exc_info:
            log_entry["exception"] = self.formatException(record.exc_info)

        return json.dumps(log_entry, ensure_ascii=False, default=str)


def setup_logging(log_level: Optional[str] = None) -> None:
    """配置根日志记录器."""
    settings = get_settings()
    level = (log_level or settings.log_level).upper()
    log_format = (getattr(settings, "log_format", "text") or "text").lower()

    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # 清除已有 handler，避免重复输出
    root_logger.handlers.clear()

    stdout_handler = logging.StreamHandler(sys.stdout)
    stdout_handler.setLevel(level)
    stdout_handler.setFormatter(JSONFormatter() if log_format == "json" else TextFormatter())
    root_logger.addHandler(stdout_handler)

    # 降低第三方库日志级别，避免重复的 HTTP 请求日志淹没业务日志
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("gradio").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """获取命名日志记录器."""
    return logging.getLogger(name)
