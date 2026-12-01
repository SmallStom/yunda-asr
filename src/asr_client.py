"""ASR 客户端：调用语音转文本服务.

支持 OpenAI 兼容的 /v1/audio/transcriptions 接口，
可对接 Qwen3-ASR (vLLM)、VibeVoice 等本地部署的 ASR 服务。
"""

import base64
import json
import os
import tempfile
import time
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import httpx

from src.audio_segmenter import (
    SpeechSegmenter,
    TimedTranscript,
    load_audio,
    merge_timed_transcripts,
    to_srt,
    to_text_with_time,
)
from src.config import get_settings
from src.logging_config import get_logger


logger = get_logger(__name__)


@dataclass
class SegmentedTranscription:
    """带时间戳的分段转写结果."""

    text: str
    segments: List[TimedTranscript]
    srt: str
    timestamped_text: str
    speech_seconds: float
    total_seconds: float
    load_seconds: float = 0.0
    mode: str = "segmented"  # direct: 短音频直连；segmented: 长音频切分
    segment_concurrency: int = 1
    failed_segments: int = 0


class ASRClient:
    """ASR 客户端（OpenAI 兼容接口）."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout: float = 120.0,
        segment_concurrency: Optional[int] = None,
        segment_threshold_s: Optional[float] = None,
        max_seg_s: Optional[float] = None,
    ):
        settings = get_settings()
        self.base_url = (
            base_url
            or os.getenv("ASR_BASE_URL")
            or settings.qwen3_asr_base_url
        ).rstrip("/")
        self.api_key = api_key or os.getenv("ASR_API_KEY") or settings.qwen3_asr_api_key
        self.model = model or os.getenv("ASR_MODEL") or settings.qwen3_asr_model
        self.timeout = timeout
        self.segment_concurrency = max(1, int(segment_concurrency or settings.asr_segment_concurrency))
        self.segment_threshold_s = float(
            segment_threshold_s if segment_threshold_s is not None else settings.asr_segment_threshold_s
        )
        self.max_seg_s = float(max_seg_s or settings.asr_max_seg_s)

    MIME_TYPES = {
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
        ".webm": "audio/webm",
        ".ogg": "audio/ogg",
        ".flac": "audio/flac",
        ".m4a": "audio/mp4",
    }

    def transcribe(self, audio_path: str | Path, hotwords: Optional[List[str]] = None) -> str:
        """将音频文件转为文本.

        Args:
            audio_path: 音频文件路径（wav/mp3/flac 等）。
            hotwords: 热词列表。传入时走 chat/completions 的 system context
                （该 vLLM 部署下 /v1/audio/transcriptions 的 prompt 参数不生效）。

        Returns:
            识别出的文本。
        """
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"音频文件不存在: {audio_path}")

        if hotwords:
            return self._transcribe_with_context(audio_path, hotwords)

        url = f"{self.base_url}/v1/audio/transcriptions"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        file_mb = round(audio_path.stat().st_size / 1024 / 1024, 2)

        with open(audio_path, "rb") as f:
            files = {"file": (audio_path.name, f, "audio/wav")}
            data = {
                "model": self.model,
                "response_format": "text",
            }

            logger.info(
                "ASR转写",
                extra={"url": url, "model": self.model, "file": audio_path.name, "file_mb": file_mb},
            )

            start = time.perf_counter()
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    resp = client.post(url, headers=headers, files=files, data=data)
                    resp.raise_for_status()
            except Exception as exc:
                logger.exception(
                    "ASR转写失败",
                    extra={
                        "url": url,
                        "file": audio_path.name,
                        "file_mb": file_mb,
                        "latency_ms": round((time.perf_counter() - start) * 1000, 1),
                        "error": str(exc),
                    },
                )
                raise
            latency = (time.perf_counter() - start) * 1000

            text = resp.text.strip()
            # 某些 ASR 服务忽略 response_format=text，返回 JSON，需要提取 text 字段
            if text.startswith("{"):
                try:
                    data = json.loads(text)
                    if isinstance(data, dict) and "text" in data:
                        text = data["text"].strip()
                except json.JSONDecodeError:
                    pass  # 不是合法 JSON，按纯文本处理
            logger.info(
                "ASR识别完成",
                extra={
                    "file": audio_path.name,
                    "latency_ms": round(latency, 1),
                    "text_len": len(text),
                    "status_code": resp.status_code,
                },
            )
            return text

    def _transcribe_with_context(
        self,
        audio_path: Path,
        hotwords: List[str],
        max_tokens: int = 8192,
    ) -> str:
        """通过 chat/completions 的 system context 传入热词后转写."""
        url = f"{self.base_url}/v1/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}"}

        mime = self.MIME_TYPES.get(audio_path.suffix.lower(), "audio/wav")
        audio_b64 = base64.b64encode(audio_path.read_bytes()).decode("utf-8")
        data_url = f"data:{mime};base64,{audio_b64}"

        messages = []
        if hotwords:
            context = "铁路车站行车作业录音，可能出现的术语：" + "、".join(hotwords) + "。"
            messages.append({"role": "system", "content": context})
        messages.append(
            {
                "role": "user",
                "content": [{"type": "audio_url", "audio_url": {"url": data_url}}],
            }
        )
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }

        logger.info(
            "ASR带上下文转写",
            extra={
                "url": url,
                "model": self.model,
                "file": audio_path.name,
                "file_mb": round(audio_path.stat().st_size / 1024 / 1024, 2),
                "hotwords": len(hotwords),
                "max_tokens": max_tokens,
            },
        )

        start = time.perf_counter()
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
        except Exception as exc:
            logger.exception(
                "ASR带上下文转写失败",
                extra={
                    "url": url,
                    "file": audio_path.name,
                    "latency_ms": round((time.perf_counter() - start) * 1000, 1),
                    "error": str(exc),
                },
            )
            raise
        latency = (time.perf_counter() - start) * 1000

        content = resp.json()["choices"][0]["message"]["content"]
        text = self._extract_asr_text(content)
        logger.info(
            "ASR识别完成",
            extra={
                "file": audio_path.name,
                "latency_ms": round(latency, 1),
                "text_len": len(text),
                "status_code": resp.status_code,
            },
        )
        return text

    def transcribe_segmented(
        self,
        audio_path: str | Path,
        hotwords: Optional[List[str]] = None,
        max_seg_s: Optional[float] = None,
        min_seg_s: float = 10.0,
        max_gap_s: float = 2.0,
        segment_concurrency: Optional[int] = None,
        segment_threshold_s: Optional[float] = None,
    ) -> SegmentedTranscription:
        """短音频直连；长音频 VAD 切分后按并发上限识别，结果按时间戳顺序组装.

        Args:
            audio_path: 音频文件。
            hotwords: 热词，每段都通过 chat system 注入。
            max_seg_s: 单段最大秒数，超过在低能量点切。
            min_seg_s: 切分后尾段最短秒数。
            max_gap_s: 相邻语音间隔小于该值时合并为一段。
            segment_concurrency: 分段并发数，默认读 ASR_SEGMENT_CONCURRENCY。
            segment_threshold_s: 超过该秒数才切分，默认读 ASR_SEGMENT_THRESHOLD_S。
        """
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"音频文件不存在: {audio_path}")

        concurrency = max(1, int(segment_concurrency or self.segment_concurrency))
        threshold = float(
            segment_threshold_s if segment_threshold_s is not None else self.segment_threshold_s
        )
        max_seg = float(max_seg_s or self.max_seg_s)

        started = time.perf_counter()
        logger.info(
            "ASR分段开始",
            extra={
                "file": audio_path.name,
                "file_mb": round(audio_path.stat().st_size / 1024 / 1024, 2),
                "hotwords": len(hotwords or []),
                "threshold_s": threshold,
                "max_seg_s": max_seg,
                "min_seg_s": min_seg_s,
                "max_gap_s": max_gap_s,
                "concurrency": concurrency,
            },
        )

        load_start = time.perf_counter()
        y, sr = load_audio(str(audio_path), target_sr=16000)
        load_seconds = time.perf_counter() - load_start
        total_seconds = y.size / sr if sr else 0.0

        # 短音频直连：一次请求，不再 VAD 切分
        if total_seconds <= threshold:
            text = self._fix_repetitions(self._transcribe_direct(audio_path, hotwords, total_seconds))
            items = [TimedTranscript(0.0, total_seconds, text)] if text else []
            merged = merge_timed_transcripts(items)
            elapsed = time.perf_counter() - started
            logger.info(
                "ASR短音频直连完成",
                extra={
                    "file": audio_path.name,
                    "mode": "direct",
                    "total_seconds": round(total_seconds, 2),
                    "text_chars": len(merged),
                    "elapsed_s": round(elapsed, 2),
                    "load_s": round(load_seconds, 3),
                    "realtime_factor": round(elapsed / total_seconds, 4) if total_seconds else None,
                },
            )
            if not merged:
                logger.warning("ASR直连：结果为空", extra={"file": audio_path.name})
            return SegmentedTranscription(
                text=merged,
                segments=items,
                srt=to_srt(items),
                timestamped_text=to_text_with_time(items),
                speech_seconds=total_seconds,
                total_seconds=total_seconds,
                load_seconds=load_seconds,
                mode="direct",
                segment_concurrency=1,
                failed_segments=0,
            )

        segmenter = SpeechSegmenter(
            max_seg_s=max_seg,
            min_seg_s=min_seg_s,
            max_gap_s=max_gap_s,
        )
        speech_segments = segmenter.segment(y, sr)
        speech_seconds = sum(s.duration for s in speech_segments)

        logger.info(
            "ASR分段计划",
            extra={
                "file": audio_path.name,
                "mode": "segmented",
                "total_seconds": round(total_seconds, 2),
                "speech_seconds": round(speech_seconds, 2),
                "speech_ratio": round(speech_seconds / total_seconds, 3) if total_seconds else 0,
                "segments": len(speech_segments),
                "concurrency": concurrency,
                "load_s": round(load_seconds, 3),
            },
        )
        if not speech_segments:
            logger.warning("ASR分段：未检测到语音", extra={"file": audio_path.name})
            return SegmentedTranscription(
                text="",
                segments=[],
                srt="",
                timestamped_text="",
                speech_seconds=0.0,
                total_seconds=total_seconds,
                load_seconds=load_seconds,
                mode="segmented",
                segment_concurrency=concurrency,
                failed_segments=0,
            )

        results: List[Optional[TimedTranscript]] = [None] * len(speech_segments)
        failed = 0

        def run_segment(index: int, seg, seg_path: Path) -> Tuple[int, Optional[TimedTranscript], Optional[Exception]]:
            max_tokens = min(4096, max(256, int(seg.duration * 8)))
            seg_start = time.perf_counter()
            try:
                raw_text = self._transcribe_with_context(
                    seg_path,
                    hotwords or [],
                    max_tokens=max_tokens,
                )
                text = self._fix_repetitions(raw_text)
                seg_elapsed = time.perf_counter() - seg_start
                logger.info(
                    "ASR片段识别完成",
                    extra={
                        "index": index,
                        "start_s": round(seg.start, 2),
                        "end_s": round(seg.end, 2),
                        "duration_s": round(seg.duration, 2),
                        "latency_s": round(seg_elapsed, 2),
                        "max_tokens": max_tokens,
                        "raw_chars": len(raw_text),
                        "text_chars": len(text),
                        "kept": bool(text),
                    },
                )
                if len(raw_text) != len(text):
                    logger.warning(
                        "复读输出已压缩",
                        extra={
                            "index": index,
                            "start_s": round(seg.start, 2),
                            "raw_chars": len(raw_text),
                            "fixed_chars": len(text),
                        },
                    )
                item = TimedTranscript(seg.start, seg.end, text) if text else None
                return index, item, None
            except Exception as exc:
                return index, None, exc

        with tempfile.TemporaryDirectory() as tmpdir:
            tasks = []
            for i, seg in enumerate(speech_segments):
                if seg.audio is None or seg.audio.size == 0:
                    logger.debug("跳过空片段", extra={"index": i, "start_s": round(seg.start, 2)})
                    continue
                seg_path = Path(tmpdir) / f"seg_{i:04d}.wav"
                self._write_wav(seg_path, seg.audio, sr)
                tasks.append((i, seg, seg_path))

            # ThreadPoolExecutor 的队列语义：最多 concurrency 个在跑，完成一个立即补下一个
            with ThreadPoolExecutor(max_workers=concurrency) as executor:
                futures = {
                    executor.submit(run_segment, i, seg, seg_path): i
                    for i, seg, seg_path in tasks
                }
                for future in as_completed(futures):
                    index = futures[future]
                    try:
                        idx, item, exc = future.result()
                    except Exception as exc:
                        failed += 1
                        logger.exception("ASR片段识别失败", extra={"index": index, "error": str(exc)})
                        continue
                    if exc is not None:
                        failed += 1
                        logger.error(
                            "ASR片段识别失败",
                            exc_info=exc,
                            extra={"index": idx, "error": str(exc)},
                        )
                    else:
                        results[idx] = item

        # 关键：按原始分段顺序组装，不能按完成顺序
        items = [item for item in results if item is not None]
        items.sort(key=lambda t: t.start)

        merged = merge_timed_transcripts(items)
        elapsed = time.perf_counter() - started
        logger.info(
            "ASR分段识别完成",
            extra={
                "file": audio_path.name,
                "mode": "segmented",
                "segments_detected": len(speech_segments),
                "segments_kept": len(items),
                "failed_segments": failed,
                "concurrency": concurrency,
                "speech_seconds": round(speech_seconds, 2),
                "total_seconds": round(total_seconds, 2),
                "text_chars": len(merged),
                "elapsed_s": round(elapsed, 2),
                "load_s": round(load_seconds, 3),
                "realtime_factor": round(elapsed / total_seconds, 4) if total_seconds else None,
            },
        )
        if not merged:
            logger.warning("ASR分段：结果为空", extra={"file": audio_path.name})

        return SegmentedTranscription(
            text=merged,
            segments=items,
            srt=to_srt(items),
            timestamped_text=to_text_with_time(items),
            speech_seconds=speech_seconds,
            total_seconds=total_seconds,
            load_seconds=load_seconds,
            mode="segmented",
            segment_concurrency=concurrency,
            failed_segments=failed,
        )

    def _transcribe_direct(
        self,
        audio_path: Path,
        hotwords: Optional[List[str]],
        duration_s: float,
    ) -> str:
        """短音频直连：有热词走 chat，无热词走 transcriptions."""
        if hotwords:
            max_tokens = min(4096, max(256, int(duration_s * 8)))
            return self._transcribe_with_context(audio_path, hotwords, max_tokens=max_tokens)
        return self.transcribe(audio_path)

    @staticmethod
    def _write_wav(path: Path, y, sr: int = 16000) -> None:
        """把 float32 波形写成 16bit 单声道 WAV（不依赖 soundfile）."""
        import numpy as np

        pcm = np.clip(np.asarray(y, dtype=np.float32), -1.0, 1.0)
        pcm = (pcm * 32767.0).astype("<i2").tobytes()
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes(pcm)

    @staticmethod
    def _fix_repetitions(text: str, threshold: int = 20) -> str:
        """压缩模型在长音/噪声上的复读输出（官方 detect_and_fix_repetitions 简化版）."""
        if not text:
            return text

        def fix_char(s: str) -> str:
            out, i, n = [], 0, len(s)
            while i < n:
                j = i + 1
                while j < n and s[j] == s[i]:
                    j += 1
                out.append(s[i] if j - i > threshold else s[i:j])
                i = j
            return "".join(out)

        def fix_pattern(s: str) -> str:
            n = len(s)
            min_len = threshold * 2
            i, out = 0, []
            while i <= n - min_len:
                found = False
                for k in range(1, 21):
                    if i + k * threshold > n:
                        break
                    pat = s[i:i + k]
                    if all(s[i + r * k:i + (r + 1) * k] == pat for r in range(1, threshold)):
                        end = i + threshold * k
                        while end + k <= n and s[end:end + k] == pat:
                            end += k
                        out.append(pat)
                        i = end
                        found = True
                        break
                if not found:
                    out.append(s[i])
                    i += 1
            return "".join(out) + s[i:]

        return fix_pattern(fix_char(text))

    @staticmethod
    def _extract_asr_text(content: str) -> str:
        """去除 chat 模板产生的 'language Chinese<asr_text>' 前缀."""
        content = content.strip()
        marker = "<asr_text>"
        if marker in content:
            content = content.split(marker, 1)[1]
        return content.strip()
