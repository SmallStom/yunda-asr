"""语音分段器：VAD 只保留有人说话的片段，控制段长，并保留原始时间戳.

设计目标：
1. 检测语音区间，丢弃静音/无语音片段
2. 把相邻语音合并，再按最大段长在低能量点切开
3. 每个片段保留相对于原始音频的 start/end（秒）
4. 提供带时间戳的输出（JSON / SRT / 文本）

VAD 采用自适应能量阈值，不依赖 torch / silero，部署轻量。
如果现场噪声复杂，可以替换 detect_speech() 为 silero-vad，接口保持不变。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from src.logging_config import get_logger


logger = get_logger(__name__)


@dataclass
class SpeechSegment:
    """一段语音在原始音频中的位置."""

    start: float
    end: float
    audio: Optional[np.ndarray] = None

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class TimedTranscript:
    """带时间戳的识别结果."""

    start: float
    end: float
    text: str

    def to_dict(self) -> dict:
        return {"start": round(self.start, 3), "end": round(self.end, 3), "text": self.text}


def _frame_db(y: np.ndarray, sr: int, frame_ms: int = 20, hop_ms: int = 20) -> np.ndarray:
    """逐帧 RMS(dB)。使用非重叠分帧，避免长音频上的跨步拷贝开销。"""
    frame = max(1, int(sr * frame_ms / 1000))
    if y.size < frame:
        y = np.pad(y, (0, frame - y.size))
    n = y.size // frame
    frames = y[: n * frame].reshape(n, frame).astype(np.float64)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-10)
    return 20.0 * np.log10(rms + 1e-8)


def _median_filter(mask: np.ndarray, k: int = 5) -> np.ndarray:
    """对布尔序列做中值滤波，去掉毛刺。"""
    if k <= 1 or mask.size == 0:
        return mask
    pad = k // 2
    padded = np.pad(mask.astype(np.int8), (pad, pad), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, k)
    return windows.sum(axis=1) >= (k // 2 + 1)


def _runs(mask: np.ndarray) -> List[tuple[int, int]]:
    """返回连续 True 的 [start, end) 区间。"""
    if mask.size == 0:
        return []
    edges = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0]
    return list(zip(starts.tolist(), ends.tolist()))


class SpeechSegmenter:
    """自适应能量 VAD + 定长切分。"""

    def __init__(
        self,
        frame_ms: int = 20,
        hop_ms: int = 20,
        min_speech_ms: int = 200,
        min_silence_ms: int = 300,
        threshold_db: Optional[float] = None,
        pad_ms: int = 150,
        max_seg_s: float = 120.0,
        min_seg_s: float = 10.0,
        max_gap_s: float = 2.0,
        split_search_s: float = 5.0,
    ):
        self.frame_ms = frame_ms
        self.hop_ms = hop_ms
        self.min_speech_ms = min_speech_ms
        self.min_silence_ms = min_silence_ms
        self.threshold_db = threshold_db
        self.pad_ms = pad_ms
        self.max_seg_s = max_seg_s
        self.min_seg_s = min_seg_s
        self.max_gap_s = max_gap_s
        self.split_search_s = split_search_s

    # ---------- VAD ----------
    def detect_speech(self, y: np.ndarray, sr: int) -> List[tuple[float, float]]:
        """返回语音区间列表 [(start_s, end_s), ...]，已丢弃静音。"""
        if y.size == 0:
            return []
        y = np.asarray(y, dtype=np.float32)
        y = y / (np.max(np.abs(y)) + 1e-8)

        db = _frame_db(y, sr, self.frame_ms, self.hop_ms)
        if db.size == 0:
            logger.warning("VAD跳过：音频过短", extra={"samples": int(y.size), "sr": sr})
            return []

        # 自适应阈值：噪声底 + 10dB，且不低于绝对下限
        noise_floor = float(np.percentile(db, 20))
        threshold = self.threshold_db if self.threshold_db is not None else max(noise_floor + 10.0, -50.0)
        mask = db > threshold
        logger.debug(
            "VAD阈值",
            extra={
                "noise_floor_db": round(noise_floor, 2),
                "threshold_db": round(threshold, 2),
                "frames": int(db.size),
                "frame_ms": self.frame_ms,
            },
        )

        mask = _median_filter(mask, k=5)

        hop_s = self.frame_ms / 1000.0
        min_speech_frames = max(1, int(self.min_speech_ms / 1000.0 / hop_s))
        min_silence_frames = max(1, int(self.min_silence_ms / 1000.0 / hop_s))

        # 合并短静音：填充长度 < min_silence_frames 的 False 段
        runs = _runs(mask)
        for (s1, e1), (s2, _) in zip(runs, runs[1:]):
            if s2 - e1 < min_silence_frames:
                mask[e1:s2] = True

        # 删除过短语音
        for s, e in _runs(mask):
            if e - s < min_speech_frames:
                mask[s:e] = False

        intervals = [(s * hop_s, e * hop_s) for s, e in _runs(mask)]
        logger.debug("VAD检测到语音区间", extra={"intervals": len(intervals)})
        return intervals

    # ---------- 切分 ----------
    def segment(self, y: np.ndarray, sr: int) -> List[SpeechSegment]:
        """检测语音并切分为不超过 max_seg_s 的片段（只在低能量点切）。

        规则：
        - 只保留 VAD 判定为语音的区间，长静音直接丢弃
        - 相邻语音间隔 <= max_gap_s 时合并进同一段（保留说话中的自然停顿）
        - 单段超过 max_seg_s 时，在目标点附近最低能量处切开
        """
        y = np.asarray(y, dtype=np.float32)
        intervals = self.detect_speech(y, sr)
        if not intervals:
            return []

        pad = self.pad_ms / 1000.0
        total_s = y.size / sr

        # 1. 加保护边距后，按 max_gap_s / max_seg_s 分组成段
        groups: List[tuple[float, float]] = []
        cur_start: Optional[float] = None
        cur_end: Optional[float] = None
        for s, e in intervals:
            s = max(0.0, s - pad)
            e = min(total_s, e + pad)
            if cur_start is None:
                cur_start, cur_end = s, e
            elif s - cur_end <= self.max_gap_s and e - cur_start <= self.max_seg_s:
                cur_end = e
            else:
                groups.append((cur_start, cur_end))
                cur_start, cur_end = s, e
        if cur_start is not None:
            groups.append((cur_start, cur_end))

        # 2. 超过 max_seg_s 的组在低能量点切开
        db = _frame_db(y, sr, self.frame_ms, self.hop_ms)
        hop_s = self.frame_ms / 1000.0
        segments: List[SpeechSegment] = []
        for start, end in groups:
            pieces: List[tuple[float, float]] = []
            cur = start
            while end - cur > self.max_seg_s:
                target = cur + self.max_seg_s
                left = max(cur + 1.0, target - self.split_search_s)
                right = min(end - 1.0, target + self.split_search_s)
                i0 = max(0, int(left / hop_s))
                i1 = min(db.size, int(right / hop_s))
                cut = (i0 + int(np.argmin(db[i0:i1]))) * hop_s if i1 > i0 else target
                cut = min(max(cut, cur + 1.0), end - 1.0)
                pieces.append((cur, cut))
                cur = cut
            pieces.append((cur, end))

            # 尾部太短时并入前一块（只针对切分产生的尾巴）
            if len(pieces) > 1 and pieces[-1][1] - pieces[-1][0] < self.min_seg_s:
                pieces[-2] = (pieces[-2][0], pieces[-1][1])
                pieces.pop()

            for s, e in pieces:
                segments.append(SpeechSegment(s, e))

        for seg in segments:
            i0 = int(seg.start * sr)
            i1 = int(seg.end * sr)
            seg.audio = y[i0:i1]

        total_seconds = y.size / sr if sr else 0.0
        speech_seconds = sum(s.duration for s in segments)
        logger.info(
            "语音分段完成",
            extra={
                "total_seconds": round(total_seconds, 2),
                "speech_seconds": round(speech_seconds, 2),
                "speech_ratio": round(speech_seconds / total_seconds, 3) if total_seconds else 0,
                "segments": len(segments),
                "max_seg_s": self.max_seg_s,
                "max_gap_s": self.max_gap_s,
            },
        )
        if not segments:
            logger.warning("未检测到语音", extra={"total_seconds": round(total_seconds, 2)})
        for i, seg in enumerate(segments):
            logger.debug(
                "语音片段",
                extra={
                    "index": i,
                    "start_s": round(seg.start, 2),
                    "end_s": round(seg.end, 2),
                    "duration_s": round(seg.duration, 2),
                },
            )
        return segments

    def segment_file(self, path: str | Path) -> tuple[List[SpeechSegment], np.ndarray, int]:
        """读取音频并分段。WAV 走标准库，其他格式依次尝试 soundfile / PyAV / librosa。"""
        y, sr = load_audio(str(path), target_sr=16000)
        logger.info(
            "音频加载完成",
            extra={"file": Path(path).name, "duration_s": round(y.size / sr, 2), "sr": sr},
        )
        return self.segment(y, sr), y, sr


def load_audio(path: str, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    """轻量音频读取：soundfile 优先，WAV 回退标准库，再回退 PyAV / librosa。"""
    y: Optional[np.ndarray] = None
    sr = target_sr
    decoder = "soundfile"

    try:
        import soundfile as sf

        y, sr = sf.read(path, dtype="float32", always_2d=False)
    except Exception:
        y = None

    if y is None and str(path).lower().endswith(".wav"):
        decoder = "wave"
        try:
            import wave

            with wave.open(str(path), "rb") as w:
                sr = w.getframerate()
                channels = w.getnchannels()
                width = w.getsampwidth()
                raw = w.readframes(w.getnframes())
            if width == 2:
                y = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
            elif width == 4:
                y = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
            elif width == 1:
                y = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
            else:
                raise ValueError(f"unsupported wav sample width: {width}")
            if channels > 1:
                y = y.reshape(-1, channels).mean(axis=1)
        except Exception as exc:
            logger.debug("WAV解码失败，尝试其他解码器", extra={"file": Path(path).name, "error": str(exc)})
            y = None

    if y is None:
        decoder = "pyav"
        try:
            import av

            container = av.open(path)
            stream = container.streams.audio[0]
            resampler = av.AudioResampler(format="flt", layout="mono", rate=target_sr)
            chunks = []
            for frame in container.decode(stream):
                for out in resampler.resample(frame):
                    chunks.append(out.to_ndarray().reshape(-1))
            for out in resampler.resample(None):
                chunks.append(out.to_ndarray().reshape(-1))
            container.close()
            y = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
            sr = target_sr
        except Exception:
            decoder = "librosa"
            import librosa

            y, sr = librosa.load(path, sr=target_sr, mono=True)

    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != target_sr:
        orig_sr = sr
        try:
            import soxr

            y = soxr.resample(y, sr, target_sr).astype(np.float32)
        except Exception:
            n = int(round(len(y) * target_sr / sr))
            y = np.interp(np.linspace(0, len(y) - 1, n), np.arange(len(y)), y).astype(np.float32)
        sr = target_sr
        logger.info("音频重采样完成", extra={"file": Path(path).name, "from_sr": orig_sr, "to_sr": target_sr})

    logger.info(
        "音频解码完成",
        extra={
            "file": Path(path).name,
            "decoder": decoder,
            "duration_s": round(y.size / sr, 2) if sr else 0,
            "sr": sr,
        },
    )
    return y, int(sr)


# ---------- 时间戳输出 ----------
def _fmt_srt_time(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _fmt_hms(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def merge_timed_transcripts(items: Sequence[TimedTranscript]) -> str:
    """按顺序合并文本；中文直接拼接，英文补空格。"""
    parts: List[str] = []
    for it in items:
        text = (it.text or "").strip()
        if not text:
            continue
        if parts and text[:1].isascii() and parts[-1][-1:].isascii():
            parts.append(" ")
        parts.append(text)
    return "".join(parts).strip()


def to_srt(items: Sequence[TimedTranscript]) -> str:
    lines: List[str] = []
    for i, it in enumerate(items, 1):
        lines.append(str(i))
        lines.append(f"{_fmt_srt_time(it.start)} --> {_fmt_srt_time(it.end)}")
        lines.append(it.text.strip())
        lines.append("")
    return "\n".join(lines)


def to_text_with_time(items: Sequence[TimedTranscript]) -> str:
    return "\n".join(f"[{_fmt_hms(it.start)} - {_fmt_hms(it.end)}] {it.text.strip()}" for it in items)
