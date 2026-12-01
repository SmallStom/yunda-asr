"""语音转文本并纠错 API 路由.

完整链路：上传音频 -> [可选降噪] -> ASR -> 四级纠错 -> 输出纠错文本
"""

import tempfile
import time
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, Depends, File, Form, UploadFile

from src.api.dependencies import get_pipeline, verify_api_key
from src.asr_client import ASRClient
from src.logging_config import get_logger


router = APIRouter(prefix="/api/v1", tags=["transcribe"])
logger = get_logger(__name__)

# DeepFilterNet 固定参数（效果最好的配置）
DF_ATTEN_LIM_DB = 50.0


@router.post("/transcribe-and-correct")
async def transcribe_and_correct(
    file: UploadFile = File(..., description="音频文件（wav/mp3/flac/m4a 等）"),
    hotwords: Optional[str] = Form(default=None, description="热词，逗号/顿号分隔"),
    enable_denoise: bool = Form(default=False, description="是否开启 DeepFilterNet 降噪"),
    layers: Optional[str] = Form(default=None, description="启用的层号，逗号分隔，如 1,2,3"),
    enable_semantic: bool = Form(default=True, description="是否启用 Layer 4 语义精修"),
    semantic_mode: str = Form(default="rag", description="语义精修模式：baseline/rag/harness"),
    segmented: bool = Form(default=True, description="是否智能分段并返回时间戳"),
    max_seg_s: Optional[float] = Form(default=None, description="单段最大秒数，默认读服务配置"),
    segment_threshold_s: Optional[float] = Form(default=None, description="超过该秒数才切分，默认读服务配置"),
    segment_concurrency: Optional[int] = Form(default=None, description="分段并发请求数，默认读服务配置"),
    pipeline=Depends(get_pipeline),
    _=Depends(verify_api_key),
) -> dict:
    """上传音频，自动转文本并纠错.

    链路：音频 -> [降噪] -> ASR -> 纠错 -> 输出
    """
    start = time.perf_counter()
    steps = {}

    hotword_list = []
    if hotwords:
        normalized = hotwords.replace("，", ",").replace("、", ",").replace("\n", ",")
        hotword_list = [w.strip() for w in normalized.split(",") if w.strip()][:100]

    # 1. 保存上传的音频到临时文件
    suffix = Path(file.filename or "audio.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        audio_path = Path(tmp.name)
    file_size_mb = round(audio_path.stat().st_size / 1024 / 1024, 2)
    logger.info(
        "转写请求",
        extra={
            "file": file.filename,
            "file_mb": file_size_mb,
            "hotwords": len(hotword_list),
            "segmented": segmented,
            "max_seg_s": max_seg_s,
            "segment_threshold_s": segment_threshold_s,
            "segment_concurrency": segment_concurrency,
            "enable_denoise": enable_denoise,
            "enable_semantic": enable_semantic,
            "semantic_mode": semantic_mode,
        },
    )

    try:
        # 2. 可选降噪
        if enable_denoise:
            denoise_start = time.perf_counter()
            try:
                from src.audio_preprocessor import AudioPreprocessor

                processor = AudioPreprocessor(target_sr=16000)
                y, sr = processor.load(audio_path)
                y_denoised = processor.denoise(y, sr, method="deepfilternet", atten_lim_db=DF_ATTEN_LIM_DB)

                denoised_path = audio_path.with_suffix(".denoised.wav")
                processor.save(denoised_path, y_denoised, sr=sr)
                audio_path.unlink()
                audio_path = denoised_path
                steps["denoise"] = {"method": "deepfilternet", "atten_lim_db": DF_ATTEN_LIM_DB}
                logger.info(
                    "降噪完成",
                    extra={"latency_ms": round((time.perf_counter() - denoise_start) * 1000, 1), "atten_lim_db": DF_ATTEN_LIM_DB},
                )
            except Exception as e:
                logger.warning("降噪失败，已跳过", extra={"error": str(e), "file": file.filename})
                steps["denoise"] = {"skipped": str(e)}
            steps["denoise_latency_ms"] = (time.perf_counter() - denoise_start) * 1000

        # 3. ASR 转文本
        asr_start = time.perf_counter()
        asr_client = ASRClient()
        segments_payload = []
        srt = ""
        timestamped_text = ""
        if segmented:
            seg_result = asr_client.transcribe_segmented(
                audio_path,
                hotwords=hotword_list or None,
                max_seg_s=max_seg_s,
                segment_threshold_s=segment_threshold_s,
                segment_concurrency=segment_concurrency,
            )
            asr_text = seg_result.text
            segments_payload = [s.to_dict() for s in seg_result.segments]
            srt = seg_result.srt
            timestamped_text = seg_result.timestamped_text
            steps["asr_mode"] = seg_result.mode
            steps["asr_concurrency"] = seg_result.segment_concurrency
            steps["asr_failed_segments"] = seg_result.failed_segments
            steps["asr_segments"] = len(seg_result.segments)
            steps["asr_speech_seconds"] = round(seg_result.speech_seconds, 2)
            steps["asr_total_seconds"] = round(seg_result.total_seconds, 2)
        else:
            asr_text = asr_client.transcribe(audio_path, hotwords=hotword_list or None)
        steps["asr_latency_ms"] = (time.perf_counter() - asr_start) * 1000
        steps["asr_text"] = asr_text
        steps["hotwords"] = hotword_list
        logger.info(
            "ASR步骤完成",
            extra={
                "file": file.filename,
                "latency_ms": round(steps["asr_latency_ms"], 1),
                "text_chars": len(asr_text or ""),
                "segmented": segmented,
                "segments": steps.get("asr_segments"),
                "speech_seconds": steps.get("asr_speech_seconds"),
            },
        )

        if not asr_text:
            logger.warning("ASR返回空文本", extra={"file": file.filename, "segmented": segmented})
            return {
                "status": "empty",
                "message": "ASR 返回空文本",
                "steps": steps,
            }

        # 4. 文本纠错
        layer_list = None
        if layers:
            try:
                layer_list = [int(x.strip()) for x in layers.split(",") if x.strip()]
            except ValueError:
                layer_list = None  # 解析失败，默认走全部层

        correct_start = time.perf_counter()
        result = pipeline.run(
            asr_text,
            layers=layer_list,
            enable_semantic=enable_semantic,
            semantic_mode=semantic_mode,
            extra_hotwords=hotword_list or None,
        )
        steps["correct_latency_ms"] = (time.perf_counter() - correct_start) * 1000

        total_latency = (time.perf_counter() - start) * 1000
        logger.info(
            "纠错步骤完成",
            extra={
                "file": file.filename,
                "latency_ms": round(steps["correct_latency_ms"], 1),
                "original_chars": len(asr_text),
                "corrected_chars": len(result.corrected or ""),
                "layers_applied": result.layers_applied,
                "changed": (result.corrected or "").strip() != (asr_text or "").strip(),
            },
        )
        logger.info(
            "转写请求完成",
            extra={
                "file": file.filename,
                "total_latency_ms": round(total_latency, 1),
                "segments": len(segments_payload),
            },
        )

        return {
            "status": "ok",
            "original_audio": file.filename,
            "asr_text": asr_text,
            "segments": segments_payload,
            "timestamped_text": timestamped_text,
            "srt": srt,
            "corrected": result.corrected,
            "layers_applied": result.layers_applied,
            "layer_outputs": result.layer_outputs,
            "details": [{"layer": d.layer, "changes": d.changes} for d in result.details],
            "steps": steps,
            "total_latency_ms": total_latency,
        }
    except Exception:
        logger.exception(
            "转写纠错失败",
            extra={"file": file.filename, "file_mb": file_size_mb, "segmented": segmented},
        )
        raise
    finally:
        # 清理临时文件
        if audio_path.exists():
            audio_path.unlink()
