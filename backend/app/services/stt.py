import json
import logging
from pathlib import Path
from typing import Callable
from pydantic import BaseModel, Field

from faster_whisper import WhisperModel
from backend.app.config import settings
from backend.app.services.hardware import (
    HardwareInventory,
    STTExecutionPlan,
    ensure_cuda_shared_libs_loaded,
    resolve_stt_execution_plan,
)
from backend.tasks.base import purge_gpu_memory

logger = logging.getLogger(__name__)


class WordTiming(BaseModel):
    word: str
    start: float
    end: float
    probability: float


class SegmentTiming(BaseModel):
    id: int
    start: float
    end: float
    text: str
    words: list[WordTiming] = Field(default_factory=list)


class TranscriptionResult(BaseModel):
    wav_path: str
    language: str
    language_probability: float
    duration_seconds: float
    total_segments: int
    segments: list[SegmentTiming]


def detect_optimal_device() -> tuple[str, str]:
    """Compatibility wrapper resolving optimal Whisper device and compute precision."""
    plan = resolve_stt_execution_plan(runtime_cfg=settings)
    return plan.device, plan.compute_type


def transcribe_audio_whisper(
    wav_path: Path,
    output_json_path: Path | None = None,
    model_size: str | None = None,
    language: str | None = None,
    beam_size: int | None = None,
    total_duration_hint: float | None = None,
    gpu_enabled: bool | None = None,
    gpu_device_index: int | None = None,
    hardware_inventory: HardwareInventory | None = None,
    on_progress: Callable[[int, str], None] | None = None,
) -> TranscriptionResult:
    """Run Whisper speech-to-text with word-level timestamps and explicit VRAM deallocation."""
    if not wav_path.exists():
        raise FileNotFoundError(f"WAV audio file not found at: {wav_path}")

    runtime_cfg = {
        "gpu_enabled": settings.gpu_enabled if gpu_enabled is None else gpu_enabled,
        "gpu_device_index": settings.gpu_device_index if gpu_device_index is None else gpu_device_index,
        "stt_model_size": model_size or settings.stt_model_size,
    }
    plan: STTExecutionPlan = resolve_stt_execution_plan(
        runtime_cfg=runtime_cfg,
        hardware_inventory=hardware_inventory,
        model_size_override=model_size,
    )
    resolved_model = plan.model_size
    resolved_lang = language if language is not None else settings.stt_language
    resolved_beam = beam_size if beam_size is not None else settings.stt_beam_size
    device = plan.device
    device_index = plan.device_index
    compute_type = plan.compute_type
    if plan.vram_warning:
        logger.warning(plan.vram_warning)

    if on_progress:
        dev_label = f"{device}:{device_index}" if device == "cuda" else device
        on_progress(10, f"Loading Whisper model '{resolved_model}' ({dev_label}/{compute_type})")

    stt_model_dir = Path(settings.stt_model_dir)
    stt_model_dir.mkdir(parents=True, exist_ok=True)

    model: WhisperModel | None = None
    try:
        if device == "cuda":
            ensure_cuda_shared_libs_loaded()
        model = WhisperModel(
            model_size_or_path=resolved_model,
            device=device,
            device_index=device_index,
            compute_type=compute_type,
            download_root=str(stt_model_dir),
        )

        if on_progress:
            on_progress(25, "Running voice activity detection and acoustic transcription")

        transcribe_kwargs: dict[str, object] = {
            "beam_size": max(1, int(resolved_beam)),
            "word_timestamps": True,
            "vad_filter": True,
            "vad_parameters": dict(min_silence_duration_ms=500),
            "condition_on_previous_text": False,
            "hallucination_silence_threshold": 2.0,
        }
        if resolved_lang:
            transcribe_kwargs["language"] = resolved_lang

        segments_generator, info = model.transcribe(
            str(wav_path),
            **transcribe_kwargs,
        )

        total_duration = total_duration_hint or info.duration or 1.0
        parsed_segments: list[SegmentTiming] = []

        last_reported_progress = 25
        try:
            for seg in segments_generator:
                words = [
                    WordTiming(
                        word=w.word.strip(),
                        start=round(w.start, 3),
                        end=round(w.end, 3),
                        probability=round(w.probability, 3),
                    )
                    for w in (seg.words or [])
                ]

                parsed_segments.append(
                    SegmentTiming(
                        id=seg.id,
                        start=round(seg.start, 3),
                        end=round(seg.end, 3),
                        text=seg.text.strip(),
                        words=words,
                    )
                )

                # Calculate and emit granular progress based on timestamp progression
                if total_duration > 0 and on_progress:
                    pct = int(25 + ((seg.end / total_duration) * 70))
                    pct = min(95, max(25, pct))
                    if pct >= last_reported_progress + 5:
                        on_progress(pct, f"Transcribed {round(seg.end, 1)}s of {round(total_duration, 1)}s ({len(parsed_segments)} segments)")
                        last_reported_progress = pct
        except RuntimeError as exc:
            err_msg = str(exc)
            if "libcublas.so" in err_msg or "libcudnn" in err_msg:
                raise RuntimeError(
                    f"{err_msg}. Ensure the worker container was built with GPU_BACKEND=cuda "
                    "(e.g. `make docker-push-gpu` or `docker compose -f docker-compose.yml -f docker-compose.gpu.yml build`)."
                ) from exc
            raise

        result = TranscriptionResult(
            wav_path=str(wav_path),
            language=info.language,
            language_probability=round(info.language_probability, 3),
            duration_seconds=round(info.duration, 2),
            total_segments=len(parsed_segments),
            segments=parsed_segments,
        )

        if output_json_path:
            output_json_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_json_path, "w", encoding="utf-8") as f:
                json.dump(result.model_dump(), f, indent=2, ensure_ascii=False)
            logger.info(f"Saved transcript to: {output_json_path}")

        if on_progress:
            on_progress(100, f"Transcription complete: {len(parsed_segments)} segments extracted")

        return result

    finally:
        # Guarantee model deletion and VRAM deallocation
        if model is not None:
            del model
        purge_gpu_memory()
        logger.info("Whisper model deallocated and GPU memory purged.")

