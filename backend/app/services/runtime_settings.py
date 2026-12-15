import json
import logging
import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from backend.app.config import settings

logger = logging.getLogger(__name__)

_ALLOWED_WHISPER_MODELS = {
    "best",
    "tiny",
    "tiny.en",
    "base",
    "base.en",
    "small",
    "small.en",
    "medium",
    "medium.en",
    "large-v2",
    "large-v3",
    "large-v3-turbo",
    "turbo",
}


class RuntimePipelineSettings(BaseModel):
    # Hardware
    gpu_enabled: bool = True
    gpu_device_index: int | None = Field(default=None, ge=0)

    # Whisper STT
    stt_model_size: str = "best"
    stt_beam_size: int = Field(default=1, ge=1, le=5)
    stt_language: str | None = "en"
    pipeline_skip_stt: bool = False

    # Chat OCR
    ocr_engine: Literal["auto", "rapidocr", "easyocr"] = "auto"
    ocr_sample_fps: float = Field(default=2.0, ge=0.5, le=5.0)
    ocr_upscale_factor: float | str = "auto"
    ocr_dynamic_region_snap: bool = True
    ocr_color_gate_enabled: bool = True
    ocr_multiline_merge: bool = True
    ocr_cooldown_seconds: float = Field(default=9.0, ge=1.0, le=60.0)

    # Scene Detection
    scene_detector: Literal["auto", "transnetv2", "adaptive"] = "auto"
    scene_transnet_threshold: float = Field(default=0.4, ge=0.1, le=0.9)
    scene_adaptive_threshold: float = Field(default=3.4, ge=1.5, le=10.0)
    scene_min_length_seconds: float = Field(default=4.0, ge=0.5, le=30.0)
    scene_frame_skip: int = Field(default=1, ge=0, le=8)
    scene_downscale_factor: int = Field(default=2, ge=1, le=4)

    # HLS & Ingest
    hls_video_encoder: Literal["auto", "h264_nvenc", "h264_videotoolbox", "libx264", "copy"] = "auto"
    hls_max_height: int = Field(default=720, ge=360, le=2160)
    hls_segment_seconds: int = Field(default=4, ge=1, le=30)
    hls_segment_type: Literal["fmp4", "mpegts"] = "fmp4"
    hls_cleanup_wav_after_pipeline: bool = True
    youtube_download_max_height: int = Field(default=1080, ge=360, le=2160)

    @field_validator("stt_model_size")
    @classmethod
    def _validate_stt_model_size(cls, v: str) -> str:
        cleaned = str(v).strip()
        if cleaned.lower() == "best":
            return "best"
        if cleaned not in _ALLOWED_WHISPER_MODELS:
            raise ValueError(
                f"Unsupported Whisper model '{cleaned}'. Allowed: {sorted(_ALLOWED_WHISPER_MODELS)}"
            )
        return cleaned

    @field_validator("stt_language")
    @classmethod
    def _validate_stt_language(cls, v: str | None) -> str | None:
        if v is None:
            return None
        cleaned = str(v).strip().lower()
        if not cleaned or cleaned == "auto":
            return None
        return cleaned

    @field_validator("ocr_upscale_factor")
    @classmethod
    def _validate_upscale_factor(cls, v: float | str) -> float | str:
        if isinstance(v, str):
            cleaned = v.strip().lower()
            if cleaned == "auto":
                return "auto"
            try:
                num = float(cleaned)
            except ValueError as exc:
                raise ValueError("ocr_upscale_factor must be 'auto' or a number between 1.0 and 4.0") from exc
        else:
            num = float(v)
        if not (1.0 <= num <= 4.0):
            raise ValueError("ocr_upscale_factor must be between 1.0 and 4.0")
        return round(num, 2)


def get_runtime_settings_path() -> Path:
    return settings.processing_dir / "runtime_settings.json"


def get_default_settings() -> RuntimePipelineSettings:
    """Build baseline settings from config.py / SYNCMP_* environment defaults."""
    return RuntimePipelineSettings(
        gpu_enabled=settings.gpu_enabled,
        gpu_device_index=settings.gpu_device_index,
        stt_model_size=settings.stt_model_size,
        stt_beam_size=settings.stt_beam_size,
        stt_language=settings.stt_language,
        pipeline_skip_stt=settings.pipeline_skip_stt,
        ocr_engine=settings.ocr_engine,
        ocr_sample_fps=settings.ocr_sample_fps,
        ocr_upscale_factor=settings.ocr_upscale_factor,
        ocr_dynamic_region_snap=settings.ocr_dynamic_region_snap,
        ocr_color_gate_enabled=settings.ocr_color_gate_enabled,
        ocr_multiline_merge=settings.ocr_multiline_merge,
        ocr_cooldown_seconds=settings.ocr_cooldown_seconds,
        scene_detector=settings.scene_detector,
        scene_transnet_threshold=settings.scene_transnet_threshold,
        scene_adaptive_threshold=settings.scene_adaptive_threshold,
        scene_min_length_seconds=settings.scene_min_length_seconds,
        scene_frame_skip=settings.scene_frame_skip,
        scene_downscale_factor=settings.scene_downscale_factor,
        hls_video_encoder=settings.hls_video_encoder,
        hls_max_height=settings.hls_max_height,
        hls_segment_seconds=settings.hls_segment_seconds,
        hls_segment_type=settings.hls_segment_type,
        hls_cleanup_wav_after_pipeline=settings.hls_cleanup_wav_after_pipeline,
        youtube_download_max_height=settings.youtube_download_max_height,
    )


def load_runtime_overrides() -> dict[str, Any]:
    path = get_runtime_settings_path()
    if not path.is_file() or path.stat().st_size == 0:
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return raw
    except Exception as exc:
        logger.warning("Ignoring corrupt runtime_settings.json (%s): %s", path, exc)
    return {}


def _write_runtime_overrides(data: dict[str, Any]) -> None:
    path = get_runtime_settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".runtime_settings.{os.getpid()}.tmp"
    tmp_path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp_path, path)


def get_effective_settings() -> RuntimePipelineSettings:
    """Layer persisted runtime_settings.json overrides over config.py / env defaults."""
    base = get_default_settings().model_dump()
    overrides = load_runtime_overrides()
    for key, val in overrides.items():
        if key in base:
            base[key] = val
    return RuntimePipelineSettings.model_validate(base)


def update_runtime_settings(patch: dict[str, Any]) -> RuntimePipelineSettings:
    """Validate and atomically persist partial updates to runtime_settings.json."""
    unknown_keys = set(patch.keys()) - set(RuntimePipelineSettings.model_fields.keys())
    if unknown_keys:
        raise ValueError(f"Unknown setting field(s): {sorted(unknown_keys)}")

    current = get_effective_settings().model_dump()
    merged = {**current, **patch}
    validated = RuntimePipelineSettings.model_validate(merged)

    defaults = get_default_settings().model_dump()
    overrides = load_runtime_overrides()
    validated_dict = validated.model_dump()
    for key in patch:
        if validated_dict[key] == defaults[key]:
            overrides.pop(key, None)
        else:
            overrides[key] = validated_dict[key]

    _write_runtime_overrides(overrides)
    return validated


def reset_runtime_settings() -> RuntimePipelineSettings:
    """Clear persisted runtime overrides back to config.py / env defaults."""
    path = get_runtime_settings_path()
    path.unlink(missing_ok=True)
    return get_default_settings()
