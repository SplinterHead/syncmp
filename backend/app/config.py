from pathlib import Path
from typing import Any
from pydantic_settings import BaseSettings, EnvSettingsSource, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "SyncMP"
    upload_dir: Path = Path("data/uploads")
    processing_dir: Path = Path("data/processing")
    hls_dir: Path = Path("data/hls")
    hls_segment_seconds: int = 4
    hls_max_height: int = 720
    youtube_download_max_height: int = 1080
    hls_video_encoder: str = "auto"
    hls_segment_type: str = "fmp4"  # "fmp4" (single-file byte-range) or "mpegts" (.ts chunks)
    hls_cleanup_wav_after_pipeline: bool = True
    thumbnails_dir: Path = Path("data/thumbnails")
    ocr_model_dir: Path = Path("data/processing/models/easyocr")
    stt_model_dir: Path = Path("data/processing/models/whisper")
    ocr_engine: str = "auto"  # "auto" (rapidocr -> easyocr fallback), "rapidocr", or "easyocr"
    ocr_sample_fps: float = 2.0
    ocr_crop_x: float = 0.0
    ocr_crop_y: float = 0.45
    ocr_crop_w: float = 0.50
    ocr_crop_h: float = 0.482
    ocr_change_threshold: float = 1.5
    ocr_color_gate_enabled: bool = True
    ocr_color_gate_min_pixels: int = 35
    ocr_bright_gate_min_pixels: int = 45
    ocr_mask_diff_min_pixels: int = 30
    ocr_upscale_factor: float | str = "auto"
    ocr_clahe_clip_limit: float = 3.0
    ocr_enable_binarization: bool = False
    ocr_dynamic_region_snap: bool = True
    ocr_multiline_merge: bool = True
    ocr_cooldown_seconds: float = 9.0
    scene_detector: str = "auto"  # "auto" (transnetv2 -> adaptive fallback), "transnetv2", or "adaptive"
    scene_model_dir: Path = Path("data/processing/models/transnetv2")
    scene_transnet_threshold: float = 0.4
    scene_min_length_seconds: float = 4.0
    scene_adaptive_threshold: float = 3.4
    scene_black_threshold: float = 5.0
    scene_min_black_frames: int = 3
    scene_frame_skip: int = 1
    scene_downscale_factor: int = 2
    pipeline_skip_stt: bool = False
    gpu_enabled: bool = True
    gpu_device_index: int | None = None
    stt_model_size: str = "best"
    stt_language: str | None = "en"
    stt_beam_size: int = 1
    frontend_dist_dir: Path = Path("frontend/dist")
    allowed_extensions: set[str] = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
    max_chunk_size_bytes: int = 1024 * 1024  # 1MB buffer for streaming writes

    # Redis & Celery
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/0"
    celery_result_backend: str = "redis://localhost:6379/1"
    cors_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]

    model_config = SettingsConfigDict(
        env_prefix="SYNCMP_",
        env_file=".env",
        extra="ignore",
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: Any,
        env_settings: Any,
        dotenv_settings: Any,
        file_secret_settings: Any,
    ) -> tuple[Any, ...]:
        class LegacyEnvSource(EnvSettingsSource):
            def __init__(self, s_cls: type[BaseSettings]):
                super().__init__(s_cls, env_prefix="LIFE_SYNC_")

        return (
            init_settings,
            env_settings,
            LegacyEnvSource(settings_cls),
            dotenv_settings,
            file_secret_settings,
        )


settings = Settings()

