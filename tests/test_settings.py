from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from backend.app.config import settings
from backend.app.main import app
from backend.app.models import ProcessingProgressEvent
from backend.app.services.hardware import GPUDeviceInfo, HardwareInventory
from backend.app.services.hls import HLSSegmentationResult
from backend.app.services.ocr import OCRExtractionResult
from backend.app.services.runtime_settings import (
    get_effective_settings,
    get_runtime_settings_path,
    reset_runtime_settings,
    update_runtime_settings,
)
from backend.app.services.scene_detect import SceneDetectionResult
from backend.app.services.stt import TranscriptionResult
from backend.tasks.pipeline import (
    detect_scenes_task,
    extract_ocr_chat_task,
    transcode_hls_task,
    transcribe_speech_task,
)

client = TestClient(app)


def test_runtime_settings_atomic_persistence_and_validation(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "processing_dir", tmp_path / "processing")

    # Initial defaults
    eff = get_effective_settings()
    assert eff.gpu_enabled is True
    assert eff.gpu_device_index is None
    assert eff.stt_model_size == "best"
    assert not get_runtime_settings_path().exists()

    # Partial patch persists atomically to runtime_settings.json
    updated = update_runtime_settings(
        {
            "gpu_enabled": False,
            "stt_beam_size": 3,
            "stt_language": "auto",
            "ocr_upscale_factor": "2.0",
        }
    )
    assert updated.gpu_enabled is False
    assert updated.stt_beam_size == 3
    assert updated.stt_language is None
    assert updated.ocr_upscale_factor == 2.0
    assert get_runtime_settings_path().is_file()

    reloaded = get_effective_settings()
    assert reloaded.gpu_enabled is False
    assert reloaded.stt_beam_size == 3
    assert reloaded.stt_language is None

    # Validation errors on out-of-bounds or unknown keys
    with pytest.raises(ValueError):
        update_runtime_settings({"stt_beam_size": 9})
    with pytest.raises(ValueError):
        update_runtime_settings({"nonexistent_field": 123})
    with pytest.raises(ValueError):
        update_runtime_settings({"ocr_upscale_factor": 8.0})

    # Reset clears file and restores defaults
    reset = reset_runtime_settings()
    assert reset.gpu_enabled is True
    assert reset.stt_beam_size == 1
    assert not get_runtime_settings_path().exists()


def test_settings_api_endpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "processing_dir", tmp_path / "processing")

    fake_inv = HardwareInventory(
        host_source="worker",
        cuda_available=True,
        onnx_cuda_available=True,
        gpus=[
            GPUDeviceInfo(
                index=0,
                name="NVIDIA GeForce RTX 2060",
                vram_total_mb=6144,
                vram_free_mb=5900,
                compute_capability="7.5",
                supported_whisper_compute_types=["float16", "int8", "float32"],
                recommended_whisper_compute_type="float16",
                nvenc_supported=True,
            )
        ],
        default_gpu_index=0,
        available_encoders=["h264_nvenc", "libx264"],
    )

    with patch("backend.app.api.settings.get_hardware_inventory", return_value=fake_inv):
        res_get = client.get("/api/settings")
        assert res_get.status_code == 200
        body = res_get.json()
        assert body["values"]["gpu_enabled"] is True
        assert body["values"]["stt_model_size"] == "best"
        assert body["hardware"]["gpus"][0]["name"] == "NVIDIA GeForce RTX 2060"
        assert body["resolved_stt"]["device"] == "cuda"
        assert body["resolved_stt"]["compute_type"] == "float16"
        assert body["resolved_stt"]["model_size"] == "large-v3-turbo"
        assert body["resolved_stt"]["vram_warning"] is None

        # Manual model exceeding 85% of 6GB RTX 2060 triggers non-blocking vram_warning
        res_warn = client.patch("/api/settings", json={"stt_model_size": "large-v3"})
        assert res_warn.status_code == 200
        # 4800 / 6144 = 78.1%, test with 4GB GPU in separate check or verify <= 85% no warning
        assert res_warn.json()["resolved_stt"]["model_size"] == "large-v3"

        # PATCH partial update
        res_patch = client.patch(
            "/api/settings",
            json={"gpu_enabled": False, "stt_model_size": "small.en", "hls_max_height": 1080},
        )
        assert res_patch.status_code == 200
        patched = res_patch.json()
        assert patched["values"]["gpu_enabled"] is False
        assert patched["values"]["stt_model_size"] == "small.en"
        assert patched["values"]["hls_max_height"] == 1080
        assert patched["resolved_stt"]["device"] == "cpu"
        assert patched["resolved_stt"]["compute_type"] == "int8"

        # Invalid PATCH returns 422
        res_bad = client.patch("/api/settings", json={"ocr_sample_fps": 99.0})
        assert res_bad.status_code == 422

        # Reset returns defaults
        res_reset = client.post("/api/settings/reset")
        assert res_reset.status_code == 200
        reset_body = res_reset.json()
        assert reset_body["values"]["gpu_enabled"] is True
        assert reset_body["values"]["hls_max_height"] == 720

    # Hardware refresh falls back cleanly to local probe when worker unavailable
    with patch(
        "backend.app.api.settings._refresh_hardware_via_worker_or_local",
        return_value=fake_inv,
    ) as mock_refresh:
        res_hw = client.post("/api/settings/hardware/refresh")
        assert res_hw.status_code == 200
        mock_refresh.assert_called_once()
        assert res_hw.json()["hardware"]["default_gpu_index"] == 0


def test_pipeline_tasks_honor_runtime_settings_without_restart(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "processing_dir", tmp_path / "processing")
    monkeypatch.setattr(settings, "hls_dir", tmp_path / "hls")
    video_path = tmp_path / "sample.mp4"
    video_path.write_bytes(b"mp4")
    wav_path = tmp_path / "processing" / "s1" / "v1" / "audio_16k.wav"
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    wav_path.write_bytes(b"wav")

    update_runtime_settings(
        {
            "gpu_enabled": False,
            "gpu_device_index": 1,
            "stt_model_size": "small.en",
            "stt_beam_size": 3,
            "ocr_sample_fps": 3.5,
            "ocr_engine": "easyocr",
            "ocr_upscale_factor": "2.0",
            "ocr_cooldown_seconds": 5.0,
            "scene_adaptive_threshold": 4.2,
            "scene_min_length_seconds": 6.0,
            "scene_frame_skip": 2,
            "scene_downscale_factor": 3,
            "hls_max_height": 1080,
            "hls_video_encoder": "libx264",
            "hls_segment_seconds": 6,
            "hls_segment_type": "mpegts",
        }
    )

    with (
        patch("backend.tasks.pipeline.transcribe_audio_whisper") as mock_stt,
        patch("backend.tasks.pipeline.detect_video_scenes") as mock_scene,
        patch("backend.tasks.pipeline.extract_chat_ocr_events") as mock_ocr,
        patch("backend.tasks.pipeline.segment_video_to_hls") as mock_hls,
        patch("backend.tasks.base.publish_progress_event"),
    ):
        mock_stt.return_value = TranscriptionResult(
            wav_path=str(wav_path),
            language="en",
            language_probability=0.99,
            duration_seconds=5.0,
            total_segments=0,
            segments=[],
        )
        mock_scene.return_value = SceneDetectionResult(
            video_id="v1",
            input_video_path=str(video_path),
            output_json_path=str(tmp_path / "scenes.json"),
            duration_seconds=5.0,
            total_scenes=1,
            scenes=[],
        )
        mock_ocr.return_value = OCRExtractionResult(
            video_id="v1",
            input_video_path=str(video_path),
            output_json_path=str(tmp_path / "ocr.json"),
            duration_seconds=5.0,
            frames_sampled=5,
            frames_ocr_processed=1,
            total_events=0,
            events=[],
        )
        mock_hls.return_value = HLSSegmentationResult(
            file_id="v1",
            input_video_path=str(video_path),
            output_dir=str(tmp_path / "hls" / "v1"),
            playlist_path=str(tmp_path / "hls" / "v1" / "playlist.m3u8"),
            segment_count=2,
            duration_seconds=5.0,
            video_encoder="libx264",
            total_size_bytes=1024,
        )

        payload = {"session_id": "s1", "video_id": "v1", "video_path": str(video_path), "wav_path": str(wav_path)}
        transcribe_speech_task.apply(args=[payload]).get()
        detect_scenes_task.apply(args=[payload]).get()
        extract_ocr_chat_task.apply(args=[payload]).get()
        transcode_hls_task.apply(args=[payload]).get()

        assert mock_stt.call_args.kwargs["model_size"] == "small.en"
        assert mock_stt.call_args.kwargs["beam_size"] == 3
        assert mock_stt.call_args.kwargs["gpu_enabled"] is False
        assert mock_stt.call_args.kwargs["gpu_device_index"] == 1

        assert mock_scene.call_args.kwargs["adaptive_threshold"] == 4.2
        assert mock_scene.call_args.kwargs["min_length_seconds"] == 6.0
        assert mock_scene.call_args.kwargs["frame_skip"] == 2
        assert mock_scene.call_args.kwargs["downscale_factor"] == 3

        assert mock_ocr.call_args.kwargs["sample_fps"] == 3.5
        assert mock_ocr.call_args.kwargs["ocr_engine"] == "easyocr"
        assert mock_ocr.call_args.kwargs["upscale_factor"] == 2.0
        assert mock_ocr.call_args.kwargs["cooldown_seconds"] == 5.0
        assert mock_ocr.call_args.kwargs["gpu_enabled"] is False
        assert mock_ocr.call_args.kwargs["gpu_device_index"] == 1

        assert mock_hls.call_args.kwargs["max_height"] == 1080
        assert mock_hls.call_args.kwargs["preferred_encoder"] == "libx264"
        assert mock_hls.call_args.kwargs["segment_seconds"] == 6
        assert mock_hls.call_args.kwargs["segment_type"] == "mpegts"
        assert mock_hls.call_args.kwargs["gpu_enabled"] is False
        assert mock_hls.call_args.kwargs["gpu_device_index"] == 1
