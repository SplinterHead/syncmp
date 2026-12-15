from unittest.mock import MagicMock, patch
from pathlib import Path
from fastapi.testclient import TestClient

from backend.app.config import settings
from backend.app.main import app
from backend.app.services.audio import AudioExtractionResult
from backend.app.services.hls import HLSSegmentationResult
from backend.app.services.ocr import OCRExtractionResult
from backend.app.services.stt import TranscriptionResult
from backend.app.services.sync import SyncManifest, VideoSyncEntry
from backend.tasks.base import purge_gpu_memory
from backend.tasks.pipeline import (
    extract_audio_task,
    transcribe_speech_task,
    extract_ocr_chat_task,
    transcode_hls_task,
    compile_sync_manifest_task,
)

client = TestClient(app)


def test_purge_gpu_memory_runs_safely():
    # Verify memory purge runs without exception in CPU/dev environment
    purge_gpu_memory()


@patch("backend.tasks.pipeline._resolve_video_path")
@patch("backend.tasks.pipeline.extract_normalized_wav")
@patch("backend.tasks.pipeline.transcribe_audio_whisper")
@patch("backend.tasks.pipeline.extract_chat_ocr_events")
@patch("backend.tasks.pipeline.segment_video_to_hls")
@patch("backend.tasks.pipeline.compute_ocr_sync_manifest")
@patch("backend.tasks.base.publish_progress_event")
def test_pipeline_sequential_tasks(
    mock_publish,
    mock_compute_sync,
    mock_segment_hls,
    mock_extract_ocr,
    mock_whisper,
    mock_extract_wav,
    mock_resolve_path,
    tmp_path,
):
    mock_resolve_path.return_value = tmp_path / "video.mp4"
    mock_wav = settings.processing_dir / "session_test" / "vid_1" / "audio_16k.wav"
    mock_wav.parent.mkdir(parents=True, exist_ok=True)
    mock_wav.touch()

    mock_extract_wav.return_value = AudioExtractionResult(
        input_video_path=str(tmp_path / "video.mp4"),
        output_wav_path=str(mock_wav),
        duration_seconds=10.0,
        sample_rate=16000,
        channels=1,
        file_size_bytes=320044,
    )

    mock_whisper.return_value = TranscriptionResult(
        wav_path=str(mock_wav),
        language="en",
        language_probability=0.99,
        duration_seconds=10.0,
        total_segments=1,
        segments=[],
    )

    mock_segment_hls.return_value = HLSSegmentationResult(
        file_id="vid_1",
        input_video_path=str(tmp_path / "video.mp4"),
        output_dir=str(tmp_path / "hls" / "vid_1"),
        playlist_path=str(tmp_path / "hls" / "vid_1" / "playlist.m3u8"),
        segment_count=3,
        duration_seconds=10.0,
        video_encoder="libx264",
        total_size_bytes=123456,
    )

    mock_extract_ocr.return_value = OCRExtractionResult(
        video_id="vid_1",
        input_video_path=str(tmp_path / "video.mp4"),
        output_json_path=str(tmp_path / "ocr_events.json"),
        duration_seconds=10.0,
        frames_sampled=10,
        frames_ocr_processed=3,
        total_events=2,
        events=[],
    )

    mock_compute_sync.return_value = SyncManifest(
        global_duration_seconds=10.0,
        synced_count=1,
        total_videos=1,
        videos=[
            VideoSyncEntry(
                file_id="vid_1",
                filename="video.mp4",
                offset_seconds=0.0,
                duration_seconds=10.0,
                sync_status="synced",
                confidence=0.9,
                ocr_event_count=2,
                matched_anchor_count=2,
            )
        ],
        anchors=[],
    )

    payload = {"session_id": "session_test", "video_id": "vid_1"}

    # Task 1: Extract Audio
    res1 = extract_audio_task.apply(args=[payload]).get()
    assert res1["audio_extracted"] is True
    assert mock_publish.called

    # Task 2: Transcribe Speech
    res2 = transcribe_speech_task.apply(args=[res1]).get()
    assert res2["stt_completed"] is True

    # Task 3: Extract OCR Chat
    res3 = extract_ocr_chat_task.apply(args=[res2]).get()
    assert res3["ocr_completed"] is True

    # Task 4: Transcode HLS
    res4 = transcode_hls_task.apply(args=[res3]).get()
    assert res4["hls_completed"] is True
    assert res4["hls_url"] == "/api/hls/vid_1/playlist.m3u8"
    assert res4["hls_segments"] == 3

    # Task 5: Compile Sync Manifest
    res5 = compile_sync_manifest_task.apply(args=[res4]).get()
    assert res5["pipeline_status"] == "success"

    # Clean up mock wav
    if mock_wav.exists():
        mock_wav.unlink()


@patch("backend.app.api.pipeline.dispatch_sequential_video_pipeline")
def test_process_session_endpoint(mock_dispatch, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "processing_dir", tmp_path / "processing")
    class MockAsyncResult:
        id = "mock-celery-task-1234"

    mock_dispatch.return_value = MockAsyncResult()

    response = client.post(
        "/api/sessions/process",
        json={"session_id": "test_session_abc", "video_ids": ["vid1", "vid2"]},
    )
    assert response.status_code == 202
    data = response.json()
    assert data["session_id"] == "test_session_abc"
    assert data["task_id"] == "mock-celery-task-1234"
    assert data["status"] == "queued"
    assert mock_dispatch.call_count == 2


def test_purge_gpu_memory_skips_unavailable_mps(monkeypatch):
    import sys

    fake_torch = MagicMock()
    fake_torch.cuda.is_available.return_value = False
    fake_torch.backends.mps.is_available.return_value = False
    fake_torch.mps.empty_cache.side_effect = RuntimeError("Cannot execute emptyCache() without MPS backend.")

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    purge_gpu_memory()
    fake_torch.mps.empty_cache.assert_not_called()

    fake_torch.backends.mps.is_available.return_value = True
    fake_torch.mps.empty_cache.side_effect = None
    purge_gpu_memory()
    fake_torch.mps.empty_cache.assert_called_once()
