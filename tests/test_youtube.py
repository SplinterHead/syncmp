from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from backend.app.config import settings
from backend.app.main import app
from backend.app.services.youtube import (
    YouTubeDownloadResult,
    _YtDlpLogger,
    _base_ydl_opts,
    deterministic_youtube_paths,
    extract_youtube_video_id,
)
from backend.tasks.pipeline import download_youtube_task

client = TestClient(app)


@pytest.mark.parametrize(
    ("url", "expected_id"),
    [
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://youtube.com/watch?v=dQw4w9WgXcQ&list=PL12345&t=42s", "dQw4w9WgXcQ"),
        ("https://youtu.be/dQw4w9WgXcQ?t=12", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/shorts/abcDEF12345", "abcDEF12345"),
        ("https://www.youtube.com/live/xyz-_987654", "xyz-_987654"),
    ],
)
def test_extract_youtube_video_id_valid(url: str, expected_id: str):
    assert extract_youtube_video_id(url) == expected_id


@pytest.mark.parametrize(
    "url",
    [
        "",
        "not a url",
        "https://vimeo.com/12345678",
        "https://www.youtube.com/playlist?list=PLrAXtmErZgOeiKm4sgNOknGvNjby9efdf",
        "https://www.youtube.com/watch?v=too_short",
    ],
)
def test_extract_youtube_video_id_rejects_invalid(url: str):
    with pytest.raises(ValueError):
        extract_youtube_video_id(url)


@patch("backend.app.api.uploads.dispatch_youtube_ingestion_pipeline")
def test_youtube_ingest_endpoint_queues_single_video(mock_dispatch, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "upload_dir", tmp_path / "uploads")
    monkeypatch.setattr(settings, "thumbnails_dir", tmp_path / "thumbnails")
    monkeypatch.setattr(settings, "hls_dir", tmp_path / "hls")
    monkeypatch.setattr(settings, "processing_dir", tmp_path / "processing")

    class MockAsyncResult:
        id = "yt-task-999"

    mock_dispatch.return_value = MockAsyncResult()

    res = client.post(
        "/api/uploads/youtube",
        json={"url": "https://youtu.be/dQw4w9WgXcQ", "session_id": "sess_yt_1"},
    )
    assert res.status_code == 202
    data = res.json()
    assert data["status"] == "queued"
    assert data["task_id"] == "yt-task-999"
    assert data["youtube_id"] == "dQw4w9WgXcQ"
    assert data["canonical_url"] == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    assert data["file"]["relative_path"] == "youtube/dQw4w9WgXcQ.mp4"
    mock_dispatch.assert_called_once()


def test_youtube_ingest_endpoint_rejects_playlist_and_invalid():
    res_playlist = client.post(
        "/api/uploads/youtube",
        json={
            "url": "https://www.youtube.com/playlist?list=PL1234567890",
            "session_id": "sess_1",
        },
    )
    assert res_playlist.status_code == 400
    assert "Playlist URLs" in res_playlist.json()["detail"]

    res_bad_host = client.post(
        "/api/uploads/youtube",
        json={"url": "https://example.com/watch?v=dQw4w9WgXcQ", "session_id": "sess_1"},
    )
    assert res_bad_host.status_code == 400


@patch("backend.tasks.pipeline.extract_video_thumbnail")
@patch("backend.tasks.pipeline.download_youtube_video")
@patch("backend.tasks.base.publish_progress_event")
def test_download_youtube_task_populates_meta_and_shows_title(
    mock_publish,
    mock_download,
    mock_thumb,
    tmp_path,
    monkeypatch,
):
    upload_dir = tmp_path / "uploads"
    monkeypatch.setattr(settings, "upload_dir", upload_dir)
    monkeypatch.setattr(settings, "thumbnails_dir", tmp_path / "thumbnails")
    monkeypatch.setattr(settings, "hls_dir", tmp_path / "hls")
    monkeypatch.setattr(settings, "processing_dir", tmp_path / "processing")

    rel_posix, target_path, file_id = deterministic_youtube_paths("dQw4w9WgXcQ", upload_dir)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_bytes(b"mock mp4 bytes")

    # Force fresh download path once by testing non-existing file replaced inside mock
    target_path.unlink()

    def _fake_download(url: str, target_path=target_path, **kwargs):
        on_metadata = kwargs.get("on_metadata")
        if on_metadata:
            on_metadata("3rd Life Session 1 POV", "Creator", 1542.0)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_bytes(b"mock downloaded mp4")
        return YouTubeDownloadResult(
            youtube_id="dQw4w9WgXcQ",
            canonical_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            title="3rd Life Session 1 POV",
            uploader="Creator",
            duration_seconds=1542.0,
            output_path=str(target_path),
            file_size_bytes=target_path.stat().st_size,
        )

    mock_download.side_effect = _fake_download

    payload = {
        "session_id": "sess_yt_2",
        "video_id": file_id,
        "youtube_id": "dQw4w9WgXcQ",
        "youtube_url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "video_path": str(target_path),
        "relative_path": rel_posix,
    }

    result = download_youtube_task.apply(args=[payload]).get()
    assert result["downloaded"] is True
    assert result["title"] == "3rd Life Session 1 POV"
    assert result["channel_name"] == "Creator"
    assert result["duration_seconds"] == 1542.0

    # /api/uploads should list it with the cached readable title and channel name
    list_res = client.get("/api/uploads")
    assert list_res.status_code == 200
    files = list_res.json()["files"]
    assert len(files) == 1
    assert files[0]["file_id"] == file_id
    assert files[0]["filename"] == "3rd Life Session 1 POV.mp4"
    assert files[0]["channel_name"] == "Creator"
    assert files[0]["source_url"] == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    assert files[0]["duration_seconds"] == 1542.0


@patch("backend.app.api.uploads.dispatch_youtube_ingestion_pipeline")
def test_list_uploads_includes_inflight_youtube_download_on_refresh(
    mock_dispatch,
    tmp_path,
    monkeypatch,
):
    from backend.app.models import ProcessingProgressEvent, ProcessingStage
    from backend.app.services.events import record_job_progress, update_active_job_metadata

    upload_dir = tmp_path / "uploads"
    proc_dir = tmp_path / "processing"
    thumb_dir = tmp_path / "thumbnails"
    hls_dir = tmp_path / "hls"
    for d in (upload_dir, proc_dir, thumb_dir, hls_dir):
        d.mkdir(parents=True)

    monkeypatch.setattr(settings, "upload_dir", upload_dir)
    monkeypatch.setattr(settings, "processing_dir", proc_dir)
    monkeypatch.setattr(settings, "thumbnails_dir", thumb_dir)
    monkeypatch.setattr(settings, "hls_dir", hls_dir)

    class MockAsyncResult:
        id = "yt-task-refresh"

    mock_dispatch.return_value = MockAsyncResult()

    res = client.post(
        "/api/uploads/youtube",
        json={"url": "https://youtu.be/dQw4w9WgXcQ", "session_id": "sess_refresh"},
    )
    assert res.status_code == 202
    file_id = res.json()["file"]["file_id"]

    # Simulate yt-dlp half-way through downloading into staging before .mp4 exists
    staging = upload_dir / "youtube" / ".dQw4w9WgXcQ.staging"
    staging.mkdir(parents=True, exist_ok=True)
    (staging / "dQw4w9WgXcQ.f137.mp4.part").write_bytes(b"0" * 4096)

    update_active_job_metadata(
        file_id,
        filename="Live YouTube Title.mp4",
        channel_name="HermitChannel",
    )
    record_job_progress(
        ProcessingProgressEvent(
            session_id="sess_refresh",
            video_id=file_id,
            stage=ProcessingStage.DOWNLOAD,
            progress=48,
            detail="Downloading YouTube stream (6.2 MB/s)",
        )
    )

    # Refreshing page fetches GET /api/uploads and sees the active download + channel
    list_res = client.get("/api/uploads")
    assert list_res.status_code == 200
    files = list_res.json()["files"]
    assert len(files) == 1
    assert files[0]["file_id"] == file_id
    assert files[0]["filename"] == "Live YouTube Title.mp4"
    assert files[0]["channel_name"] == "HermitChannel"
    assert files[0]["pipeline_status"] == "processing"
    assert files[0]["active_stage"] == "download"
    assert files[0]["active_progress"] == 48
    assert files[0]["stage_progress"]["download"] == 48
    assert files[0]["size_bytes"] == 4096

    # Once completed, active job entry clears cleanly
    record_job_progress(
        ProcessingProgressEvent(
            session_id="sess_refresh",
            video_id=file_id,
            stage=ProcessingStage.COMPLETED,
            progress=100,
            detail="Done",
        )
    )
    list_after = client.get("/api/uploads")
    assert list_after.status_code == 200
    assert list_after.json()["files"] == []


def test_yt_dlp_logger_forwards_warnings_and_skips_progress_spam(caplog):
    yt_logger = _YtDlpLogger()
    with caplog.at_level("DEBUG", logger="backend.app.services.youtube"):
        yt_logger.debug("[download]  12.3% of 100.00MiB at 4.00MiB/s ETA 00:22")
        yt_logger.info("[download]  50.0% of 100.00MiB at 4.00MiB/s ETA 00:12")
        yt_logger.warning("No supported JavaScript runtime could be found")
        yt_logger.error("HTTP Error 403: Forbidden")

    messages = [rec.getMessage() for rec in caplog.records]
    assert not any("12.3%" in m or "50.0%" in m for m in messages)
    assert any("No supported JavaScript runtime" in m for m in messages)
    assert any("HTTP Error 403: Forbidden" in m for m in messages)


def test_base_ydl_opts_enables_deno_logging_and_retries(monkeypatch):
    monkeypatch.setattr(
        "backend.app.services.youtube.shutil.which",
        lambda name: "/usr/local/bin/deno" if name == "deno" else None,
    )
    opts = _base_ydl_opts()
    assert opts["no_warnings"] is False
    assert opts["noplaylist"] is True
    assert isinstance(opts["logger"], _YtDlpLogger)
    assert opts["js_runtimes"] == {"deno": {"path": "/usr/local/bin/deno"}}
    assert opts["retries"] >= 5
    assert opts["fragment_retries"] >= 5
    assert opts["extractor_retries"] >= 1
    assert set(opts["retry_sleep_functions"]) == {"http", "fragment", "extractor"}



