import io
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.config import settings
from backend.app.main import app

client = TestClient(app)
TEST_UPLOAD_DIR = Path("data/test_uploads")
TEST_THUMBNAILS_DIR = Path("data/test_thumbnails")
TEST_PROCESSING_DIR = Path("data/test_processing")


@pytest.fixture(autouse=True)
def setup_teardown_upload_dir():
    original_upload_dir = settings.upload_dir
    original_thumbnails_dir = settings.thumbnails_dir
    original_processing_dir = settings.processing_dir
    settings.upload_dir = TEST_UPLOAD_DIR
    settings.thumbnails_dir = TEST_THUMBNAILS_DIR
    settings.processing_dir = TEST_PROCESSING_DIR
    TEST_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    TEST_THUMBNAILS_DIR.mkdir(parents=True, exist_ok=True)
    TEST_PROCESSING_DIR.mkdir(parents=True, exist_ok=True)
    yield
    settings.upload_dir = original_upload_dir
    settings.thumbnails_dir = original_thumbnails_dir
    settings.processing_dir = original_processing_dir
    if TEST_UPLOAD_DIR.exists():
        shutil.rmtree(TEST_UPLOAD_DIR, ignore_errors=True)
    if TEST_THUMBNAILS_DIR.exists():
        shutil.rmtree(TEST_THUMBNAILS_DIR, ignore_errors=True)
    if TEST_PROCESSING_DIR.exists():
        shutil.rmtree(TEST_PROCESSING_DIR, ignore_errors=True)


def test_health_check():
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_upload_single_video():
    dummy_content = b"\x00\x00\x00 ftypmp42\x00\x00\x00\x00mp42isom"
    response = client.post(
        "/api/uploads",
        files={"file": ("test1.mp4", io.BytesIO(dummy_content), "video/mp4")},
    )
    assert response.status_code == 201
    data = response.json()
    assert data["status"] == "success"
    assert data["file"]["filename"] == "test1.mp4"
    assert data["file"]["size_bytes"] == len(dummy_content)
    assert (TEST_UPLOAD_DIR / "test1.mp4").exists()


def test_upload_folder_relative_path():
    dummy_content = b"fake video bytes"
    response = client.post(
        "/api/uploads",
        files={"file": ("cam1.mp4", io.BytesIO(dummy_content), "video/mp4")},
        data={"relative_path": "minecraft_session_1/cams/cam1.mp4"},
    )
    assert response.status_code == 201
    data = response.json()
    assert (TEST_UPLOAD_DIR / "minecraft_session_1" / "cams" / "cam1.mp4").exists()
    assert data["file"]["relative_path"] == "minecraft_session_1/cams/cam1.mp4"


def test_path_traversal_rejected():
    dummy_content = b"fake video bytes"
    response = client.post(
        "/api/uploads",
        files={"file": ("cam1.mp4", io.BytesIO(dummy_content), "video/mp4")},
        data={"relative_path": "../../etc/shadow.mp4"},
    )
    assert response.status_code == 400
    assert "directory traversal detected" in response.json()["detail"]


def test_unsupported_file_extension():
    response = client.post(
        "/api/uploads",
        files={"file": ("script.sh", io.BytesIO(b"echo hi"), "text/plain")},
    )
    assert response.status_code == 400
    assert "Unsupported file extension" in response.json()["detail"]


def test_list_uploads():
    dummy_content = b"video data"
    client.post(
        "/api/uploads",
        files={"file": ("vid1.mp4", io.BytesIO(dummy_content), "video/mp4")},
        data={"relative_path": "sessionA/vid1.mp4"},
    )
    client.post(
        "/api/uploads",
        files={"file": ("vid2.mp4", io.BytesIO(dummy_content * 2), "video/mp4")},
        data={"relative_path": "sessionB/vid2.mp4"},
    )

    response = client.get("/api/uploads")
    assert response.status_code == 200
    data = response.json()
    assert data["total_files"] == 2
    assert data["total_size_bytes"] == len(dummy_content) * 3
    for f in data["files"]:
        assert "thumbnail_url" in f
        assert f["thumbnail_url"].startswith("/api/uploads/")


def test_get_thumbnail_not_found():
    response = client.get("/api/uploads/non-existent-id/thumbnail")
    assert response.status_code == 404


def test_get_thumbnail_cached_file():
    # Pre-populate dummy thumbnail in test_thumbnails dir
    file_id = "test-cached-id"
    cached_thumb = TEST_THUMBNAILS_DIR / f"{file_id}.jpg"
    cached_thumb.write_bytes(b"\xff\xd8\xff\xe0dummyjpegcontent")

    response = client.get(f"/api/uploads/{file_id}/thumbnail")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert response.content == b"\xff\xd8\xff\xe0dummyjpegcontent"


def test_delete_video_kills_tasks_and_removes_all_artifacts(monkeypatch):
    from backend.app.services.events import attach_job_task_ids, is_job_cancelled, register_active_job
    from backend.celery_app import celery_app

    hls_dir = Path("data/test_hls_delete")
    original_hls_dir = settings.hls_dir
    settings.hls_dir = hls_dir
    hls_dir.mkdir(parents=True, exist_ok=True)
    try:
        upload_resp = client.post(
            "/api/uploads",
            files={"file": ("clip.mp4", io.BytesIO(b"video-bytes"), "video/mp4")},
            data={"relative_path": "sessionX/clip.mp4"},
        )
        assert upload_resp.status_code == 201
        file_id = upload_resp.json()["file"]["file_id"]

        video_file = TEST_UPLOAD_DIR / "sessionX" / "clip.mp4"
        thumb_file = TEST_THUMBNAILS_DIR / f"{file_id}.jpg"
        meta_file = TEST_THUMBNAILS_DIR / f"{file_id}.meta.json"
        proc_dir = TEST_PROCESSING_DIR / "default" / file_id
        hls_video_dir = hls_dir / file_id

        thumb_file.write_bytes(b"jpg")
        meta_file.write_text('{"duration_seconds": 10.0}', encoding="utf-8")
        proc_dir.mkdir(parents=True, exist_ok=True)
        (proc_dir / "scenes.json").write_text("{}", encoding="utf-8")
        (proc_dir / "ocr_events.json").write_text("{}", encoding="utf-8")
        hls_video_dir.mkdir(parents=True, exist_ok=True)
        (hls_video_dir / "playlist.m3u8").write_text("#EXTM3U\n", encoding="utf-8")

        register_active_job(
            file_id=file_id,
            filename="clip.mp4",
            relative_path="sessionX/clip.mp4",
            session_id="default",
            stage="ocr",
            progress=40,
        )
        attach_job_task_ids(file_id, ["task-1", "task-2"])

        revoked: list[tuple[str, bool]] = []
        monkeypatch.setattr(
            celery_app.control,
            "revoke",
            lambda tid, terminate=False, signal=None: revoked.append((tid, terminate)),
        )

        del_resp = client.delete(f"/api/uploads/{file_id}")
        assert del_resp.status_code == 200
        body = del_resp.json()
        assert body["status"] == "deleted"
        assert body["file_id"] == file_id
        assert body["revoked_tasks"] == 2
        assert revoked == [("task-1", True), ("task-2", True)]
        assert is_job_cancelled(file_id) is True

        assert not video_file.exists()
        assert not (TEST_UPLOAD_DIR / "sessionX").exists()
        assert not thumb_file.exists()
        assert not meta_file.exists()
        assert not proc_dir.exists()
        assert not hls_video_dir.exists()

        missing_resp = client.delete(f"/api/uploads/{file_id}")
        assert missing_resp.status_code == 404
    finally:
        settings.hls_dir = original_hls_dir
        shutil.rmtree(hls_dir, ignore_errors=True)


def test_startup_scan_and_reingest_missing_skips_complete_files(monkeypatch):
    from types import SimpleNamespace
    from backend.app.services import inventory

    hls_dir = Path("data/test_hls_scan")
    original_hls_dir = settings.hls_dir
    settings.hls_dir = hls_dir
    hls_dir.mkdir(parents=True, exist_ok=True)
    try:
        r1 = client.post(
            "/api/uploads",
            files={"file": ("complete.mp4", io.BytesIO(b"v1"), "video/mp4")},
        )
        r2 = client.post(
            "/api/uploads",
            files={"file": ("incomplete.mp4", io.BytesIO(b"v2"), "video/mp4")},
        )
        assert r1.status_code == 201 and r2.status_code == 201
        fid_complete = r1.json()["file"]["file_id"]
        fid_missing = r2.json()["file"]["file_id"]

        # Populate ALL artifacts for complete video
        (TEST_THUMBNAILS_DIR / f"{fid_complete}.jpg").write_bytes(b"jpg")
        c_proc = TEST_PROCESSING_DIR / "s" / fid_complete
        c_proc.mkdir(parents=True, exist_ok=True)
        (c_proc / "scenes.json").write_text(
            f'{{"video_id":"{fid_complete}","input_video_path":"x","output_json_path":"y","duration_seconds":10.0,"total_scenes":1,"scenes":[]}}',
            encoding="utf-8",
        )
        (c_proc / "ocr_events.json").write_text('{"events":[]}', encoding="utf-8")
        (c_proc / "transcript.json").write_text('{"segments":[]}', encoding="utf-8")
        c_hls = hls_dir / fid_complete
        c_hls.mkdir(parents=True, exist_ok=True)
        (c_hls / "playlist.m3u8").write_text("#EXTM3U\n#EXT-X-ENDLIST\n", encoding="utf-8")

        # Populate ONLY HLS, transcript & scenes for incomplete video (missing thumbnail + ocr)
        m_proc = TEST_PROCESSING_DIR / "s" / fid_missing
        m_proc.mkdir(parents=True, exist_ok=True)
        (m_proc / "scenes.json").write_text(
            f'{{"video_id":"{fid_missing}","input_video_path":"x","output_json_path":"y","duration_seconds":10.0,"total_scenes":1,"scenes":[]}}',
            encoding="utf-8",
        )
        (m_proc / "transcript.json").write_text('{"segments":[]}', encoding="utf-8")
        m_hls = hls_dir / fid_missing
        m_hls.mkdir(parents=True, exist_ok=True)
        (m_hls / "playlist.m3u8").write_text("#EXTM3U\n#EXT-X-ENDLIST\n", encoding="utf-8")

        scan_report = inventory.scan_all_uploaded_videos()
        assert scan_report.total_videos == 2
        assert scan_report.videos_with_missing_files == 1

        scan_resp = client.get("/api/uploads/scan")
        assert scan_resp.status_code == 200
        by_id = {v["file_id"]: v["missing_files"] for v in scan_resp.json()["videos"]}
        assert by_id[fid_complete] == []
        assert by_id[fid_missing] == ["thumbnail", "ocr"]

        dispatched_payloads: list[dict] = []
        monkeypatch.setattr(
            "backend.app.api.uploads.dispatch_sequential_video_pipeline",
            lambda payload: dispatched_payloads.append(payload) or SimpleNamespace(id="chain-1", parent=None),
        )

        reingest_resp = client.post("/api/uploads/reingest-missing", json={"session_id": "s"})
        assert reingest_resp.status_code == 202
        body = reingest_resp.json()
        assert body["queued_count"] == 1
        assert body["queued_video_ids"] == [fid_missing]
        assert fid_complete in body["skipped_video_ids"]
        assert len(dispatched_payloads) == 1
        assert dispatched_payloads[0]["video_id"] == fid_missing
        assert dispatched_payloads[0]["force_reprocess"] is False
    finally:
        settings.hls_dir = original_hls_dir
        shutil.rmtree(hls_dir, ignore_errors=True)


def test_reconcile_orphaned_active_jobs_clears_stale_markers(monkeypatch):
    from datetime import datetime, timedelta, timezone
    from unittest.mock import MagicMock
    from backend.app.services import events

    job = events.register_active_job(
        file_id="vid-orphan",
        filename="orphan.mp4",
        relative_path="orphan.mp4",
        session_id="s1",
        stage="ocr",
        progress=11,
    )
    # Age the marker beyond stale threshold
    job.updated_at = datetime.now(timezone.utc) - timedelta(minutes=5)
    events._write_active_job(job)

    fake_redis = MagicMock()
    fake_redis.ping.return_value = True
    fake_redis.lrange.return_value = []
    monkeypatch.setattr(events, "get_sync_redis", lambda: fake_redis)

    fake_inspect = MagicMock()
    fake_inspect.active.return_value = {}
    monkeypatch.setattr("backend.celery_app.celery_app.control.inspect", lambda timeout=0.5: fake_inspect)

    cleared = events.reconcile_orphaned_active_jobs(stale_after_seconds=90.0)
    assert cleared == ["vid-orphan"]
    assert events.get_active_job("vid-orphan") is None





