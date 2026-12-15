import io
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.config import settings
from backend.app.main import app

client = TestClient(app)

TEST_UPLOAD_DIR = Path("data/test_lib_uploads")
TEST_PROCESSING_DIR = Path("data/test_lib_processing")
TEST_THUMBNAILS_DIR = Path("data/test_lib_thumbnails")
TEST_HLS_DIR = Path("data/test_lib_hls")


@pytest.fixture(autouse=True)
def isolated_library_dirs():
    orig = (
        settings.upload_dir,
        settings.processing_dir,
        settings.thumbnails_dir,
        settings.hls_dir,
    )
    settings.upload_dir = TEST_UPLOAD_DIR
    settings.processing_dir = TEST_PROCESSING_DIR
    settings.thumbnails_dir = TEST_THUMBNAILS_DIR
    settings.hls_dir = TEST_HLS_DIR
    for d in (TEST_UPLOAD_DIR, TEST_PROCESSING_DIR, TEST_THUMBNAILS_DIR, TEST_HLS_DIR):
        d.mkdir(parents=True, exist_ok=True)
    yield
    settings.upload_dir, settings.processing_dir, settings.thumbnails_dir, settings.hls_dir = orig
    for d in (TEST_UPLOAD_DIR, TEST_PROCESSING_DIR, TEST_THUMBNAILS_DIR, TEST_HLS_DIR):
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)


def test_folder_session_crud_and_single_membership():
    fld_resp = client.post(
        "/api/library/folders",
        json={"title": "Life Series", "description": "All seasons and episodes"},
    )
    assert fld_resp.status_code == 201
    folder = fld_resp.json()
    assert folder["title"] == "Life Series"

    s1_resp = client.post(
        "/api/library/sessions",
        json={"title": "Episode 1", "folder_id": folder["id"]},
    )
    s2_resp = client.post(
        "/api/library/sessions",
        json={"title": "Episode 2", "folder_id": folder["id"]},
    )
    assert s1_resp.status_code == 201 and s2_resp.status_code == 201
    s1, s2 = s1_resp.json(), s2_resp.json()

    up1 = client.post(
        "/api/uploads",
        files={"file": ("pov1.mp4", io.BytesIO(b"video1"), "video/mp4")},
        data={"session_id": s1["id"]},
    )
    up2 = client.post(
        "/api/uploads",
        files={"file": ("pov2.mp4", io.BytesIO(b"video2"), "video/mp4")},
        data={"session_id": s2["id"]},
    )
    assert up1.status_code == 201 and up2.status_code == 201
    fid1 = up1.json()["file"]["file_id"]
    fid2 = up2.json()["file"]["file_id"]

    # Scoped GET /api/uploads?session_id=... returns only that session's videos
    list_s1 = client.get(f"/api/uploads?session_id={s1['id']}").json()
    assert [f["file_id"] for f in list_s1["files"]] == [fid1]

    # Moving fid1 into s2 must enforce 1-to-1 ownership (detaches from s1)
    move_resp = client.post(
        f"/api/library/sessions/{s2['id']}/videos",
        json={"video_ids": [fid1]},
    )
    assert move_resp.status_code == 200
    assert set(move_resp.json()["video_ids"]) == {fid1, fid2}

    detail_s1 = client.get(f"/api/library/sessions/{s1['id']}").json()
    assert detail_s1["session"]["video_ids"] == []

    tree = client.get("/api/library").json()
    assert len(tree["folders"]) == 1
    assert tree["folders"][0]["session_count"] == 2
    assert tree["folders"][0]["video_count"] == 2
    assert tree["unassigned_videos_count"] == 0


def test_session_scoped_sync_and_opt_in_delete_files():
    s1 = client.post("/api/library/sessions", json={"title": "Ep 1"}).json()
    s2 = client.post("/api/library/sessions", json={"title": "Ep 2"}).json()

    up1 = client.post(
        "/api/uploads",
        files={"file": ("ep1_cam.mp4", io.BytesIO(b"ep1bytes"), "video/mp4")},
        data={"session_id": s1["id"]},
    ).json()["file"]
    up2 = client.post(
        "/api/uploads",
        files={"file": ("ep2_cam.mp4", io.BytesIO(b"ep2bytes"), "video/mp4")},
        data={"session_id": s2["id"]},
    ).json()["file"]
    fid1, fid2 = up1["file_id"], up2["file_id"]

    # Scoped sync manifest for s1 only includes fid1, never fid2
    m1 = client.get(f"/api/sync/manifest?session_id={s1['id']}").json()
    assert [v["file_id"] for v in m1["videos"]] == [fid1]
    assert (TEST_PROCESSING_DIR / "sessions" / s1["id"] / "sync_manifest.json").is_file()

    # Delete s1 with delete_files=false (default): files remain on disk
    del_meta = client.delete(f"/api/library/sessions/{s1['id']}")
    assert del_meta.status_code == 200
    assert del_meta.json()["deleted_videos"] == 0
    assert (TEST_UPLOAD_DIR / "ep1_cam.mp4").exists()
    assert not (TEST_PROCESSING_DIR / "sessions" / s1["id"]).exists()

    # Delete s2 with delete_files=true (opt-in): underlying media + JSON deleted
    (TEST_HLS_DIR / fid2).mkdir(parents=True, exist_ok=True)
    (TEST_HLS_DIR / fid2 / "playlist.m3u8").write_text("#EXTM3U\n#EXT-X-ENDLIST\n", encoding="utf-8")
    del_all = client.delete(f"/api/library/sessions/{s2['id']}?delete_files=true")
    assert del_all.status_code == 200
    assert del_all.json()["deleted_videos"] == 1
    assert not (TEST_UPLOAD_DIR / "ep2_cam.mp4").exists()
    assert not (TEST_HLS_DIR / fid2).exists()


def test_folder_delete_ungroups_by_default():
    fld = client.post("/api/library/folders", json={"title": "Tournament"}).json()
    s1 = client.post("/api/library/sessions", json={"title": "Round 1", "folder_id": fld["id"]}).json()

    del_resp = client.delete(f"/api/library/folders/{fld['id']}")
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted_sessions"] == 0

    tree = client.get("/api/library").json()
    assert tree["folders"] == []
    assert len(tree["sessions"]) == 1
    assert tree["sessions"][0]["id"] == s1["id"]
    assert tree["sessions"][0]["folder_id"] is None
