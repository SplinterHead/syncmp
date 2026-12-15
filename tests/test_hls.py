import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.config import settings
from backend.app.main import app
from backend.app.services.hls import is_hls_playlist_ready, segment_video_to_hls

client = TestClient(app)


def _ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def _generate_sample_mp4(target_path: Path, with_audio: bool = True) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc=duration=3:size=320x180:rate=30",
    ]
    if with_audio:
        cmd.extend(["-f", "lavfi", "-i", "sine=frequency=440:duration=3"])
    cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p"])
    if with_audio:
        cmd.extend(["-c:a", "aac"])
    cmd.append(str(target_path))
    subprocess.run(cmd, check=True)


@pytest.mark.skipif(not _ffmpeg_available(), reason="ffmpeg/ffprobe not installed")
def test_segment_video_to_hls_and_serve_assets(tmp_path, monkeypatch):
    sample_mp4 = tmp_path / "sample.mp4"
    _generate_sample_mp4(sample_mp4, with_audio=True)

    hls_root = tmp_path / "hls"
    monkeypatch.setattr(settings, "hls_dir", hls_root)

    file_id = "test-hls-video-1"
    events: list[tuple[int, str]] = []

    result = segment_video_to_hls(
        video_path=sample_mp4,
        output_dir=hls_root / file_id,
        file_id=file_id,
        segment_seconds=1,
        max_height=720,
        preferred_encoder="libx264",
        on_progress=lambda pct, msg: events.append((pct, msg)),
    )

    playlist_path = Path(result.playlist_path)
    assert is_hls_playlist_ready(playlist_path)
    assert result.segment_count >= 2
    assert result.duration_seconds >= 2.8
    assert result.video_encoder == "libx264"
    assert events[0][0] == 5
    assert events[-1][0] == 100

    playlist_res = client.get(f"/api/hls/{file_id}/playlist.m3u8")
    assert playlist_res.status_code == 200
    assert "application/vnd.apple.mpegurl" in playlist_res.headers["content-type"]
    assert "#EXT-X-ENDLIST" in playlist_res.text
    assert "playlist.m4s" in playlist_res.text
    assert "#EXT-X-BYTERANGE" in playlist_res.text

    m4s_res = client.get(f"/api/hls/{file_id}/playlist.m4s")
    assert m4s_res.status_code == 200
    assert "video/iso.segment" in m4s_res.headers["content-type"]
    assert len(m4s_res.content) > 0

    range_res = client.get(f"/api/hls/{file_id}/playlist.m4s", headers={"Range": "bytes=0-64"})
    assert range_res.status_code == 206
    assert len(range_res.content) == 65
    assert range_res.headers.get("content-range") is not None


@pytest.mark.skipif(not _ffmpeg_available(), reason="ffmpeg/ffprobe not installed")
def test_segment_video_to_legacy_mpegts(tmp_path, monkeypatch):
    sample_mp4 = tmp_path / "sample_ts.mp4"
    _generate_sample_mp4(sample_mp4, with_audio=True)

    hls_root = tmp_path / "hls"
    monkeypatch.setattr(settings, "hls_dir", hls_root)

    file_id = "test-legacy-ts-1"
    result = segment_video_to_hls(
        video_path=sample_mp4,
        output_dir=hls_root / file_id,
        file_id=file_id,
        segment_seconds=1,
        preferred_encoder="libx264",
        segment_type="mpegts",
    )

    playlist_path = Path(result.playlist_path)
    assert is_hls_playlist_ready(playlist_path)
    assert result.segment_count >= 2

    playlist_res = client.get(f"/api/hls/{file_id}/playlist.m3u8")
    assert playlist_res.status_code == 200
    assert "seg_00000.ts" in playlist_res.text

    segment_res = client.get(f"/api/hls/{file_id}/seg_00000.ts")
    assert segment_res.status_code == 200
    assert "video/mp2t" in segment_res.headers["content-type"]
    assert len(segment_res.content) > 0


@pytest.mark.skipif(not _ffmpeg_available(), reason="ffmpeg/ffprobe not installed")
def test_segment_silent_video_to_hls(tmp_path):
    sample_mp4 = tmp_path / "silent.mp4"
    _generate_sample_mp4(sample_mp4, with_audio=False)

    result = segment_video_to_hls(
        video_path=sample_mp4,
        output_dir=tmp_path / "hls" / "silent-1",
        file_id="silent-1",
        segment_seconds=2,
        preferred_encoder="libx264",
    )

    assert is_hls_playlist_ready(Path(result.playlist_path))
    assert result.segment_count >= 1


@pytest.mark.skipif(not _ffmpeg_available(), reason="ffmpeg/ffprobe not installed")
def test_segment_h264_aac_uses_stream_copy_fast_path(tmp_path):
    sample_mp4 = tmp_path / "h264_aac.mp4"
    _generate_sample_mp4(sample_mp4, with_audio=True)

    result = segment_video_to_hls(
        video_path=sample_mp4,
        output_dir=tmp_path / "hls" / "copy-1",
        file_id="copy-1",
        segment_seconds=2,
        max_height=720,
        preferred_encoder="auto",
    )

    assert result.video_encoder == "copy"
    assert is_hls_playlist_ready(Path(result.playlist_path))
    assert result.segment_count >= 1


def test_hls_endpoint_rejects_invalid_assets(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "hls_dir", tmp_path / "hls")

    res_bad_ext = client.get("/api/hls/abc-123/secret.txt")
    assert res_bad_ext.status_code == 400

    res_missing = client.get("/api/hls/abc-123/playlist.m3u8")
    assert res_missing.status_code == 404

