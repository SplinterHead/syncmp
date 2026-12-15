import shutil
import subprocess
import uuid
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from backend.app.config import settings
from backend.app.main import app
from backend.app.services.ocr import OCRExtractionResult, OCRTextEvent, extract_chat_ocr_events, is_anchor_candidate, normalize_ocr_text
from backend.app.services.scene_detect import SceneDetectionResult, SceneInterval, detect_video_scenes
from backend.app.services.sync import compute_ocr_sync_manifest
from backend.tasks.pipeline import detect_scenes_task

client = TestClient(app)


def _ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def _make_ev(t: float, text: str, scene_id: str | None = None, conf: float = 0.92) -> OCRTextEvent:
    return OCRTextEvent(
        timestamp_seconds=t,
        text=text,
        normalized_text=normalize_ocr_text(text),
        confidence=conf,
        is_anchor_candidate=is_anchor_candidate(text),
        scene_id=scene_id,
    )


@pytest.mark.skipif(not _ffmpeg_available(), reason="ffmpeg/ffprobe not installed")
def test_detect_video_scenes_and_ocr_scene_tagging(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "processing_dir", tmp_path / "processing")
    monkeypatch.setattr(settings, "ocr_model_dir", tmp_path / "models")

    # Build a synthetic video with an abrupt visual cut at t=2s (color -> testsrc)
    sample_mp4 = tmp_path / "cut_video.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=#55FF55:s=320x180:r=24:d=2",
            "-f",
            "lavfi",
            "-i",
            "testsrc=s=320x180:r=24:d=2",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map",
            "[v]",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(sample_mp4),
        ],
        check=True,
    )

    out_scenes = tmp_path / "processing" / "sess_sc" / "vid-sc" / "scenes.json"
    with patch(
        "backend.app.services.scene_detect._run_scenedetect",
        return_value=[(0.0, 2.0), (2.0, 4.0)],
    ):
        scenes_res = detect_video_scenes(
            video_path=sample_mp4,
            output_json_path=out_scenes,
            video_id="vid-sc",
            min_length_seconds=1.5,
        )

    assert out_scenes.exists()
    assert scenes_res.total_scenes == 2
    assert scenes_res.scenes[0].scene_id == "vid-sc:s000"
    assert scenes_res.scenes[1].scene_id == "vid-sc:s001"

    class FakeReader:
        def readtext(self, image, detail=1, paragraph=False):
            return [([[5, 5], [180, 5], [180, 25], [5, 25]], "<Grian> scene test line", 0.91)]

    out_ocr = tmp_path / "processing" / "sess_sc" / "vid-sc" / "ocr_events.json"
    with patch("backend.app.services.ocr._build_easyocr_reader", return_value=FakeReader()):
        ocr_res = extract_chat_ocr_events(
            video_path=sample_mp4,
            output_json_path=out_ocr,
            video_id="vid-sc",
            sample_fps=1.0,
            ocr_engine="easyocr",
            cooldown_seconds=0.0,
        )

    assert ocr_res.total_events >= 2
    scene_ids_seen = {ev.scene_id for ev in ocr_res.events}
    assert "vid-sc:s000" in scene_ids_seen
    assert "vid-sc:s001" in scene_ids_seen

    api_scenes = client.get("/api/sync/scenes/vid-sc")
    assert api_scenes.status_code == 200
    assert api_scenes.json()["total_scenes"] == 2


def test_detect_scenes_celery_task_reuses_and_runs(tmp_path, monkeypatch):
    from backend.app.services.events import get_active_job, register_active_job

    monkeypatch.setattr(settings, "processing_dir", tmp_path / "processing")
    monkeypatch.setattr(settings, "upload_dir", tmp_path / "uploads")
    (tmp_path / "uploads").mkdir(parents=True, exist_ok=True)
    vid_file = tmp_path / "uploads" / "ep1.mp4"
    vid_file.write_bytes(b"video")
    register_active_job(
        file_id="vid-task",
        filename="ep1.mp4",
        relative_path="ep1.mp4",
        session_id="s1",
    )

    with (
        patch("backend.tasks.pipeline._resolve_video_path", return_value=vid_file),
        patch("backend.tasks.pipeline.detect_video_scenes") as mock_detect,
        patch("backend.tasks.base.publish_progress_event"),
    ):
        mock_detect.return_value = SceneDetectionResult(
            video_id="vid-task",
            input_video_path=str(vid_file),
            output_json_path=str(tmp_path / "processing" / "s1" / "vid-task" / "scenes.json"),
            duration_seconds=120.0,
            total_scenes=3,
            scenes=[
                SceneInterval(scene_id="vid-task:s000", index=0, src_start=0.0, src_end=40.0, duration_seconds=40.0),
                SceneInterval(scene_id="vid-task:s001", index=1, src_start=40.0, src_end=80.0, duration_seconds=40.0),
                SceneInterval(scene_id="vid-task:s002", index=2, src_start=80.0, src_end=120.0, duration_seconds=40.0),
            ],
        )
        res = detect_scenes_task.run({"session_id": "s1", "video_id": "vid-task", "video_path": str(vid_file)})

    assert res["scenes_completed"] is True
    assert res["scene_count"] == 3
    job = get_active_job("vid-task")
    assert job is not None
    assert job.scene_count == 3
    assert job.scenes_ready is True


def test_per_scene_sync_handles_edited_jump_cuts(tmp_path, monkeypatch):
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

    # Creator A is uncut from T=0..1000s (1 scene).
    # Creator B has 2 edited cuts with a 400s jump cut in between:
    #   B Scene 0 (src 0..200s) aligns to T=0..200s (offset 0)
    #   B cut out T=200..600s!
    #   B Scene 1 (src 200..500s) aligns to T=600..900s (offset +400s, global_start=600, global_end=900)
    (upload_dir / "creator_a.mp4").write_bytes(b"a")
    (upload_dir / "creator_b.mp4").write_bytes(b"b")
    id_a = str(uuid.uuid5(uuid.NAMESPACE_URL, "creator_a.mp4"))
    id_b = str(uuid.uuid5(uuid.NAMESPACE_URL, "creator_b.mp4"))

    scenes_a = SceneDetectionResult(
        video_id=id_a,
        input_video_path=str(upload_dir / "creator_a.mp4"),
        output_json_path=str(proc_dir / "s1" / id_a / "scenes.json"),
        duration_seconds=1000.0,
        total_scenes=1,
        scenes=[
            SceneInterval(scene_id=f"{id_a}:s000", index=0, src_start=0.0, src_end=1000.0, duration_seconds=1000.0)
        ],
    )
    scenes_b = SceneDetectionResult(
        video_id=id_b,
        input_video_path=str(upload_dir / "creator_b.mp4"),
        output_json_path=str(proc_dir / "s1" / id_b / "scenes.json"),
        duration_seconds=500.0,
        total_scenes=2,
        scenes=[
            SceneInterval(scene_id=f"{id_b}:s000", index=0, src_start=0.0, src_end=200.0, duration_seconds=200.0),
            SceneInterval(scene_id=f"{id_b}:s001", index=1, src_start=200.0, src_end=500.0, duration_seconds=300.0),
        ],
    )

    for fid, sc in ((id_a, scenes_a), (id_b, scenes_b)):
        p = proc_dir / "s1" / fid / "scenes.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(sc.model_dump_json(), encoding="utf-8")

    events_a = [
        _make_ev(50.0, "<Grian> scene one starts now", f"{id_a}:s000"),
        _make_ev(120.0, "Scar fell from a high place", f"{id_a}:s000"),
        _make_ev(650.0, "<Etho> scene two meeting at spawn", f"{id_a}:s000"),
        _make_ev(780.0, "ImpulseSV joined the game", f"{id_a}:s000"),
    ]
    events_b = [
        _make_ev(50.0, "<Grian> scene one starts now", f"{id_b}:s000"),
        _make_ev(120.0, "Scar fell from a high place", f"{id_b}:s000"),
        _make_ev(250.0, "<Etho> scene two meeting at spawn", f"{id_b}:s001"),
        _make_ev(380.0, "ImpulseSV joined the game", f"{id_b}:s001"),
    ]

    for fid, fname, dur, evs in (
        (id_a, "creator_a.mp4", 1000.0, events_a),
        (id_b, "creator_b.mp4", 500.0, events_b),
    ):
        p = proc_dir / "s1" / fid / "ocr_events.json"
        p.write_text(
            OCRExtractionResult(
                video_id=fid,
                input_video_path=str(upload_dir / fname),
                output_json_path=str(p),
                duration_seconds=dur,
                frames_sampled=100,
                frames_ocr_processed=20,
                total_events=len(evs),
                events=evs,
            ).model_dump_json(),
            encoding="utf-8",
        )

    manifest = compute_ocr_sync_manifest()
    assert manifest.synced_count == 2
    by_name = {v.filename: v for v in manifest.videos}

    b_segs = by_name["creator_b.mp4"].segments
    assert len(b_segs) == 2
    assert b_segs[0].sync_status == "synced"
    assert b_segs[0].global_start == pytest.approx(0.0, abs=0.5)
    assert b_segs[0].global_end == pytest.approx(200.0, abs=0.5)

    assert b_segs[1].sync_status == "synced"
    assert b_segs[1].offset_seconds == pytest.approx(400.0, abs=0.5)
    assert b_segs[1].global_start == pytest.approx(600.0, abs=0.5)
    assert b_segs[1].global_end == pytest.approx(900.0, abs=0.5)

    tl_res = client.get("/api/sync/timeline")
    assert tl_res.status_code == 200
    tl = tl_res.json()
    assert tl["total_matching_entries"] == 4
    etho = next(e for e in tl["entries"] if "meeting at spawn" in e["normalized_text"])
    assert etho["global_timestamp_seconds"] == pytest.approx(650.0, abs=0.5)
    b_match = next(v for v in etho["videos"] if v["file_id"] == id_b)
    assert b_match["scene_id"] == f"{id_b}:s001"
    assert b_match["local_timestamp_seconds"] == pytest.approx(250.0, abs=0.1)


@pytest.mark.skipif(not _ffmpeg_available(), reason="ffmpeg/ffprobe not installed")
def test_scenedetect_defaults_and_real_cut(tmp_path):
    assert settings.scene_min_length_seconds == 4.0
    assert settings.scene_adaptive_threshold == 3.4
    assert settings.scene_black_threshold == 5.0
    assert settings.scene_min_black_frames == 3
    assert settings.scene_frame_skip == 1
    assert settings.scene_downscale_factor == 2

    sample_mp4 = tmp_path / "cut_sample.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=320x180:r=24:d=2.5",
            "-f",
            "lavfi",
            "-i",
            "mandelbrot=s=320x180:r=24",
            "-filter_complex",
            "[1:v]trim=duration=2.5[b];[0:v][b]concat=n=2:v=1:a=0[v]",
            "-map",
            "[v]",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(sample_mp4),
        ],
        check=True,
    )

    out_json = tmp_path / "scenes.json"
    res = detect_video_scenes(
        video_path=sample_mp4,
        output_json_path=out_json,
        video_id="vid-real",
        min_length_seconds=1.5,
        frame_skip=0,
    )
    assert res.total_scenes == 2
    assert res.scenes[0].detection_method in ("transnetv2", "adaptive")
    assert res.scenes[0].src_end == pytest.approx(2.5, abs=0.3)
    assert res.scenes[1].src_start == pytest.approx(2.5, abs=0.3)


def test_global_anchor_graph_multi_perspective_sync(tmp_path, monkeypatch):
    """Test N=3 video graph alignment with transitive anchors (A <-> B <-> C).

    Video A and Video C share ZERO direct anchors. The Global Anchor Graph
    must transitively align Video C through Video B without dropping C or
    requiring an ad-hoc greedy reference track.
    """
    upload_dir = tmp_path / "uploads_graph"
    proc_dir = tmp_path / "processing_graph"
    thumb_dir = tmp_path / "thumbnails_graph"
    hls_dir = tmp_path / "hls_graph"
    for d in (upload_dir, proc_dir, thumb_dir, hls_dir):
        d.mkdir(parents=True)

    monkeypatch.setattr(settings, "upload_dir", upload_dir)
    monkeypatch.setattr(settings, "processing_dir", proc_dir)
    monkeypatch.setattr(settings, "thumbnails_dir", thumb_dir)
    monkeypatch.setattr(settings, "hls_dir", hls_dir)

    (upload_dir / "vid_a.mp4").write_bytes(b"a")
    (upload_dir / "vid_b.mp4").write_bytes(b"b")
    (upload_dir / "vid_c.mp4").write_bytes(b"c")

    id_a = str(uuid.uuid5(uuid.NAMESPACE_URL, "vid_a.mp4"))
    id_b = str(uuid.uuid5(uuid.NAMESPACE_URL, "vid_b.mp4"))
    id_c = str(uuid.uuid5(uuid.NAMESPACE_URL, "vid_c.mp4"))

    scenes_a = SceneDetectionResult(
        video_id=id_a,
        input_video_path=str(upload_dir / "vid_a.mp4"),
        output_json_path=str(proc_dir / "s1" / id_a / "scenes.json"),
        duration_seconds=500.0,
        total_scenes=1,
        scenes=[SceneInterval(scene_id=f"{id_a}:s000", index=0, src_start=0.0, src_end=500.0, duration_seconds=500.0)],
    )
    scenes_b = SceneDetectionResult(
        video_id=id_b,
        input_video_path=str(upload_dir / "vid_b.mp4"),
        output_json_path=str(proc_dir / "s1" / id_b / "scenes.json"),
        duration_seconds=500.0,
        total_scenes=2,
        scenes=[
            SceneInterval(scene_id=f"{id_b}:s000", index=0, src_start=0.0, src_end=180.0, duration_seconds=180.0),
            SceneInterval(scene_id=f"{id_b}:s001", index=1, src_start=180.0, src_end=500.0, duration_seconds=320.0),
        ],
    )
    scenes_c = SceneDetectionResult(
        video_id=id_c,
        input_video_path=str(upload_dir / "vid_c.mp4"),
        output_json_path=str(proc_dir / "s1" / id_c / "scenes.json"),
        duration_seconds=600.0,
        total_scenes=1,
        scenes=[SceneInterval(scene_id=f"{id_c}:s000", index=0, src_start=0.0, src_end=600.0, duration_seconds=600.0)],
    )

    for fid, sc in ((id_a, scenes_a), (id_b, scenes_b), (id_c, scenes_c)):
        p = proc_dir / "s1" / fid / "scenes.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(sc.model_dump_json(), encoding="utf-8")

    # A and B share events 1 and 2
    # B and C share events 3 and 4
    # A and C share NO events!
    events_a = [
        _make_ev(50.0, "<Grian> village meeting starts", f"{id_a}:s000"),
        _make_ev(120.0, "Scar fell from a high place", f"{id_a}:s000"),
    ]
    events_b = [
        _make_ev(70.0, "<Grian> village meeting starts", f"{id_b}:s000"),
        _make_ev(140.0, "Scar fell from a high place", f"{id_b}:s000"),
        _make_ev(250.0, "<Etho> desert outpost meeting", f"{id_b}:s001"),
        _make_ev(350.0, "ImpulseSV reached the goal", f"{id_b}:s001"),
    ]
    events_c = [
        _make_ev(150.0, "<Etho> desert outpost meeting", f"{id_c}:s000"),
        _make_ev(250.0, "ImpulseSV reached the goal", f"{id_c}:s000"),
    ]

    for fid, fname, dur, evs in (
        (id_a, "vid_a.mp4", 500.0, events_a),
        (id_b, "vid_b.mp4", 500.0, events_b),
        (id_c, "vid_c.mp4", 600.0, events_c),
    ):
        p = proc_dir / "s1" / fid / "ocr_events.json"
        p.write_text(
            OCRExtractionResult(
                video_id=fid,
                input_video_path=str(upload_dir / fname),
                output_json_path=str(p),
                duration_seconds=dur,
                frames_sampled=100,
                frames_ocr_processed=20,
                total_events=len(evs),
                events=evs,
            ).model_dump_json(),
            encoding="utf-8",
        )

    manifest = compute_ocr_sync_manifest()
    assert manifest.synced_count == 3
    assert manifest.total_videos == 3

    by_name = {v.filename: v for v in manifest.videos}
    assert by_name["vid_a.mp4"].sync_status == "synced"
    assert by_name["vid_b.mp4"].sync_status == "synced"
    assert by_name["vid_c.mp4"].sync_status == "synced"

    # Verify that Video C's segment is placed and synced via transitive anchor graph
    c_segs = by_name["vid_c.mp4"].segments
    assert len(c_segs) == 1
    assert c_segs[0].sync_status == "synced"
    # Event 3 occurs at:
    # In B: local t=250s (g_time = 250s).
    # In C: event 3 is at local t=150s.
    # Therefore C's global offset is 250 - 150 = +100s, so at local 150s, C is at global 250s!
    assert c_segs[0].offset_seconds == pytest.approx(100.0, abs=1.0)
    assert c_segs[0].global_start == pytest.approx(100.0, abs=1.0)


def test_advancement_bracket_typos_and_truncation_matching():
    from backend.app.services.sync import _text_similarity

    cases_match = [
        (
            "GoodTimeWithScar has made the advancement CStone",
            "GoodTimeWithScar has made the advancement [Stone Age]",
        ),
        (
            "bigbst4tz2 has made the advancement t[oettinganUpgrade]",
            "bigbst4tz2 has made the advancement [oetting",
        ),
        (
            "SolidarityGaming has made the advancement [Getting an Upgrade]",
            "SolidarityGaming g has made the advancement [oetting",
        ),
    ]
    for raw_a, raw_b in cases_match:
        na = normalize_ocr_text(raw_a)
        nb = normalize_ocr_text(raw_b)
        ta = {t for t in na.split() if len(t) >= 2}
        tb = {t for t in nb.split() if len(t) >= 2}
        sim = _text_similarity(na, nb, ta, tb, raw_a=raw_a, raw_b=raw_b)
        assert sim >= 0.78, f"Expected advancement match for {raw_a!r} vs {raw_b!r}, got {sim}"

    raw_d1 = "Grian has made the advancement [Diamonds!]"
    raw_d2 = "Grian has made the advancement [Cover Me With Diamonds]"
    nd1, nd2 = normalize_ocr_text(raw_d1), normalize_ocr_text(raw_d2)
    sim_diff = _text_similarity(
        nd1,
        nd2,
        {t for t in nd1.split() if len(t) >= 2},
        {t for t in nd2.split() if len(t) >= 2},
        raw_a=raw_d1,
        raw_b=raw_d2,
    )
    assert sim_diff == 0.0


def test_split_conflicting_scene_on_undetected_cut(tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads_split"
    proc_dir = tmp_path / "processing_split"
    thumb_dir = tmp_path / "thumbnails_split"
    hls_dir = tmp_path / "hls_split"
    for d in (upload_dir, proc_dir, thumb_dir, hls_dir):
        d.mkdir(parents=True)

    monkeypatch.setattr(settings, "upload_dir", upload_dir)
    monkeypatch.setattr(settings, "processing_dir", proc_dir)
    monkeypatch.setattr(settings, "thumbnails_dir", thumb_dir)
    monkeypatch.setattr(settings, "hls_dir", hls_dir)

    (upload_dir / "alpha.mp4").write_bytes(b"a")
    (upload_dir / "beta.mp4").write_bytes(b"b")
    id_a = str(uuid.uuid5(uuid.NAMESPACE_URL, "alpha.mp4"))
    id_b = str(uuid.uuid5(uuid.NAMESPACE_URL, "beta.mp4"))

    scenes_a = SceneDetectionResult(
        video_id=id_a,
        input_video_path=str(upload_dir / "alpha.mp4"),
        output_json_path=str(proc_dir / "s1" / id_a / "scenes.json"),
        duration_seconds=350.0,
        total_scenes=2,
        scenes=[
            SceneInterval(scene_id=f"{id_a}:s000", index=0, src_start=0.0, src_end=100.0, duration_seconds=100.0),
            SceneInterval(scene_id=f"{id_a}:s001", index=1, src_start=100.0, src_end=350.0, duration_seconds=250.0),
        ],
    )
    # Beta has an undetected jump cut inside s000 between t=50 and t=180
    scenes_b = SceneDetectionResult(
        video_id=id_b,
        input_video_path=str(upload_dir / "beta.mp4"),
        output_json_path=str(proc_dir / "s1" / id_b / "scenes.json"),
        duration_seconds=400.0,
        total_scenes=2,
        scenes=[
            SceneInterval(scene_id=f"{id_b}:s000", index=0, src_start=0.0, src_end=300.0, duration_seconds=300.0),
            SceneInterval(scene_id=f"{id_b}:s001", index=1, src_start=300.0, src_end=400.0, duration_seconds=100.0),
        ],
    )

    for fid, sc in ((id_a, scenes_a), (id_b, scenes_b)):
        p = proc_dir / "s1" / fid / "scenes.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(sc.model_dump_json(), encoding="utf-8")

    events_a = [
        _make_ev(50.0, "<Grian> gathering wood at spawn", f"{id_a}:s000"),
        _make_ev(220.0, "Etho has made the advancement [Suit Up]", f"{id_a}:s001"),
    ]
    events_b = [
        _make_ev(50.0, "<Grian> gathering wood at spawn", f"{id_b}:s000"),
        _make_ev(180.0, "Etho has made the advancement [Suit Up]", f"{id_b}:s000"),
    ]
    for fid, fname, dur, evs in (
        (id_a, "alpha.mp4", 350.0, events_a),
        (id_b, "beta.mp4", 400.0, events_b),
    ):
        p = proc_dir / "s1" / fid / "ocr_events.json"
        p.write_text(
            OCRExtractionResult(
                video_id=fid,
                input_video_path=str(upload_dir / fname),
                output_json_path=str(p),
                duration_seconds=dur,
                frames_sampled=100,
                frames_ocr_processed=20,
                total_events=len(evs),
                events=evs,
            ).model_dump_json(),
            encoding="utf-8",
        )

    manifest = compute_ocr_sync_manifest()
    by_name = {v.filename: v for v in manifest.videos}
    b_segs = by_name["beta.mp4"].segments
    assert len(b_segs) == 3
    assert b_segs[0].scene_id == f"{id_b}:s000_p0"
    assert b_segs[0].offset_seconds == pytest.approx(0.0, abs=0.5)
    assert b_segs[1].scene_id == f"{id_b}:s000_p1"
    assert b_segs[1].offset_seconds == pytest.approx(40.0, abs=0.5)


def test_n_video_dag_topological_order_and_zero_origin(tmp_path, monkeypatch):
    """Ensure N>=3 anchor DAG orders causally before placing and normalizes earliest video to T=0.0."""
    upload_dir = tmp_path / "uploads_topo"
    proc_dir = tmp_path / "processing_topo"
    thumb_dir = tmp_path / "thumbnails_topo"
    hls_dir = tmp_path / "hls_topo"
    for d in (upload_dir, proc_dir, thumb_dir, hls_dir):
        d.mkdir(parents=True)

    monkeypatch.setattr(settings, "upload_dir", upload_dir)
    monkeypatch.setattr(settings, "processing_dir", proc_dir)
    monkeypatch.setattr(settings, "thumbnails_dir", thumb_dir)
    monkeypatch.setattr(settings, "hls_dir", hls_dir)

    for name in ("etho.mp4", "scar.mp4", "grian.mp4"):
        (upload_dir / name).write_bytes(b"v")

    id_e = str(uuid.uuid5(uuid.NAMESPACE_URL, "etho.mp4"))
    id_s = str(uuid.uuid5(uuid.NAMESPACE_URL, "scar.mp4"))
    id_g = str(uuid.uuid5(uuid.NAMESPACE_URL, "grian.mp4"))

    for fid, fname, dur in ((id_e, "etho.mp4", 900.0), (id_s, "scar.mp4", 900.0), (id_g, "grian.mp4", 900.0)):
        p = proc_dir / "s1" / fid / "scenes.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            SceneDetectionResult(
                video_id=fid,
                input_video_path=str(upload_dir / fname),
                output_json_path=str(p),
                duration_seconds=dur,
                total_scenes=2,
                scenes=[
                    SceneInterval(scene_id=f"{fid}:s000", index=0, src_start=0.0, src_end=450.0, duration_seconds=450.0),
                    SceneInterval(scene_id=f"{fid}:s001", index=1, src_start=450.0, src_end=900.0, duration_seconds=450.0),
                ],
            ).model_dump_json(),
            encoding="utf-8",
        )

    # Create scenario where Grian starts first (offset=0), Etho & Scar start later,
    # and late cuts push Grian's macro_off high (+300s) so avg_proj of early 2-video cluster > 3-video cluster.
    events_e = [
        _make_ev(58.0, "SolidarityGaming has made the advancement [Stone Age]", f"{id_e}:s000"),
        _make_ev(102.0, "Tango has made the advancement [Stone Age]", f"{id_e}:s000"),
        _make_ev(500.0, "<Grian> mid episode meet up", f"{id_e}:s001"),
        _make_ev(520.0, "<Etho> sounds good", f"{id_e}:s001"),
        _make_ev(540.0, "<Scar> heading over", f"{id_e}:s001"),
    ]
    events_s = [
        _make_ev(82.0, "Tango has made the advancement [Stone Age]", f"{id_s}:s000"),
        _make_ev(480.0, "<Grian> mid episode meet up", f"{id_s}:s001"),
        _make_ev(500.0, "<Etho> sounds good", f"{id_s}:s001"),
        _make_ev(520.0, "<Scar> heading over", f"{id_s}:s001"),
    ]
    events_g = [
        _make_ev(99.0, "SolidarityGaming has made the advancement [Stone Age]", f"{id_g}:s000"),
        _make_ev(129.0, "Tango has made the advancement [Stone Age]", f"{id_g}:s000"),
        _make_ev(160.0, "<Grian> mid episode meet up", f"{id_g}:s000"),
        _make_ev(180.0, "<Etho> sounds good", f"{id_g}:s000"),
        _make_ev(200.0, "<Scar> heading over", f"{id_g}:s000"),
    ]

    for fid, fname, evs in ((id_e, "etho.mp4", events_e), (id_s, "scar.mp4", events_s), (id_g, "grian.mp4", events_g)):
        p = proc_dir / "s1" / fid / "ocr_events.json"
        p.write_text(
            OCRExtractionResult(
                video_id=fid,
                input_video_path=str(upload_dir / fname),
                output_json_path=str(p),
                duration_seconds=900.0,
                frames_sampled=100,
                frames_ocr_processed=20,
                total_events=len(evs),
                events=evs,
            ).model_dump_json(),
            encoding="utf-8",
        )

    manifest = compute_ocr_sync_manifest()
    min_global_start = min(seg.global_start for v in manifest.videos for seg in v.segments)
    assert min_global_start == pytest.approx(0.0, abs=0.01)

    tl = client.get("/api/sync/timeline").json()
    stone = next(e for e in tl["entries"] if "solidaritygaming" in e["normalized_text"])
    tango = next(e for e in tl["entries"] if "tango" in e["normalized_text"])
    assert stone["global_timestamp_seconds"] < tango["global_timestamp_seconds"]


@pytest.mark.skipif(not _ffmpeg_available(), reason="ffmpeg/ffprobe not installed")
def test_detect_crossfade_and_black_fade_cuts(tmp_path):
    # 1. Cross-dissolve fade between two distinct visual streams (1.0s fade at t=3.0s)
    xfade_mp4 = tmp_path / "crossfade.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=orange:s=320x180:r=24:d=4",
            "-f",
            "lavfi",
            "-i",
            "mandelbrot=s=320x180:r=24",
            "-filter_complex",
            "[1:v]trim=duration=4,setpts=PTS-STARTPTS[b];[0:v][b]xfade=transition=fade:duration=1.0:offset=3.0[v]",
            "-map",
            "[v]",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(xfade_mp4),
        ],
        check=True,
    )
    res_xfade = detect_video_scenes(
        video_path=xfade_mp4,
        output_json_path=tmp_path / "scenes_xfade.json",
        video_id="vid-xfade",
        min_length_seconds=2.0,
        frame_skip=1,
    )
    assert res_xfade.total_scenes == 2
    assert 3.0 <= res_xfade.scenes[0].src_end <= 4.3

    # 1b. Slow 1.8s textured cross-dissolve via TransNetV2
    slow_xfade_mp4 = tmp_path / "slow_crossfade.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=320x180:r=24:d=5",
            "-f",
            "lavfi",
            "-i",
            "mandelbrot=s=320x180:r=24",
            "-filter_complex",
            "[1:v]trim=duration=5,setpts=PTS-STARTPTS[b];[0:v][b]xfade=transition=fade:duration=1.8:offset=3.2[v]",
            "-map",
            "[v]",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(slow_xfade_mp4),
        ],
        check=True,
    )
    res_slow_xfade = detect_video_scenes(
        video_path=slow_xfade_mp4,
        output_json_path=tmp_path / "scenes_slow_xfade.json",
        video_id="vid-slow-xfade",
        detector="transnetv2",
        min_length_seconds=2.0,
        frame_skip=1,
    )
    assert res_slow_xfade.total_scenes == 2
    assert 3.2 <= res_slow_xfade.scenes[0].src_end <= 5.1


def test_transnetv2_peak_extraction_and_auto_fallback(tmp_path):
    import numpy as np
    from backend.app.services.scene_detect import _extract_transnetv2_cuts

    # 1. Contiguous probabilities (hard spike + gradual fade plateau) collapse to 2 distinct cuts
    single = np.zeros(300, dtype=np.float32)
    all_p = np.zeros(300, dtype=np.float32)
    single[49] = 0.95  # hard cut at 2.0s @ 25fps
    all_p[48:52] = 0.70
    all_p[195:210] = [0.2, 0.42, 0.55, 0.68, 0.75, 0.82, 0.79, 0.64, 0.51, 0.41, 0.3, 0.1, 0.1, 0.1, 0.1]

    cuts, scores = _extract_transnetv2_cuts(
        single_preds=single,
        all_preds=all_p,
        effective_fps=25.0,
        threshold=0.4,
        min_length_seconds=2.0,
    )
    assert len(cuts) == 2
    assert abs(cuts[0] - 2.0) <= 0.1
    assert 7.8 <= cuts[1] <= 8.3
    assert scores[cuts[0]] == 95.0
    assert scores[cuts[1]] == 82.0

    # 1b. Slow gradual dissolve plateau (< 0.40 threshold per frame, >= 1.2 area) & dip-to-dark valley
    single_slow = np.zeros(300, dtype=np.float32)
    all_slow = np.zeros(300, dtype=np.float32)
    all_slow[60:85] = 0.25  # 1.0s fade @ 25fps peaking below 0.40
    lumas = np.full(300, 80.0, dtype=np.float32)
    lumas[200:212] = 11.0  # dip-to-dark (e.g. fade-to-black with HUD keeping mean luma ~11)
    cuts_slow, _ = _extract_transnetv2_cuts(
        single_preds=single_slow,
        all_preds=all_slow,
        effective_fps=25.0,
        threshold=0.4,
        min_length_seconds=2.0,
        frame_lumas=lumas,
    )
    assert len(cuts_slow) == 2
    assert 2.4 <= cuts_slow[0] <= 3.5
    assert 8.0 <= cuts_slow[1] <= 8.6

    # Continuous dark cave (luma=10 throughout) must NOT trigger dip-to-dark cuts
    cave_cuts, _ = _extract_transnetv2_cuts(
        single_preds=np.zeros(150, dtype=np.float32),
        all_preds=np.zeros(150, dtype=np.float32),
        effective_fps=25.0,
        threshold=0.4,
        min_length_seconds=2.0,
        frame_lumas=np.full(150, 10.0, dtype=np.float32),
    )
    assert cave_cuts == []

    # 2. Auto detector falls back cleanly to PySceneDetect adaptive when TransNetV2 fails
    clip = tmp_path / "fallback.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=160x90:r=20:d=3",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(clip),
        ],
        check=True,
    )
    with patch("backend.app.services.scene_detect._run_transnetv2", side_effect=RuntimeError("offline")):
        res = detect_video_scenes(
            video_path=clip,
            output_json_path=tmp_path / "scenes_fb.json",
            video_id="vid-fb",
            detector="auto",
        )
    assert res.total_scenes == 1

    # 2. Dip-to-black fade transition (fade out then fade in at t=3.0s)
    dip_mp4 = tmp_path / "dip_black.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=320x180:r=24:d=3.5",
            "-f",
            "lavfi",
            "-i",
            "mandelbrot=s=320x180:r=24",
            "-filter_complex",
            "[0:v]fade=t=out:st=2.5:d=0.6[a];[1:v]trim=duration=3.5,setpts=PTS-STARTPTS,fade=t=in:st=0:d=0.6[b];[a][b]concat=n=2:v=1:a=0[v]",
            "-map",
            "[v]",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(dip_mp4),
        ],
        check=True,
    )
    res_dip = detect_video_scenes(
        video_path=dip_mp4,
        output_json_path=tmp_path / "scenes_dip.json",
        video_id="vid-dip",
        min_length_seconds=2.0,
        frame_skip=1,
    )
    assert res_dip.total_scenes == 2
    assert 2.6 <= res_dip.scenes[0].src_end <= 4.1


@pytest.mark.skipif(not _ffmpeg_available(), reason="ffmpeg/ffprobe not installed")
def test_scenedetect_enforces_native_min_length_with_frame_skip_and_ignores_dark_caves(tmp_path):
    """Verify frame_skip=1 enforces full native min_length_seconds and dark caves do not trigger ThresholdDetector."""
    sample_mp4 = tmp_path / "skip_and_cave.mp4"
    # Segment 0: 4.5s mandelbrot (cut at 4.5s >= 4.0s min)
    # Segment 1: 2.5s dim cave-like clip (rgb 10/10/10 -> luma ~10, > threshold=5.0 and < 4.0s after t=4.5s)
    # Segment 2: 3.0s solid blue (would cut at 7.0s ONLY if min_scene_len were halved by frame_skip=1!)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "mandelbrot=s=320x180:r=24",
            "-f",
            "lavfi",
            "-i",
            "color=c=#0A0A0A:s=320x180:r=24:d=2.5",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=320x180:r=24:d=3.0",
            "-filter_complex",
            "[0:v]trim=duration=4.5,setpts=PTS-STARTPTS[a];[a][1:v][2:v]concat=n=3:v=1:a=0[v]",
            "-map",
            "[v]",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(sample_mp4),
        ],
        check=True,
    )

    res = detect_video_scenes(
        video_path=sample_mp4,
        output_json_path=tmp_path / "scenes_skip_cave.json",
        video_id="vid-skip-cave",
        min_length_seconds=4.0,
        frame_skip=1,
    )
    # Cut at 4.5s is allowed (>= 4.0s); transition at 7.0s (only 2.5s later) must be suppressed even under frame_skip=1,
    # and dim #0A0A0A clip must not fire ThresholdDetector (threshold=5.0).
    assert res.total_scenes == 2
    assert res.scenes[0].src_end == pytest.approx(4.5, abs=0.4)


def test_sync_suppresses_tooltips_and_scrollback_collapse():
    from backend.app.services.sync import _build_global_anchor_targets, dedupe_ocr_events, estimate_pairwise_offset, solve_global_offsets
    from backend.app.services.scene_detect import SceneInterval

    # Video A sees event X at 100s and event Y at 300s (3m20s later)
    ev_a = [
        _make_ev(10.0, "Grian has made the advancement [Stone Age]"),
        _make_ev(100.0, "<Grian> IM ON MY WAY"),
        _make_ev(300.0, "<Tango> Top 10 Reasons"),
        _make_ev(400.0, "<BigB> GG!"),
        _make_ev(410.0, "When on Body: +6Armour"),
    ]
    # Video B sees event X at 120s and event Y at 320s
    ev_b = [
        _make_ev(30.0, "Grian has made the advancement [Stone Age]"),
        _make_ev(120.0, "<Grian> IM ON MY WAY"),
        _make_ev(320.0, "<Tango> Top 10 Reasons"),
        _make_ev(420.0, "<BigB> GG!"),
    ]
    # Video C was away and pressed T at t=250s, revealing 6 lines at once (X stale at top, Y at bottom)
    # plus hovered over armor tooltip matching A's earlier tooltip 1000s off
    ev_c = [
        _make_ev(20.0, "Grian has made the advancement [Stone Age]"),
        _make_ev(50.0, "When on Body: +6Armour"),
        _make_ev(250.0, "<Etho> old line 1"),
        _make_ev(250.0, "<Etho> old line 2"),
        _make_ev(250.0, "<Etho> old line 3"),
        _make_ev(250.0, "<Grian> IM ON MY WAY"),
        _make_ev(250.0, "<Tango> Top 10 Reasons"),
        _make_ev(350.0, "<BigB> GG!"),
    ]

    ded = {vid: dedupe_ocr_events(evs) for vid, evs in [("a", ev_a), ("b", ev_b), ("c", ev_c)]}
    for vid in ded:
        assert all("Armour" not in item.text for item in ded[vid])

    pairs = {}
    edges = []
    vids = ["a", "b", "c"]
    for i in range(len(vids)):
        for j in range(i + 1, len(vids)):
            off, conf, ch = estimate_pairwise_offset(vids[i], ded[vids[i]], vids[j], ded[vids[j]])
            if off is not None and conf > 0 and ch:
                edges.append((vids[i], vids[j], off, conf))
                pairs[(vids[i], vids[j])] = ch

    solved = solve_global_offsets(vids, edges)
    scenes = {vid: [SceneInterval(scene_id=f"{vid}:s0", index=0, src_start=0.0, src_end=500.0, duration_seconds=500.0)] for vid in vids}
    targets = _build_global_anchor_targets(vids, pairs, scenes, solved)

    # Event X (A@100, B@120) must NOT collapse into Event Y (A@300, B@320, C@250)
    map_a = dict(targets["a"])
    assert 100.0 in map_a and 300.0 in map_a
    assert (map_a[300.0] - map_a[100.0]) == pytest.approx(200.0, abs=1.0)


def test_group5_hardened_split_lingering_guard_and_smart_gap_placement():
    from backend.app.services.scene_detect import SceneInterval
    from backend.app.services.sync import _DedupedEvent, _place_video_scenes, _split_conflicting_scenes

    # 1. Scene s001 starts at t=50s; lingering read at t=50.5s (+47s off) and live read at t=51.5s (+55s off)
    # Must NOT split because t_loc - prev_t < 4.0s and t=50.5s is cut-boundary lingering!
    sc = SceneInterval(scene_id="v:s001", index=1, src_start=50.0, src_end=80.0, duration_seconds=30.0)
    per_sc = {
        "v:s001": [
            _DedupedEvent(50.5, "<Grian> lingering", "grian lingering", {"grian", "lingering"}, 0.9, True, is_cut_boundary_lingering=True),
            _DedupedEvent(51.5, "<Etho> live", "etho live", {"etho", "live"}, 0.95, True, is_cut_boundary_lingering=False),
        ]
    }
    res_scenes = _split_conflicting_scenes(
        [sc],
        [(50.5, 97.5), (51.5, 106.5)],
        per_sc,
        {"v:s001": 2},
    )
    assert len(res_scenes) == 1

    # 2. Left-shift unanchored intermediate scenes to play contiguously after ka
    scenes = [
        SceneInterval(scene_id="v:s0", index=0, src_start=0.0, src_end=10.0, duration_seconds=10.0),
        SceneInterval(scene_id="v:s1", index=1, src_start=10.0, src_end=20.0, duration_seconds=10.0, transition_score=2.0),
        SceneInterval(scene_id="v:s2", index=2, src_start=20.0, src_end=30.0, duration_seconds=10.0, transition_score=18.5),
        SceneInterval(scene_id="v:s3", index=3, src_start=30.0, src_end=40.0, duration_seconds=10.0, transition_score=1.5),
    ]
    # s0 anchored at t=5 -> g=5 (s0: 0..10), s3 anchored at t=35 -> g=85 (s3: 80..90).
    # Unanchored s1 (10s) + s2 (10s) both shift left to play immediately after s0 (10..30); 50s slack sits before s3!
    placed = _place_video_scenes(scenes, [(5.0, 5.0), (35.0, 85.0)], macro_conf=0.9, is_synced=True)
    assert placed[0]["g_end"] == 10.0
    assert placed[1]["g_start"] == 10.0
    assert placed[1]["g_end"] == 20.0
    assert placed[2]["g_start"] == 20.0
    assert placed[2]["g_end"] == 30.0
    assert placed[3]["g_start"] == 80.0


def test_anchor_graph_does_not_shift_early_start_from_late_cut_drift():
    from backend.app.services.scene_detect import SceneInterval
    from backend.app.services.sync import _build_global_anchor_targets, dedupe_ocr_events, estimate_pairwise_offset, solve_global_offsets

    # Etho and Grian share Stone Age early (Etho@56s == Grian@98s => Etho starts +42s after Grian)
    # Then Grian cuts 300s before t=900 while Scar has an extra 210s relative to Grian at t=1110
    ev_etho = [
        _make_ev(56.0, "Grian has made the advancement [Stone Age]"),
        _make_ev(100.0, "Tango has made the advancement [Stone Age]"),
        _make_ev(1256.0, "<Smallishbeans> :0"),
    ]
    ev_grian = [
        _make_ev(98.0, "Grian has made the advancement [Stone Age]"),
        _make_ev(142.0, "Tango has made the advancement [Stone Age]"),
        _make_ev(900.0, "<Smallishbeans> :0"),
    ]
    ev_scar = [
        _make_ev(1110.0, "<Smallishbeans> :0"),
        _make_ev(1120.0, "<Renthedog> GG!"),
    ]
    ev_grian.append(_make_ev(910.0, "<Renthedog> GG!"))

    ded = {
        "etho": dedupe_ocr_events(ev_etho),
        "grian": dedupe_ocr_events(ev_grian),
        "scar": dedupe_ocr_events(ev_scar),
    }
    vids = ["etho", "grian", "scar"]
    pairs = {}
    edges = []
    for i in range(len(vids)):
        for j in range(i + 1, len(vids)):
            off, conf, ch = estimate_pairwise_offset(vids[i], ded[vids[i]], vids[j], ded[vids[j]])
            if off is not None and conf > 0 and ch:
                edges.append((vids[i], vids[j], off, conf))
                pairs[(vids[i], vids[j])] = ch

    solved = solve_global_offsets(vids, edges)
    scenes = {
        vid: [SceneInterval(scene_id=f"{vid}:s0", index=0, src_start=0.0, src_end=1500.0, duration_seconds=1500.0)]
        for vid in vids
    }
    targets = _build_global_anchor_targets(vids, pairs, scenes, solved)
    grian_first_t, grian_first_g = targets["grian"][0]
    etho_first_t, etho_first_g = targets["etho"][0]
    # Grian must not be pushed +210s into the future at episode start by Scar's late-episode offset
    assert grian_first_g - grian_first_t == pytest.approx(0.0, abs=1.0)
    assert etho_first_g - etho_first_t == pytest.approx(42.0, abs=1.0)


def test_sync_hardening_rejects_backwards_swap_and_duplicate_pinning():
    from backend.app.services.sync import _extract_monotonic_pairwise_anchors, dedupe_ocr_events

    ev_a = dedupe_ocr_events(
        [
            _make_ev(100.0, "<BdoubleO100> hello"),
            _make_ev(147.0, "BdoubleO100 has made the advancement [Getting an Upgrade]"),
            _make_ev(151.0, "SolidarityGaming has made the advancement [Getting an Upgrade]"),
            _make_ev(160.0, "ZombieCleo has made the advancement [A Seedy Place]"),
        ]
    )
    # Video B has Solidarity slightly inverted before BdoubleO (-0.7s while A advances +4.0s)
    # and a duplicate lingering mention of BdoubleO's chat message 8s later in B.
    ev_b = dedupe_ocr_events(
        [
            _make_ev(60.0, "<BdoubleO100> hello"),
            _make_ev(102.3, "SolidarityGaming has made the advancement [Getting an Upgrade]"),
            _make_ev(103.0, "BdoubleO100 has made the advancement [Getting an Upgrade]"),
            _make_ev(112.0, "ZombieCleo has made the advancement [A Seedy Place]"),
        ]
    )
    chain = _extract_monotonic_pairwise_anchors("a", ev_a, "b", ev_b)
    # Must never include both 147->103.0 and 151->102.3 (backwards reversal when A jumped +4s)
    for idx in range(1, len(chain)):
        dt_a = chain[idx].time_a_seconds - chain[idx - 1].time_a_seconds
        dt_b = chain[idx].time_b_seconds - chain[idx - 1].time_b_seconds
        if dt_a > 2.0:
            assert dt_b >= 0.0
        if dt_b > 2.0:
            assert dt_a >= 0.0


def test_sync_hardening_splits_endpoint_step_cut_and_uses_modal_consensus():
    from backend.app.services.scene_detect import SceneInterval
    from backend.app.services.sync import (
        _DedupedEvent,
        _eliminate_global_dead_air,
        _filter_lingering_anchor_targets,
        _place_video_scenes,
        _split_conflicting_scenes,
    )

    # 1. Endpoint step change (e.g. undetected jump cut at end or start of scene) MUST split
    sc = SceneInterval(scene_id="v:s007", index=1, src_start=52.0, src_end=73.0, duration_seconds=21.0)
    tgts = [(54.0, 64.0), (62.0, 72.0), (63.5, 73.5), (71.5, 93.0)]
    split = _split_conflicting_scenes([sc], tgts, {"v:s007": []}, {"v:s007": 4})
    assert len(split) == 2
    assert split[0].src_end == pytest.approx(67.5, abs=0.1)

    # 2. Lingering cut-boundary targets must be dropped when live targets exist for the scene
    evs = {
        "v:s009": [
            _DedupedEvent(114.0, "Etho Stone Age", "etho stone age", {"etho", "stone"}, 0.9, True, is_cut_boundary_lingering=True),
            _DedupedEvent(119.0, "InTheLittleWood Upgrade", "inthelittlewood upgrade", {"inthelittlewood"}, 0.95, True, is_cut_boundary_lingering=False),
        ]
    }
    sc9 = SceneInterval(scene_id="v:s009", index=2, src_start=113.5, src_end=120.0, duration_seconds=6.5)
    filtered = _filter_lingering_anchor_targets([sc9], [(114.0, 135.5), (119.0, 147.0)], evs)
    assert filtered == [(119.0, 147.0)]

    # 3. Modal consensus ignores a single rogue outlier if unsplit, preventing scene drag
    placed = _place_video_scenes([sc9], [(114.0, 120.0), (118.0, 146.0), (119.0, 147.0)], macro_conf=0.9, is_synced=True)
    assert placed[0]["g_start"] == pytest.approx(141.5, abs=0.2)

    # 4. _eliminate_global_dead_air collapses intervals where zero streams are active
    placed_multi = {
        "v1": [
            {"scene": sc, "g_start": 0.0, "g_end": 10.0, "status": "synced", "conf": 0.9},
            {"scene": sc9, "g_start": 14.0, "g_end": 25.0, "status": "synced", "conf": 0.9},
        ],
        "v2": [
            {"scene": sc, "g_start": 2.0, "g_end": 10.5, "status": "synced", "conf": 0.9},
            {"scene": sc9, "g_start": 13.5, "g_end": 22.0, "status": "synced", "conf": 0.9},
        ],
    }
    _eliminate_global_dead_air(placed_multi)
    # Dead air was [10.5 .. 13.5] (3.0s); segments after 13.5 shift left by 3.0s -> overlap continuously at 10.5s!
    assert placed_multi["v2"][1]["g_start"] == pytest.approx(10.5, abs=0.01)
    assert placed_multi["v1"][1]["g_start"] == pytest.approx(11.0, abs=0.01)


def test_solo_video_manifest_is_synced_and_contiguous(tmp_path, monkeypatch):
    from backend.app.config import settings
    from backend.app.services.ocr import OCRExtractionResult, OCRTextEvent
    from backend.app.services.scene_detect import SceneDetectionResult, SceneInterval
    from backend.app.services.sync import compute_ocr_sync_manifest

    proc_dir = tmp_path / "processing"
    monkeypatch.setattr(settings, "processing_dir", proc_dir)
    monkeypatch.setattr(settings, "upload_dir", tmp_path / "uploads")

    fid = "solo-vid"
    sess_dir = proc_dir / "solo_sess" / fid
    sess_dir.mkdir(parents=True, exist_ok=True)

    scenes = [
        SceneInterval(scene_id=f"{fid}:s000", index=0, src_start=0.0, src_end=12.5, duration_seconds=12.5),
        SceneInterval(scene_id=f"{fid}:s001", index=1, src_start=12.5, src_end=30.0, duration_seconds=17.5),
    ]
    (sess_dir / "scenes.json").write_text(
        SceneDetectionResult(
            video_id=fid,
            input_video_path="uploads/solo.mp4",
            output_json_path=str(sess_dir / "scenes.json"),
            duration_seconds=30.0,
            total_scenes=2,
            scenes=scenes,
        ).model_dump_json(),
        encoding="utf-8",
    )
    (sess_dir / "ocr_events.json").write_text(
        OCRExtractionResult(
            video_id=fid,
            input_video_path="uploads/solo.mp4",
            output_json_path=str(sess_dir / "ocr_events.json"),
            duration_seconds=30.0,
            frames_sampled=60,
            frames_ocr_processed=10,
            total_events=1,
            events=[
                OCRTextEvent(
                    timestamp_seconds=5.0,
                    text="Solo event",
                    normalized_text="solo event",
                    confidence=0.95,
                    scene_id=f"{fid}:s000",
                )
            ],
        ).model_dump_json(),
        encoding="utf-8",
    )

    with patch(
        "backend.app.services.sync._collect_uploaded_videos",
        return_value=[(fid, "solo.mp4", 30.0)],
    ):
        manifest = compute_ocr_sync_manifest()
    assert manifest.synced_count == 1
    assert manifest.global_duration_seconds == 30.0
    entry = manifest.videos[0]
    assert entry.sync_status == "synced"
    assert entry.offset_seconds == 0.0
    assert [(s.global_start, s.global_end, s.sync_status) for s in entry.segments] == [
        (0.0, 12.5, "synced"),
        (12.5, 30.0, "synced"),
    ]








