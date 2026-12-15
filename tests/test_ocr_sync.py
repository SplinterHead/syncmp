import shutil
import subprocess
import uuid
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from backend.app.config import settings
from backend.app.main import app
from backend.app.services.ocr import (
    OCRExtractionResult,
    OCRTextEvent,
    extract_chat_ocr_events,
    is_anchor_candidate,
    normalize_ocr_text,
)
from backend.app.services.sync import (
    add_video_to_global_timeline,
    compute_ocr_sync_manifest,
    dedupe_ocr_events,
    estimate_pairwise_offset,
    global_timeline_path,
    load_global_timeline,
)

client = TestClient(app)


def _ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def test_ocr_normalization_and_anchor_heuristics():
    assert is_anchor_candidate("<Grian> wait for me at spawn!") is True
    assert is_anchor_candidate("Scar fell from a high place") is True
    assert is_anchor_candidate("SolidarityGaming joined the game") is True
    assert is_anchor_candidate("FPS 60") is False
    assert normalize_ocr_text("<Grian> Wait for me!!") == "grian wait for me"


def _make_ev(t: float, text: str, conf: float = 0.9) -> OCRTextEvent:
    return OCRTextEvent(
        timestamp_seconds=t,
        text=text,
        normalized_text=normalize_ocr_text(text),
        confidence=conf,
        is_anchor_candidate=is_anchor_candidate(text),
    )


def test_sync_pairwise_and_multi_video_manifest(tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    proc_dir = tmp_path / "processing"
    thumb_dir = tmp_path / "thumbnails"
    hls_dir = tmp_path / "hls"
    upload_dir.mkdir(parents=True)
    proc_dir.mkdir(parents=True)
    thumb_dir.mkdir(parents=True)
    hls_dir.mkdir(parents=True)

    monkeypatch.setattr(settings, "upload_dir", upload_dir)
    monkeypatch.setattr(settings, "processing_dir", proc_dir)
    monkeypatch.setattr(settings, "thumbnails_dir", thumb_dir)
    monkeypatch.setattr(settings, "hls_dir", hls_dir)

    # Create 3 mock video files with deterministic IDs
    files = ["pov_a.mp4", "pov_b.mp4", "pov_c.mp4"]
    ids: dict[str, str] = {}
    for fname in files:
        (upload_dir / fname).write_bytes(b"fake video bytes")
        ids[fname] = str(uuid.uuid5(uuid.NAMESPACE_URL, fname))

    # Timeline ground truth:
    # POV C starts earliest at T=0
    # POV A starts at T=15s
    # POV B starts at T=57s (+42s relative to POV A)
    # Chat lingers for several seconds and includes repeated HUD noise
    hud_spam = [_make_ev(t, "Minecraft 1.21 HUD") for t in (5, 30, 60, 90, 120, 150)]

    events_c = [
        _make_ev(115.0, "<Grian> everyone meet at spawn"),
        _make_ev(117.0, "<Grian> everyone meet at spawn"),
        _make_ev(215.0, "Scar fell from a high place"),
        _make_ev(315.0, "ImpulseSV joined the game"),
        *hud_spam,
    ]
    events_a = [
        _make_ev(100.0, "<Grian> everyone meet at spawn"),
        _make_ev(103.0, "<Grian> everyone meet at spawn"),  # lingering duplicate
        _make_ev(200.0, "Scar fe11 from a high place"),     # slight OCR typo
        _make_ev(300.0, "ImpulseSV joined the game"),
        *hud_spam,
    ]
    events_b = [
        _make_ev(58.0, "<Grian> everyone meet at spawn"),
        _make_ev(158.0, "Scar fell from a high place"),
        _make_ev(258.0, "ImpulseSV joined the game"),
    ]

    for fname, evs, dur in [
        ("pov_a.mp4", events_a, 1000.0),
        ("pov_b.mp4", events_b, 950.0),
        ("pov_c.mp4", events_c, 1100.0),
    ]:
        fid = ids[fname]
        out_path = proc_dir / "sess_test" / fid / "ocr_events.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        res = OCRExtractionResult(
            video_id=fid,
            input_video_path=str(upload_dir / fname),
            output_json_path=str(out_path),
            duration_seconds=dur,
            frames_sampled=100,
            frames_ocr_processed=20,
            total_events=len(evs),
            events=evs,
        )
        out_path.write_text(res.model_dump_json(), encoding="utf-8")

    # Verify HUD spam got stripped by deduper
    deduped_a = dedupe_ocr_events(events_a)
    assert all("minecraft" not in d.norm_text for d in deduped_a)
    assert len(deduped_a) == 3

    offset_ab, conf_ab, anchors_ab = estimate_pairwise_offset(
        ids["pov_a.mp4"],
        deduped_a,
        ids["pov_b.mp4"],
        dedupe_ocr_events(events_b),
    )
    assert offset_ab is not None
    assert abs(offset_ab - 42.0) <= 0.5
    assert conf_ab > 0.5
    assert len(anchors_ab) == 3

    manifest = compute_ocr_sync_manifest()
    assert manifest.synced_count == 3
    by_name = {v.filename: v for v in manifest.videos}
    assert by_name["pov_c.mp4"].offset_seconds == pytest.approx(0.0, abs=0.5)
    assert by_name["pov_a.mp4"].offset_seconds == pytest.approx(15.0, abs=0.5)
    assert by_name["pov_b.mp4"].offset_seconds == pytest.approx(57.0, abs=0.5)

    # Check API endpoints
    api_manifest = client.get("/api/sync/manifest")
    assert api_manifest.status_code == 200
    assert api_manifest.json()["synced_count"] == 3

    api_ocr = client.get(f"/api/sync/ocr/{ids['pov_a.mp4']}")
    assert api_ocr.status_code == 200
    assert api_ocr.json()["ocr"]["total_events"] == len(events_a)
    assert len(api_ocr.json()["anchors"]) >= 1

    # Sync manifest also builds global_timeline.json
    timeline_res = client.get("/api/sync/timeline")
    assert timeline_res.status_code == 200
    tl = timeline_res.json()
    assert tl["total_videos_indexed"] == 3
    assert tl["total_matching_entries"] == 3
    spawn_entry = next(e for e in tl["entries"] if "spawn" in e["normalized_text"])
    assert spawn_entry["video_count"] == 3
    assert spawn_entry["global_timestamp_seconds"] == pytest.approx(115.0, abs=0.6)
    by_vid = {v["filename"]: v for v in spawn_entry["videos"]}
    assert by_vid["pov_c.mp4"]["local_timestamp_seconds"] == pytest.approx(115.0, abs=0.1)
    assert by_vid["pov_a.mp4"]["local_timestamp_seconds"] == pytest.approx(100.0, abs=0.1)
    assert by_vid["pov_b.mp4"]["local_timestamp_seconds"] == pytest.approx(58.0, abs=0.1)


def test_global_timeline_incremental_addition(tmp_path, monkeypatch):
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

    # Create 3 videos; add one at a time to the global timeline
    # Global truth: C starts at T=0, A starts at T=20, B starts at T=50
    specs = {
        "pov_a.mp4": (
            1000.0,
            [
                _make_ev(80.0, "<Grian> everyone meet at spawn"),  # T=100
                _make_ev(180.0, "Scar fell from a high place"),     # T=200
            ],
        ),
        "pov_b.mp4": (
            900.0,
            [
                _make_ev(50.0, "<Grian> everyone meet at spawn"),  # T=100
                _make_ev(150.0, "Scar fell from a high place"),     # T=200
                _make_ev(250.0, "Bdubs discovered the ancient city"),  # T=300 (only B & C)
            ],
        ),
        "pov_c.mp4": (
            1100.0,
            [
                _make_ev(100.0, "<Grian> everyone meet at spawn"),  # T=100
                _make_ev(200.0, "Scar fell from a high place"),     # T=200
                _make_ev(300.0, "Bdubs discovered the ancient city"),  # T=300 (only B & C)
            ],
        ),
    }

    ids: dict[str, str] = {}
    for fname, (dur, evs) in specs.items():
        (upload_dir / fname).write_bytes(b"video")
        fid = str(uuid.uuid5(uuid.NAMESPACE_URL, fname))
        ids[fname] = fid
        out_path = proc_dir / "sess_inc" / fid / "ocr_events.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            OCRExtractionResult(
                video_id=fid,
                input_video_path=str(upload_dir / fname),
                output_json_path=str(out_path),
                duration_seconds=dur,
                frames_sampled=100,
                frames_ocr_processed=10,
                total_events=len(evs),
                events=evs,
            ).model_dump_json(),
            encoding="utf-8",
        )

    # 1st video added: indexed = [A], no cross-video matches yet
    tl1 = add_video_to_global_timeline(ids["pov_a.mp4"])
    assert global_timeline_path().exists()
    assert tl1.total_videos_indexed == 1
    assert tl1.total_matching_entries == 0

    # 2nd video added via API: indexed = [A, B], 2 matching OCR entries appear
    res2 = client.post(f"/api/sync/timeline/add/{ids['pov_b.mp4']}")
    assert res2.status_code == 200
    tl2 = res2.json()
    assert tl2["total_videos_indexed"] == 2
    assert tl2["total_matching_entries"] == 2
    assert all(e["video_count"] == 2 for e in tl2["entries"])

    # 3rd video added: existing entries grow to 3 videos AND B+C exclusive entry is added
    tl3 = add_video_to_global_timeline(ids["pov_c.mp4"])
    assert tl3.total_videos_indexed == 3
    assert tl3.total_matching_entries == 3

    persisted = load_global_timeline()
    assert persisted is not None
    assert persisted.total_matching_entries == 3

    by_text = {e.normalized_text: e for e in persisted.entries}
    spawn = by_text["grian everyone meet at spawn"]
    assert spawn.video_count == 3
    assert spawn.global_timestamp_seconds == pytest.approx(100.0, abs=0.5)
    assert {v.filename: v.local_timestamp_seconds for v in spawn.videos} == pytest.approx(
        {"pov_a.mp4": 80.0, "pov_b.mp4": 50.0, "pov_c.mp4": 100.0},
        abs=0.1,
    )

    ancient = by_text["bdubs discovered the ancient city"]
    assert ancient.video_count == 2
    assert set(ancient.video_ids) == {ids["pov_b.mp4"], ids["pov_c.mp4"]}
    assert ancient.global_timestamp_seconds == pytest.approx(300.0, abs=0.5)

    # Filter query by file_id returns only entries present in pov_a.mp4 (2 of the 3 entries)
    filtered = client.get(f"/api/sync/timeline?file_id={ids['pov_a.mp4']}")
    assert filtered.status_code == 200
    assert filtered.json()["total_matching_entries"] == 2

    # Adding unknown file_id returns 404
    missing = client.post("/api/sync/timeline/add/nonexistent-id")
    assert missing.status_code == 404


@pytest.mark.skipif(not _ffmpeg_available(), reason="ffmpeg/ffprobe not installed")
def test_extract_chat_ocr_events_with_ffmpeg_pipe(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "ocr_model_dir", tmp_path / "models")

    sample_mp4 = tmp_path / "sample_chat.mp4"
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
            "testsrc=duration=2:size=320x180:rate=30",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(sample_mp4),
        ],
        check=True,
    )

    class FakeRapidOCR:
        def __call__(self, image, use_det=True, use_cls=False, use_rec=True):
            assert use_cls is False
            return (
                [
                    ([[10, 10], [200, 10], [200, 30], [10, 30]], "<Grian> hello world", 0.94),
                ],
                [0.01, 0.0, 0.01],
            )

    out_json = tmp_path / "ocr_events.json"
    with patch("backend.app.services.ocr._build_rapidocr_reader", return_value=FakeRapidOCR()):
        result = extract_chat_ocr_events(
            video_path=sample_mp4,
            output_json_path=out_json,
            video_id="test-vid",
            sample_fps=1.0,
        )

    assert out_json.exists()
    assert result.frames_sampled >= 2
    assert result.total_events >= 1
    assert result.events[0].is_anchor_candidate is True
    assert result.events[0].normalized_text == "grian hello world"

    # Verify automatic fallback to EasyOCR when RapidOCR raises ImportError
    class FakeEasyOCR:
        def readtext(self, image, detail=1, paragraph=False):
            return [
                ([[10, 10], [200, 10], [200, 30], [10, 30]], "Etho joined the game", 0.91),
            ]

    fallback_json = tmp_path / "ocr_fallback.json"
    with (
        patch("backend.app.services.ocr._build_rapidocr_reader", side_effect=ImportError("no rapidocr")),
        patch("backend.app.services.ocr._build_easyocr_reader", return_value=FakeEasyOCR()),
    ):
        fallback_result = extract_chat_ocr_events(
            video_path=sample_mp4,
            output_json_path=fallback_json,
            video_id="test-vid-fb",
            sample_fps=1.0,
        )

    assert fallback_result.total_events >= 1
    assert fallback_result.events[0].normalized_text == "etho joined the game"


def test_hsv_and_bright_text_frame_gating():
    import numpy as np
    from backend.app.services.ocr import _evaluate_frame_gate

    h, w = 120, 240
    # 1. Empty dark/gray terrain frame -> skipped
    terrain_bgr = np.full((h, w, 3), 45, dtype=np.uint8)
    should_run, prev_mask = _evaluate_frame_gate(
        terrain_bgr, None, True, color_min_pixels=35, bright_min_pixels=45, mask_diff_min_pixels=30
    )
    assert should_run is False
    assert prev_mask is None

    # 2. Bright white snow without HUD colors -> skipped by HSV gate
    snow_bgr = np.full((h, w, 3), 240, dtype=np.uint8)
    should_run, prev_mask = _evaluate_frame_gate(
        snow_bgr, None, True, color_min_pixels=35, bright_min_pixels=45, mask_diff_min_pixels=30
    )
    assert should_run is False
    assert prev_mask is None

    # 3. Advancement green (§a #55FF55 -> BGR 85, 255, 85) triggers OCR
    adv_bgr = terrain_bgr.copy()
    adv_bgr[20:30, 10:90] = (85, 255, 85)
    should_run, mask1 = _evaluate_frame_gate(
        adv_bgr, None, True, color_min_pixels=35, bright_min_pixels=45, mask_diff_min_pixels=30
    )
    assert should_run is True
    assert mask1 is not None

    # 4. Static lingering advancement with background terrain change -> skipped via mask XOR diff
    adv_moved_bg = np.full((h, w, 3), 90, dtype=np.uint8)
    adv_moved_bg[20:30, 10:90] = (85, 255, 85)
    should_run, mask2 = _evaluate_frame_gate(
        adv_moved_bg, mask1, True, color_min_pixels=35, bright_min_pixels=45, mask_diff_min_pixels=30
    )
    assert should_run is False

    # 5. New yellow join/leave message (§e #FFFF55 -> BGR 85, 255, 255) triggers OCR
    adv_plus_yellow = adv_moved_bg.copy()
    adv_plus_yellow[40:50, 10:100] = (85, 255, 255)
    should_run, _ = _evaluate_frame_gate(
        adv_plus_yellow, mask2, True, color_min_pixels=35, bright_min_pixels=45, mask_diff_min_pixels=30
    )
    assert should_run is True

    # 6. Bright-text fallback gate when color_gate_enabled=False catches bright white glyphs
    white_txt = terrain_bgr.copy()
    white_txt[20:30, 10:80] = (245, 245, 245)
    should_run, _ = _evaluate_frame_gate(
        white_txt, None, False, color_min_pixels=35, bright_min_pixels=45, mask_diff_min_pixels=30
    )
    assert should_run is True


def test_crafting_overlay_dimmed_hsv_gating_and_grass_rejection():
    import cv2
    import numpy as np
    from backend.app.services.ocr import _evaluate_frame_gate, _prepare_ocr_input

    h, w = 140, 400
    dimmed_bg = np.full((h, w, 3), 26, dtype=np.uint8)
    # Optional bright inventory UI panel on the right half (> w // 4 margin)
    dimmed_bg[:, 220:] = (198, 198, 198)

    # 1. Dimmed green (§a under crafting vignette: low V~90, thin crisp text strokes) triggers gate
    dimmed_green = dimmed_bg.copy()
    cv2.putText(dimmed_green, "Smajor1995 [Stone Age]", (12, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (42, 95, 42), 1)
    should_run, m_g = _evaluate_frame_gate(
        dimmed_green, None, True, color_min_pixels=35, bright_min_pixels=45, mask_diff_min_pixels=30
    )
    assert should_run is True
    assert m_g is not None

    # 2. Dimmed yellow (§e under crafting vignette) also triggers gate
    dimmed_yellow = dimmed_bg.copy()
    cv2.putText(dimmed_yellow, "Etho joined the game", (12, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (42, 98, 98), 1)
    should_run_y, _ = _evaluate_frame_gate(
        dimmed_yellow, None, True, color_min_pixels=35, bright_min_pixels=45, mask_diff_min_pixels=30
    )
    assert should_run_y is True

    # 3. _prepare_ocr_input boosts dimmed luminance for RapidOCR legibility
    lifted = _prepare_ocr_input(
        dimmed_green, engine_kind="rapidocr", upscale_factor=1.0, clahe_clip_limit=3.0, enable_binarization=False
    )
    assert int(np.max(lifted[:, :200])) > int(np.max(dimmed_green[:, :200])) + 50

    # 4. Sunlit outdoor green grass background (high median V, asymmetrical yellowish green) is skipped
    grass_bg = np.full((h, w, 3), (45, 115, 78), dtype=np.uint8)
    should_run_grass, _ = _evaluate_frame_gate(
        grass_bg, None, True, color_min_pixels=35, bright_min_pixels=45, mask_diff_min_pixels=30
    )
    assert should_run_grass is False


def test_contrast_adaptive_ocr_preprocessing():
    import numpy as np
    from backend.app.services.ocr import preprocess_chat_frame_for_ocr

    # 1. Dark HUD box with bright text
    h, w = 100, 200
    dark_hud = np.full((h, w), 35, dtype=np.uint8)
    # Add simulated white text stroke
    dark_hud[30:45, 20:180] = 240

    proc = preprocess_chat_frame_for_ocr(
        dark_hud,
        upscale_factor=1.5,
        clahe_clip_limit=3.0,
        enable_binarization=True,
    )

    assert proc.dtype == np.uint8
    assert proc.shape == (int(h * 1.5), int(w * 1.5))
    # Contrast between text and background is amplified
    assert np.max(proc) > np.min(proc)

    # 2. Bright background (e.g. snow/sky) - polarity inversion check
    bright_bg = np.full((h, w), 220, dtype=np.uint8)
    bright_bg[30:45, 20:180] = 30  # dark text on snow

    proc_bright = preprocess_chat_frame_for_ocr(
        bright_bg,
        upscale_factor=2.0,
        clahe_clip_limit=2.0,
        enable_binarization=True,
    )
    assert proc_bright.shape == (h * 2, w * 2)
    assert proc_bright.dtype == np.uint8

    # 3. Disabled binarization (CLAHE only)
    proc_clahe_only = preprocess_chat_frame_for_ocr(
        dark_hud,
        upscale_factor=1.0,
        enable_binarization=False,
    )
    assert proc_clahe_only.shape == (h, w)
    assert proc_clahe_only.dtype == np.uint8


def test_dynamic_ui_scale_region_snapping_and_multiline_bounds():
    import cv2
    import numpy as np
    from backend.app.services.ocr import (
        detect_ui_chat_bounds_from_frames,
        snap_active_chat_region,
    )

    # Simulate a wide large-UI (low-DPI) search envelope (1000x500) with stacked multiline chat
    sh, sw = 500, 1000
    frame = np.full((sh, sw, 3), (40, 60, 35), dtype=np.uint8)
    # Bright smooth distraction block on far right (sky/lava/white wall)
    frame[30:120, 750:960] = (235, 235, 235)
    # Large-UI stacked multiline lines in bottom-left region (line 1 colored green, line 2 white wrap)
    cv2.putText(frame, "GoodTimeWithScar has made the", (12, 320), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (85, 255, 85), 2)
    cv2.putText(frame, "advancement [Stone Age]", (12, 365), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    cropped, (sx, sy, cw, ch) = snap_active_chat_region(frame)
    assert sx == 0
    # Must contain both stacked lines (y=320 and y=365) while excluding right distraction and high sky
    assert sy <= 290
    assert sy + ch >= 380
    assert cw < 760
    assert cropped.shape == (ch, cw, 3)

    # Multi-frame scout calibration snaps tightly to active UI bounds across frames
    search_rect = (sw, sh, 0, 200)
    cal = detect_ui_chat_bounds_from_frames([frame, frame], frame_width=1280, frame_height=720, search_rect=search_rect)
    assert cal is not None
    cal_w, cal_h, cal_x, cal_y = cal
    assert cal_x == 0
    assert cal_w < sw
    assert cal_y <= 200 + 320


def test_multiline_chat_continuation_merging_large_ui():
    from backend.app.services.ocr import _group_ocr_detections

    # Simulate Large-UI / low-DPI Minecraft (~34px tall glyphs) wrapping an advancement & chat across lines
    detections = [
        # Line 1: wrapped advancement prefix (split into 2 horizontal boxes with slight baseline jitter)
        ([[8, 40], [310, 40], [310, 74], [8, 74]], "GoodTimeWithScar has", 0.95),
        ([[318, 44], [520, 44], [520, 78], [318, 78]], "made the", 0.93),
        # Line 2: wrapped advancement completion immediately below
        ([[10, 82], [380, 82], [380, 116], [10, 116]], "advancement [Stone Age]", 0.92),
        # Line 3: distinct new chat message from another player (must NOT merge into advancement)
        ([[8, 126], [490, 126], [490, 160], [8, 160]], "<SolidarityGaming> wait where did", 0.94),
        # Line 4: white wrapped continuation of SolidarityGaming's chat
        ([[10, 168], [260, 168], [260, 202], [10, 202]], "everyone go?", 0.91),
        # Line 5: split advancement where bracket [Suit Up] wraps alone onto next line
        ([[8, 220], [560, 220], [560, 254], [8, 254]], "Etho has made the advancement", 0.96),
        ([[10, 262], [145, 262], [145, 296], [10, 296]], "[Suit Up]", 0.93),
    ]

    grouped = _group_ocr_detections(detections, y_threshold=None, merge_multiline=True)
    texts = [line for line, _ in grouped]
    assert len(texts) == 3
    assert texts[0] == "GoodTimeWithScar has made the advancement [Stone Age]"
    assert texts[1] == "<SolidarityGaming> wait where did everyone go?"
    assert texts[2] == "Etho has made the advancement [Suit Up]"


def test_horizontal_gap_splits_hud_tooltips_from_chat():
    from backend.app.services.ocr import _group_ocr_detections

    # Simulate left-aligned advancement text sharing a horizontal Y band with a far-right hotbar tooltip
    detections = [
        ([[8, 40], [340, 40], [340, 62], [8, 62]], "Smajor1995 has made the", 0.95),
        ([[348, 40], [520, 40], [520, 62], [348, 62]], "advancement [Stone Age]", 0.94),
        ([[640, 40], [740, 40], [740, 62], [640, 62]], "Knockb", 0.90),
    ]
    grouped = _group_ocr_detections(detections, y_threshold=None, merge_multiline=True)
    texts = [line for line, _ in grouped]
    assert texts[0] == "Smajor1995 has made the advancement [Stone Age]"
    assert "Knockb" in texts


def test_ocr_cooldown_consolidation_and_consensus_voting():
    from backend.app.services.ocr import consolidate_ocr_events

    raw = [
        # Numeric HUD junk -> stripped
        _make_ev(9.0, "99299699.99", conf=0.65),
        # Noisy repeated advancement across a short crafting UI cut within 9s window -> 1 clean event at t=36.0s
        OCRTextEvent(
            timestamp_seconds=36.0,
            text="Smajor1995 has made the advancement Coetting Uparade",
            normalized_text=normalize_ocr_text("Smajor1995 has made the advancement Coetting Uparade"),
            confidence=0.80,
            is_anchor_candidate=True,
            scene_id="vid:s012",
        ),
        OCRTextEvent(
            timestamp_seconds=38.0,
            text="Sma.jor1995 has Made the advancement [oetting an Upgrade]",
            normalized_text=normalize_ocr_text("Sma.jor1995 has Made the advancement [oetting an Upgrade]"),
            confidence=0.92,
            is_anchor_candidate=True,
            scene_id="vid:s012",
        ),
        OCRTextEvent(
            timestamp_seconds=40.0,
            text="Smajor1995 has made the advancement [Getting an Upgrade]",
            normalized_text=normalize_ocr_text("Smajor1995 has made the advancement [Getting an Upgrade]"),
            confidence=0.96,
            is_anchor_candidate=True,
            scene_id="vid:s013",
        ),
        OCRTextEvent(
            timestamp_seconds=42.0,
            text="Smajor1995 has made the advancement [Getting an Upgrade]",
            normalized_text=normalize_ocr_text("Smajor1995 has made the advancement [Getting an Upgrade]"),
            confidence=0.95,
            is_anchor_candidate=True,
            scene_id="vid:s013",
        ),
        # Different advancement by same player inside 9s window -> kept separate!
        OCRTextEvent(
            timestamp_seconds=43.0,
            text="Smajor1995 has made the advancement [Stone Age]",
            normalized_text=normalize_ocr_text("Smajor1995 has made the advancement [Stone Age]"),
            confidence=0.94,
            is_anchor_candidate=True,
            scene_id="vid:s013",
        ),
        # Repeat after 9s cooldown expires -> emitted again
        OCRTextEvent(
            timestamp_seconds=50.0,
            text="Smajor1995 has made the advancement [Getting an Upgrade]",
            normalized_text=normalize_ocr_text("Smajor1995 has made the advancement [Getting an Upgrade]"),
            confidence=0.95,
            is_anchor_candidate=True,
            scene_id="vid:s015",
        ),
    ]

    consolidated = consolidate_ocr_events(raw, cooldown_seconds=9.0)
    assert len(consolidated) == 3
    assert consolidated[0].timestamp_seconds == 36.0
    assert consolidated[0].text == "Smajor1995 has made the advancement [Getting an Upgrade]"
    assert consolidated[1].timestamp_seconds == 43.0
    assert "Stone Age" in consolidated[1].text
    assert consolidated[2].timestamp_seconds == 50.0


def test_is_anchor_candidate_rejects_item_tooltips_and_accepts_blown_up():
    assert is_anchor_candidate("When on Body: +6Armour") is False
    assert is_anchor_candidate("When on Feet: +2 Armour") is False
    assert is_anchor_candidate("When in Main Hand: 5 Attack Damage") is False
    assert is_anchor_candidate("Colour: #1D1D21") is False
    assert is_anchor_candidate("GoodTimeWithScar was bloun up by Creeper") is True
    assert is_anchor_candidate("Tango joined the 9ane") is True


def test_series_agnostic_shadow_gate_and_roi_bounds(tmp_path):
    import numpy as np
    from backend.app.services.ocr import (
        _compute_search_envelope,
        _evaluate_frame_gate,
        calibrate_ui_chat_region,
        compute_chat_shadow_glyph_mask,
        detect_ui_chat_bounds_from_frames,
    )

    assert settings.youtube_download_max_height == 1080
    assert settings.hls_max_height == 720
    assert settings.ocr_crop_w <= 0.52
    assert settings.ocr_crop_y + settings.ocr_crop_h <= 0.935

    # 1. Search envelope must cover bottom-left chat up to ~0.932 (1080p GUI scale 2) without hotbar bleed
    sw, sh, sx, sy = _compute_search_envelope(1920, 1080)
    assert sx == 0
    assert sw <= int(1920 * 0.52) + 2
    assert sy + sh <= int(1080 * 0.935) + 2
    assert sy + sh >= int(1080 * 0.925)

    # 1b. Upper-HUD / F3 hits in scout frames must never shrink the bottom chat edge upward
    upper_hud = np.full((sh, sw, 3), (35, 35, 35), dtype=np.uint8)
    for cx in range(16, 220, 6):
        upper_hud[20:34, cx : cx + 2] = (245, 245, 245)
        upper_hud[21:35, cx + 2 : cx + 3] = (40, 40, 40)
    cal = detect_ui_chat_bounds_from_frames([upper_hud, upper_hud], 1920, 1080, (sw, sh, sx, sy))
    assert cal is not None
    assert cal[3] + cal[1] >= sy + sh - 2

    # 2. Pure white glyph strokes (§f) with +1px 4:1 drop shadow trigger generic shadow gate
    frame = np.full((180, 480, 3), (42, 42, 42), dtype=np.uint8)
    for cx in range(16, 180, 6):
        # Vertical 1px stroke + +1px dark drop shadow
        frame[70:84, cx : cx + 2] = (245, 245, 245)
        frame[71:85, cx + 2 : cx + 3] = (50, 50, 50)
        frame[84:85, cx + 1 : cx + 3] = (50, 50, 50)

    sh_mask = compute_chat_shadow_glyph_mask(frame)
    assert int(np.count_nonzero(sh_mask)) >= 35
    should_run, _ = _evaluate_frame_gate(
        frame, None, True, color_min_pixels=35, bright_min_pixels=45, mask_diff_min_pixels=30
    )
    assert should_run is True

    # 3. Failed calibration falls back to settings.ocr_crop_*, never full search_rect
    with patch("backend.app.services.ocr._sample_scout_chat_frames", return_value=[]):
        cw, ch, cx, cy = calibrate_ui_chat_region(
            video_path=tmp_path / "dummy.mp4",
            width=1920,
            height=1080,
            duration_seconds=120.0,
            search_rect=(sw, sh, sx, sy),
        )
    assert (cw, ch, cx, cy) != (sw, sh, sx, sy)
    assert cw <= int(1920 * settings.ocr_crop_w) + 2


def test_multi_dpi_glyph_estimation_upscale_and_deshadow():
    import numpy as np
    from backend.app.services.ocr import (
        estimate_chat_glyph_height,
        resolve_ocr_upscale_factor,
        strip_minecraft_drop_shadow,
    )

    # Construct a frame with ~10px tall left-anchored bitmap strokes + 2px drop shadow
    frame = np.full((160, 400, 3), (40, 40, 40), dtype=np.uint8)
    for cx in range(14, 160, 6):
        frame[60:70, cx : cx + 2] = (235, 235, 235)
        frame[62:72, cx + 2 : cx + 4] = (35, 35, 35)

    measured_h = estimate_chat_glyph_height([frame])
    assert 8.0 <= measured_h <= 14.0

    scale_small, stride_small = resolve_ocr_upscale_factor("auto", glyph_height=10.0)
    assert scale_small == pytest.approx(2.2, abs=0.05)
    assert stride_small == 1

    scale_large, stride_large = resolve_ocr_upscale_factor("auto", glyph_height=21.0)
    assert scale_large == 1.0
    assert stride_large == 2

    # Drop shadow attenuation lifts isolated +2 shadow pixel while keeping bright glyph intact
    deshadow_in = np.full((30, 40, 3), (45, 45, 45), dtype=np.uint8)
    deshadow_in[10:14, 10:14] = (240, 240, 240)
    deshadow_in[15, 15] = (20, 20, 20)  # isolated shadow pixel (+2 from (13, 13))
    stripped = strip_minecraft_drop_shadow(deshadow_in, stride=2)
    assert int(stripped[10, 10, 0]) == 240
    assert int(stripped[15, 15, 0]) > int(deshadow_in[15, 15, 0])


def test_group4_splitting_modded_delimiters_and_session_lexicon():
    from backend.app.services.ocr import split_merged_announcements
    from backend.app.services.sync import _parse_minecraft_event, normalize_collection_with_session_lexicon

    merged = (
        "Grian has made the advancement [Not Today, Thank You] "
        "GoodTineHithScar has Made thetsdvancement [Diamonds!]"
    )
    parts = split_merged_announcements(merged)
    assert len(parts) == 2
    assert "Not Today" in parts[0]
    assert "Diamonds!" in parts[1]

    kind1, p1, msg1 = _parse_minecraft_event("[VIP] Etho » let's go!")
    assert (kind1, p1, msg1) == ("chat", "etho", "let's go!")
    kind2, p2, msg2 = _parse_minecraft_event("Grian >> heading north")
    assert (kind2, p2, msg2) == ("chat", "grian", "heading north")
    assert is_anchor_candidate("[VIP] Etho » let's go!") is True
    assert is_anchor_candidate("Grian >> heading north") is True

    # Two clean videos + one noisy video -> session lexicon learns canonical spellings
    ded = {
        "v1": dedupe_ocr_events([
            _make_ev(10.0, "Renthedog has made the advancement [Festival Goer]", conf=0.96),
            _make_ev(20.0, "<Renthedog> welcome to Festivale", conf=0.95),
        ]),
        "v2": dedupe_ocr_events([
            _make_ev(15.0, "Renthedog has made the advancement [Festival Goer]", conf=0.94),
        ]),
        "v3": dedupe_ocr_events([
            _make_ev(12.0, "Rienthedog has made the advancement [Festivel Goer]", conf=0.81),
        ]),
    }
    learned = normalize_collection_with_session_lexicon(ded)
    assert learned.get("rienthedog") == "renthedog"
    assert "renthedog" in ded["v3"][0].norm_text
    assert "festival goer" in ded["v3"][0].norm_text


@pytest.mark.skipif(not _ffmpeg_available(), reason="ffmpeg/ffprobe not installed")
def test_group5_scrollback_history_and_subsecond_refinement(tmp_path):
    from backend.app.services.ocr import consolidate_ocr_events, refine_event_arrival_timestamps

    # 1. T-key open chat burst at t=100s replaying a line seen 90s earlier -> discarded via 300s sliding history
    raw = [
        _make_ev(10.0, "<Grian> first message", conf=0.95),
        _make_ev(100.0, "<Etho> older chat 1", conf=0.90),
        _make_ev(100.0, "<Etho> older chat 2", conf=0.90),
        _make_ev(100.0, "<Grian> first message", conf=0.95),  # re-revealed in T-key dump 90s later
        _make_ev(100.0, "<Scar> brand new message", conf=0.95),
    ]
    consolidated = consolidate_ocr_events(raw, cooldown_seconds=9.0)
    grian_hits = [e for e in consolidated if "first message" in e.normalized_text]
    assert len(grian_hits) == 1
    assert grian_hits[0].timestamp_seconds == 10.0
    assert any("brand new message" in e.normalized_text for e in consolidated)

    # 2. Sub-second refinement: 3s video, chat text appears at t=1.25s while coarse OCR saw it at t=2.0s
    clip = tmp_path / "subsec.mp4"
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
            "color=c=#282828:s=320x180:r=24:d=1.25",
            "-f",
            "lavfi",
            "-i",
            "color=c=#282828:s=320x180:r=24:d=1.75",
            "-filter_complex",
            "[1:v]drawbox=x=12:y=140:w=140:h=16:color=#55FF55@1:t=fill[b];[0:v][b]concat=n=2:v=1:a=0[v]",
            "-map",
            "[v]",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(clip),
        ],
        check=True,
    )
    ev_in = [_make_ev(2.0, "Grian has made the advancement [Stone Age]", conf=0.95)]
    refined = refine_event_arrival_timestamps(clip, crop_rect=(320, 180, 0, 0), events=ev_in)
    assert 1.1 <= refined[0].timestamp_seconds <= 1.5


def test_structured_fuzzy_phrase_anchor_matching_and_strict_identities():
    from backend.app.services.ocr import parse_minecraft_event
    from backend.app.services.sync import _text_similarity

    # Fuzzy boilerplate variants observed under dim GUI overlays must parse and qualify as anchors
    for txt in (
        "SolidarityGaming has Made the aduancenent [Stone Age]",
        "SolidarityGaming g has made the adyancement [Stone Age]",
        "InTheLittleWood has nade the tudtantenent [Diamonds!]",
        "Renthedog has completed the challcnge [Time for Stew]",
        "Tango joined the 9ane",
        "GoodTimeWithScar mas bloun up by Creeper",
    ):
        assert is_anchor_candidate(txt) is True, txt

    # Casual chat / UI text without structural event phrases must NOT false-positive
    for noise in ("Crafting", "Inventory", "Grian built the wall today", "You left the door open"):
        assert is_anchor_candidate(noise) is False, noise

    k, p, adv = parse_minecraft_event("SolidarityGaming has Made the aduancenent [Stone Age]")
    assert (k, p, adv) == ("advancement", "solidaritygaming", "stone age")

    # High tolerance enforced on player & advancement identity even when phrase is fuzzy
    assert _text_similarity(
        normalize_ocr_text("Renthedog has made the advancement [Stone Age]"),
        normalize_ocr_text("Tango has made the advancement [Stone Age]"),
        {"renthedog", "stone", "age"},
        {"tango", "stone", "age"},
        raw_a="Renthedog has made the advancement [Stone Age]",
        raw_b="Tango has made the advancement [Stone Age]",
    ) == 0.0
    assert _text_similarity(
        normalize_ocr_text("Etho has made the advancement [Stone Age]"),
        normalize_ocr_text("Etho has made the advancement [Suit Up]"),
        {"etho", "stone", "age"},
        {"etho", "suit", "up"},
        raw_a="Etho has made the advancement [Stone Age]",
        raw_b="Etho has made the advancement [Suit Up]",
    ) == 0.0

    # Advancements missing player identity on both sides must not crash SequenceMatcher(None, None, None)
    assert _text_similarity(
        normalize_ocr_text("has made the advancement [Stone Age]"),
        normalize_ocr_text("has made the advancement [Stone Ag]"),
        {"advancement", "stone", "age"},
        {"advancement", "stone", "ag"},
        raw_a="has made the advancement [Stone Age]",
        raw_b="has made the advancement [Stone Ag]",
    ) == 0.0


def test_single_frame_scrollback_dump_suppresses_stale_history():
    from backend.app.services.sync import dedupe_ocr_events

    # Opening chat (`T` key) dumps 5 previously unseen lines simultaneously on one frame:
    # none of them may leak through to invert live chronology against earlier events.
    events = [
        _make_ev(192.5, "Etho has made the advancement [Suit Up]"),
        _make_ev(224.33, "Renthedog has made the advancement [Monster Hunter]"),
        _make_ev(224.33, "ZombieCleo has made the advancement [A Seedy Place]"),
        _make_ev(224.33, "Etho has made the advancement [Acquire Hardware]"),
        _make_ev(224.33, "Grian has made the advancement [Getting an Upgrade]"),
        _make_ev(224.33, "GoodTimeWithScar has made the advancement [Stone Age]"),
        _make_ev(260.08, "ZombieCleo has made the advancement [Getting an Upgrade]"),
    ]
    ded = dedupe_ocr_events(events)
    kept_times = {round(d.timestamp_seconds, 2) for d in ded}
    assert 192.5 in kept_times
    assert 260.08 in kept_times
    assert 224.33 not in kept_times


def test_filter_frame_stacked_anchors_scoped_to_cut_and_burst_frames():
    from backend.app.services.ocr import _filter_frame_stacked_anchors

    a1 = _make_ev(10.0, "Grian has made the advancement [Stone Age]")
    a2 = _make_ev(10.0, "Etho has made the advancement [Stone Age]")
    a3 = _make_ev(10.0, "Tango has made the advancement [Stone Age]")
    a4 = _make_ev(10.0, "Scar has made the advancement [Stone Age]")
    non_anc = OCRTextEvent(
        timestamp_seconds=10.0,
        text="Your game mode has been updated to Spectator Mode",
        normalized_text="your game mode has been updated to spectator mode",
        confidence=0.95,
        is_anchor_candidate=False,
    )

    # 1. Cut-entry with >= 3 stacked anchors + trailing non-anchor -> keeps bottom-most anchor (a3) & non-anchor
    cut_res = _filter_frame_stacked_anchors([a1, a2, a3, non_anc], is_lingering_cut=True)
    assert [e.text for e in cut_res if e.is_anchor_candidate] == [a3.text]
    assert non_anc in cut_res

    # 2. Normal live frame with 2 anchors -> keeps BOTH so simultaneous arrivals & consensus aren't broken
    live_two = _filter_frame_stacked_anchors([a1, a2], is_lingering_cut=False)
    assert [e.text for e in live_two] == [a1.text, a2.text]

    # 3. Single-frame T-key dump (>= 4 anchors on non-cut frame) -> keeps ONLY bottom-most anchor (a4)
    dump_res = _filter_frame_stacked_anchors([a1, a2, a3, a4], is_lingering_cut=False)
    assert [e.text for e in dump_res] == [a4.text]









