import json
import uuid
from pathlib import Path

import pytest

from unittest.mock import patch

from backend.app.config import settings
from backend.app.services.ocr import OCRExtractionResult, OCRTextEvent
from backend.app.services.scene_detect import SceneDetectionResult, SceneInterval
from backend.app.services.stt import SegmentTiming, TranscriptionResult, WordTiming
from backend.app.services.stt_sync import (
    build_transcript_index,
    compute_token_specificity,
    extract_spoken_words,
    find_stt_lexical_candidates,
)
from backend.app.services.sync import (
    OCRAnchorMatch,
    SyncedSceneSegment,
    _build_global_anchor_targets,
    _split_conflicting_scenes,
    compute_ocr_sync_manifest,
    estimate_pairwise_offset,
)


def _fid(filename: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, filename))


def _make_words_segment(
    seg_id: int,
    tokens_with_times: list[tuple[str, float, float, float]],
) -> SegmentTiming:
    words = [
        WordTiming(word=w, start=round(s, 3), end=round(e, 3), probability=p)
        for w, s, e, p in tokens_with_times
    ]
    text = " ".join(w for w, _, _, _ in tokens_with_times)
    start = tokens_with_times[0][1] if tokens_with_times else 0.0
    end = tokens_with_times[-1][2] if tokens_with_times else 0.0
    return SegmentTiming(id=seg_id, start=start, end=end, text=text, words=words)


def _timed_sentence(
    phrase: str,
    start_t: float,
    step: float = 0.28,
    prob: float = 0.94,
) -> list[tuple[str, float, float, float]]:
    parts = phrase.split()
    out: list[tuple[str, float, float, float]] = []
    cur = start_t
    for p in parts:
        out.append((p, cur, cur + step * 0.85, prob))
        cur += step
    return out


def _write_transcript(
    proc_dir: Path,
    session_id: str,
    file_id: str,
    duration: float,
    segments: list[SegmentTiming],
) -> None:
    out = proc_dir / session_id / file_id / "transcript.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    res = TranscriptionResult(
        wav_path=str(out.parent / "audio_16k.wav"),
        language="en",
        language_probability=0.99,
        duration_seconds=duration,
        total_segments=len(segments),
        segments=segments,
    )
    out.write_text(res.model_dump_json(), encoding="utf-8")


def _write_ocr(
    proc_dir: Path,
    session_id: str,
    file_id: str,
    duration: float,
    events: list[OCRTextEvent],
) -> None:
    out = proc_dir / session_id / file_id / "ocr_events.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    res = OCRExtractionResult(
        video_id=file_id,
        input_video_path=f"uploads/{file_id}.mp4",
        output_json_path=str(out),
        duration_seconds=duration,
        frames_sampled=int(duration),
        frames_ocr_processed=len(events),
        total_events=len(events),
        events=events,
    )
    out.write_text(res.model_dump_json(), encoding="utf-8")


def _write_scenes(
    proc_dir: Path,
    session_id: str,
    file_id: str,
    duration: float,
    intervals: list[tuple[float, float]],
) -> None:
    out = proc_dir / session_id / file_id / "scenes.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    scenes = [
        SceneInterval(
            scene_id=f"{file_id}:s{i:03d}",
            index=i,
            src_start=s0,
            src_end=s1,
            duration_seconds=round(s1 - s0, 3),
            detection_method="adaptive",
        )
        for i, (s0, s1) in enumerate(intervals)
    ]
    res = SceneDetectionResult(
        video_id=file_id,
        input_video_path=f"uploads/{file_id}.mp4",
        output_json_path=str(out),
        duration_seconds=duration,
        total_scenes=len(scenes),
        scenes=scenes,
    )
    out.write_text(res.model_dump_json(), encoding="utf-8")


def test_stt_cross_segment_word_timestamp_matching():
    # Video A splits across two Whisper segments;
    # Video B is shifted by -42.30s (B starts 42.30s after A) in real world time,
    # while Whisper mis-transcribes plural/apostrophe on "theres"/"creepers" and drops "the".
    t_a = TranscriptionResult(
        wav_path="a.wav",
        language="en",
        language_probability=0.99,
        duration_seconds=120.0,
        total_segments=2,
        segments=[
            _make_words_segment(
                0,
                _timed_sentence("watch out there is charged creeper", 60.0, step=0.30),
            ),
            _make_words_segment(
                1,
                _timed_sentence("standing right beside the nether portal", 62.10, step=0.30),
            ),
        ],
    )
    t_b = TranscriptionResult(
        wav_path="b.wav",
        language="en",
        language_probability=0.99,
        duration_seconds=100.0,
        total_segments=1,
        segments=[
            _make_words_segment(
                0,
                [
                    ("watch", 17.70, 17.95, 0.95),
                    ("out", 18.00, 18.25, 0.95),
                    ("theres", 18.30, 18.60, 0.88),
                    ("charged", 18.92, 19.16, 0.94),
                    ("creepers", 19.22, 19.48, 0.92),
                    ("standing", 19.80, 20.05, 0.94),
                    ("right", 20.10, 20.34, 0.95),
                    ("beside", 20.40, 20.65, 0.94),
                    ("nether", 21.00, 21.25, 0.96),
                    ("portal", 21.30, 21.55, 0.96),
                ],
            ),
        ],
    )

    words_by_id = {"a": extract_spoken_words(t_a), "b": extract_spoken_words(t_b)}
    specs = compute_token_specificity(words_by_id)
    cands = find_stt_lexical_candidates(
        "a", words_by_id["a"], specs["a"],
        "b", words_by_id["b"], specs["b"],
    )

    assert len(cands) >= 1
    best = cands[0]
    offset = best.time_a_seconds - best.time_b_seconds
    assert offset == pytest.approx(42.30, abs=0.35)
    assert best.similarity >= 0.80
    assert best.matched_content_count >= 4


def test_stt_rejects_conversational_filler_and_hallucinations():
    t_a = TranscriptionResult(
        wav_path="a.wav",
        language="en",
        language_probability=0.99,
        duration_seconds=120.0,
        total_segments=2,
        segments=[
            _make_words_segment(0, _timed_sentence("oh my god yeah wait what are you doing right now", 15.0)),
            _make_words_segment(1, _timed_sentence("thank you for watching please subscribe to my channel", 90.0, prob=0.55)),
        ],
    )
    t_b = TranscriptionResult(
        wav_path="b.wav",
        language="en",
        language_probability=0.99,
        duration_seconds=120.0,
        total_segments=2,
        segments=[
            _make_words_segment(0, _timed_sentence("oh my god yeah wait what are you doing right now", 52.0)),
            _make_words_segment(1, _timed_sentence("thank you for watching please subscribe to my channel", 105.0, prob=0.52)),
        ],
    )

    words_by_id = {"a": extract_spoken_words(t_a), "b": extract_spoken_words(t_b)}
    specs = compute_token_specificity(words_by_id)
    cands = find_stt_lexical_candidates(
        "a", words_by_id["a"], specs["a"],
        "b", words_by_id["b"], specs["b"],
    )

    assert cands == []


def test_stt_bridges_silent_chat_jump_cut_between_ocr_anchors(tmp_path, monkeypatch):
    up_dir = tmp_path / "uploads"
    proc_dir = tmp_path / "processing"
    thumb_dir = tmp_path / "thumbnails"
    up_dir.mkdir()
    proc_dir.mkdir()
    thumb_dir.mkdir()

    monkeypatch.setattr(settings, "upload_dir", up_dir)
    monkeypatch.setattr(settings, "processing_dir", proc_dir)
    monkeypatch.setattr(settings, "thumbnails_dir", thumb_dir)

    for name in ("vid_a.mp4", "vid_b.mp4"):
        (up_dir / name).write_bytes(b"video")

    fid_a = _fid("vid_a.mp4")
    fid_b = _fid("vid_b.mp4")

    # Scenario:
    # Real server time 0..300s.
    # - Global 10s: OCR advancement <Grian> found diamonds (both A & B start together at 0s).
    # - Video B cuts out 40s during quiet mining [30s..70s] so B's scene 1 (src 30..200)
    #   actually corresponds to global [70..240] (offset = +40.0s)!
    # - Zero OCR messages occur in [70..240]! Only spoken Whisper dialogue anchors Scene 1.
    _write_scenes(proc_dir, "s1", fid_a, 280.0, [(0.0, 280.0)])
    _write_scenes(proc_dir, "s1", fid_b, 240.0, [(0.0, 30.0), (30.0, 240.0)])

    _write_ocr(
        proc_dir,
        "s1",
        fid_a,
        280.0,
        [
            OCRTextEvent(timestamp_seconds=10.0, text="Grian has made the advancement [Diamonds!]", normalized_text="grian has made the advancement diamonds", confidence=0.95),
            OCRTextEvent(timestamp_seconds=220.0, text="GoodTimesWithScar fell from a high place", normalized_text="goodtimeswithscar fell from a high place", confidence=0.95),
        ],
    )
    _write_ocr(
        proc_dir,
        "s1",
        fid_b,
        240.0,
        [
            OCRTextEvent(timestamp_seconds=10.0, text="Grian has made the advancement [Diamonds!]", normalized_text="grian has made the advancement diamonds", confidence=0.95),
            OCRTextEvent(timestamp_seconds=180.0, text="GoodTimesWithScar fell from a high place", normalized_text="goodtimeswithscar fell from a high place", confidence=0.95),
        ],
    )

    # Spoken dialogue inside Scene 1 of vid_b (t_A=95.0 vs t_B=55.0 => diff=+40.0)
    # and another spoken exchange (t_A=135.0 vs t_B=95.0 => diff=+40.0)
    _write_transcript(
        proc_dir,
        "s1",
        fid_a,
        280.0,
        [
            _make_words_segment(0, _timed_sentence("let us trade thirty emeralds with the wandering trader", 95.0)),
            _make_words_segment(1, _timed_sentence("beware the crimson forest hoglins near the bastion", 135.0)),
        ],
    )
    _write_transcript(
        proc_dir,
        "s1",
        fid_b,
        240.0,
        [
            _make_words_segment(0, _timed_sentence("let us trade 30 emeralds with the wandering trader", 55.0)),
            _make_words_segment(1, _timed_sentence("beware crimson forest hoglins near bastion", 95.0)),
        ],
    )

    manifest = compute_ocr_sync_manifest()
    by_id = {v.file_id: v for v in manifest.videos}
    assert by_id[fid_a].sync_status == "synced"
    assert by_id[fid_b].sync_status == "synced"

    # fid_b:s000 starts at global 0.0 (offset 0.0), fid_b:s001 jumps across the 40s cut to global 70.0!
    assert len(by_id[fid_b].segments) == 2
    assert by_id[fid_b].segments[0].global_start == pytest.approx(0.0, abs=0.5)
    assert by_id[fid_b].segments[1].global_start == pytest.approx(70.0, abs=0.6)
    assert any(a.source == "stt" for a in manifest.anchors)
    assert any(a.source == "ocr" for a in manifest.anchors)


def test_pure_stt_three_video_sync_without_ocr(tmp_path, monkeypatch):
    up_dir = tmp_path / "uploads"
    proc_dir = tmp_path / "processing"
    thumb_dir = tmp_path / "thumbnails"
    up_dir.mkdir()
    proc_dir.mkdir()
    thumb_dir.mkdir()

    monkeypatch.setattr(settings, "upload_dir", up_dir)
    monkeypatch.setattr(settings, "processing_dir", proc_dir)
    monkeypatch.setattr(settings, "thumbnails_dir", thumb_dir)

    fid1, fid2, fid3 = _fid("pov_1.mp4"), _fid("pov_2.mp4"), _fid("pov_3.mp4")
    for name, fid in (("pov_1.mp4", fid1), ("pov_2.mp4", fid2), ("pov_3.mp4", fid3)):
        (up_dir / name).write_bytes(b"video")
        _write_scenes(proc_dir, "s_pure", fid, 180.0, [(0.0, 180.0)])

    # Zero OCR files exist at all! Pure Whisper STT word timestamps synchronize all 3 POVs:
    # pov_2 lags pov_1 by +12.0s (event at t_1=30 -> t_2=18, i.e., offset_2 = +12)
    # pov_3 starts earlier than pov_1 by -8.0s (event at t_1=30 -> t_3=38, i.e., offset_3 = -8 -> normalized min_g shifts)
    _write_transcript(
        proc_dir,
        "s_pure",
        fid1,
        180.0,
        [
            _make_words_segment(0, _timed_sentence("check out the giant terracotta fortress above the canyon", 30.0)),
            _make_words_segment(1, _timed_sentence("bring obsidian buckets before lighting the nether portal", 110.0)),
        ],
    )
    _write_transcript(
        proc_dir,
        "s_pure",
        fid2,
        180.0,
        [
            _make_words_segment(0, _timed_sentence("check out giant terracotta fortress above the canyon", 18.0)),
            _make_words_segment(1, _timed_sentence("bring obsidian buckets before lighting the nether portal", 98.0)),
        ],
    )
    _write_transcript(
        proc_dir,
        "s_pure",
        fid3,
        180.0,
        [
            _make_words_segment(0, _timed_sentence("check out the giant terracotta fortress above the canyon", 38.0)),
            _make_words_segment(1, _timed_sentence("bring obsidian buckets before lighting nether portal", 118.0)),
        ],
    )

    manifest = compute_ocr_sync_manifest()
    assert manifest.synced_count == 3
    by_id = {v.file_id: v for v in manifest.videos}
    # Verify accurate relative alignments across all 3 POVs
    o1, o2, o3 = by_id[fid1].offset_seconds, by_id[fid2].offset_seconds, by_id[fid3].offset_seconds
    assert (o2 - o1) == pytest.approx(12.0, abs=0.6)
    assert (o1 - o3) == pytest.approx(8.0, abs=0.6)
    assert all(a.source == "stt" for a in manifest.anchors)
    assert by_id[fid1].ocr_anchor_count == 0
    assert by_id[fid1].stt_anchor_count >= 2


def test_stt_repeated_phrase_disambiguated_by_monotonic_dp():
    # Video B repeats the same distinct phrase at t=20s AND t=180s.
    # Because surrounding anchors align at offset 0.0 (t_a=50 vs t_b=50, t_a=120 vs t_b=120),
    # monotonic DP must pick (t_a=20, t_b=20) rather than jumping backwards to (20, 180).
    t_a = TranscriptionResult(
        wav_path="a.wav",
        language="en",
        language_probability=0.99,
        duration_seconds=220.0,
        total_segments=3,
        segments=[
            _make_words_segment(0, _timed_sentence("watch out for the emerald golem patrol", 20.0)),
            _make_words_segment(1, _timed_sentence("place birch scaffolding beside the prismarine temple", 65.0)),
            _make_words_segment(2, _timed_sentence("harvest glowberries beneath the dripstone cavern", 120.0)),
        ],
    )
    t_b = TranscriptionResult(
        wav_path="b.wav",
        language="en",
        language_probability=0.99,
        duration_seconds=220.0,
        total_segments=4,
        segments=[
            _make_words_segment(0, _timed_sentence("watch out for the emerald golem patrol", 20.0)),
            _make_words_segment(1, _timed_sentence("place birch scaffolding beside the prismarine temple", 65.0)),
            _make_words_segment(2, _timed_sentence("harvest glowberries beneath the dripstone cavern", 120.0)),
            _make_words_segment(3, _timed_sentence("watch out for the emerald golem patrol", 180.0)),
        ],
    )

    words_by_id = {"a": extract_spoken_words(t_a), "b": extract_spoken_words(t_b)}
    specs = compute_token_specificity(words_by_id)
    stt_cands = find_stt_lexical_candidates(
        "a", words_by_id["a"], specs["a"],
        "b", words_by_id["b"], specs["b"],
    )
    off, conf, chain = estimate_pairwise_offset("a", [], "b", [], stt_candidates=stt_cands)
    assert off == pytest.approx(0.0, abs=0.2)
    assert conf > 0.5
    assert len(chain) == 3
    assert [a.time_b_seconds for a in chain] == [
        pytest.approx(20.0, abs=0.3),
        pytest.approx(65.0, abs=0.3),
        pytest.approx(120.0, abs=0.3),
    ]


def test_stt_rejects_independent_youtube_intros_and_outros():
    # Two creators record independent solo YouTube intros/outros naming the same series & episode
    t_a = TranscriptionResult(
        wav_path="a.wav",
        language="en",
        language_probability=0.99,
        duration_seconds=300.0,
        total_segments=2,
        segments=[
            _make_words_segment(0, _timed_sentence("hello everyone welcome back to third life episode four", 2.0)),
            _make_words_segment(1, _timed_sentence("hope you enjoyed this episode see you next time", 285.0)),
        ],
    )
    t_b = TranscriptionResult(
        wav_path="b.wav",
        language="en",
        language_probability=0.99,
        duration_seconds=300.0,
        total_segments=2,
        segments=[
            _make_words_segment(0, _timed_sentence("hey guys welcome back to third life episode four", 4.0)),
            _make_words_segment(1, _timed_sentence("hope you guys enjoyed this episode see you next time", 282.0)),
        ],
    )

    words_by_id = {"a": extract_spoken_words(t_a), "b": extract_spoken_words(t_b)}
    durations = {"a": 300.0, "b": 300.0}
    specs = compute_token_specificity(words_by_id, durations_by_video=durations)
    idx_a = build_transcript_index(words_by_id["a"], duration_seconds=300.0)
    idx_b = build_transcript_index(words_by_id["b"], duration_seconds=300.0)

    cands = find_stt_lexical_candidates(
        "a", words_by_id["a"], specs["a"],
        "b", words_by_id["b"], specs["b"],
        index_a=idx_a,
        index_b=idx_b,
    )
    off, conf, chain = estimate_pairwise_offset("a", [], "b", [], stt_candidates=cands)
    assert off is None
    assert conf == 0.0
    assert chain == []


def test_stt_normalizes_spoken_numbers_phonetics_and_leading_stopword_stretch():
    # Whisper A stretches leading stopword "so" across 1.1s of pre-speech silence,
    # transcribes "thirty two", "grian", and "nether";
    # Whisper B transcribes "32", "green", and "neither" shifted by exact -25.0s.
    seg_a = _make_words_segment(
        0,
        [
            ("so", 78.90, 79.95, 0.80),  # stretched leading stopword (+1.1s early)
            ("thirty", 80.00, 80.25, 0.94),
            ("two", 80.28, 80.50, 0.94),
            ("diamonds", 80.60, 80.95, 0.96),
            ("with", 81.00, 81.15, 0.95),
            ("grian", 81.20, 81.55, 0.90),
            ("near", 81.60, 81.80, 0.95),
            ("the", 81.85, 81.95, 0.95),
            ("nether", 82.00, 82.30, 0.94),
            ("bastion", 82.35, 82.75, 0.95),
        ],
    )
    seg_b = _make_words_segment(
        0,
        [
            ("so", 54.80, 54.95, 0.90),
            ("32", 55.00, 55.50, 0.95),
            ("diamonds", 55.60, 55.95, 0.96),
            ("with", 56.00, 56.15, 0.95),
            ("green", 56.20, 56.55, 0.88),
            ("near", 56.60, 56.80, 0.95),
            ("the", 56.85, 56.95, 0.95),
            ("neither", 57.00, 57.30, 0.89),
            ("bastion", 57.35, 57.75, 0.95),
        ],
    )

    t_a = TranscriptionResult(wav_path="a.wav", language="en", language_probability=0.99, duration_seconds=120.0, total_segments=1, segments=[seg_a])
    t_b = TranscriptionResult(wav_path="b.wav", language="en", language_probability=0.99, duration_seconds=120.0, total_segments=1, segments=[seg_b])

    words_by_id = {"a": extract_spoken_words(t_a), "b": extract_spoken_words(t_b)}
    specs = compute_token_specificity(words_by_id)
    cands = find_stt_lexical_candidates(
        "a", words_by_id["a"], specs["a"],
        "b", words_by_id["b"], specs["b"],
    )
    assert len(cands) == 1
    assert (cands[0].time_a_seconds - cands[0].time_b_seconds) == pytest.approx(25.0, abs=0.05)


def test_stt_three_video_cluster_propagates_word_start_shift_without_drift():
    # Pair (A, B) matches starting at word 1 (A=100.0, B=50.0 => delta_AB = +50.0).
    # Pair (A, C) matches starting at word 4 of the same sentence (A=101.4, C=81.4 => delta_AC = +20.0).
    # Propagated cluster resolution must keep exact A-B=50.0 and A-C=20.0 (zero 1.4s drift!).
    # Meanwhile a separate utterance 1.8s later sharing only stopwords must NOT collapse.
    scenes = {
        v: [SceneInterval(scene_id=f"{v}:s000", index=0, src_start=0.0, src_end=200.0, duration_seconds=200.0)]
        for v in ("a", "b", "c")
    }
    solved = {"a": (0.0, 0.9, True), "b": (50.0, 0.9, True), "c": (20.0, 0.9, True)}
    chains = {
        ("a", "b"): [
            OCRAnchorMatch(
                video_a_id="a",
                video_b_id="b",
                text_a="crimson fortress bastion piglin brute",
                text_b="crimson fortress bastion piglin brute",
                time_a_seconds=100.0,
                time_b_seconds=50.0,
                offset_ab_seconds=50.0,
                similarity=0.95,
                source="stt",
            ),
            OCRAnchorMatch(
                video_a_id="a",
                video_b_id="b",
                text_a="the and you are emerald llama",
                text_b="the and you are emerald llama",
                time_a_seconds=101.8,
                time_b_seconds=51.8,
                offset_ab_seconds=50.0,
                similarity=0.92,
                source="stt",
            ),
        ],
        ("a", "c"): [
            OCRAnchorMatch(
                video_a_id="a",
                video_b_id="c",
                text_a="bastion piglin brute attack",
                text_b="bastion piglin brute attack",
                time_a_seconds=101.4,
                time_b_seconds=81.4,
                offset_ab_seconds=20.0,
                similarity=0.93,
                source="stt",
            ),
        ],
    }

    targets = _build_global_anchor_targets(["a", "b", "c"], chains, scenes, solved)
    # First cluster for a, b, c must preserve exact global offsets (g - l): b - a == 50.0, c - a == 20.0
    off_a = targets["a"][0][1] - targets["a"][0][0]
    off_b = targets["b"][0][1] - targets["b"][0][0]
    off_c = targets["c"][0][1] - targets["c"][0][0]
    assert (off_b - off_a) == pytest.approx(50.0, abs=0.05)
    assert (off_c - off_a) == pytest.approx(20.0, abs=0.05)
    # Unrelated second utterance sharing only stopwords remained a separate target on video a
    assert len(targets["a"]) == 2


def test_stt_thinning_and_scene_boundary_isolation():
    # 1) Dense 90s co-op chatter produces candidates every 5s; thinning keeps boundaries + >=12s spacing.
    phrases = [
        "ancient debris underneath basalt delta lava",
        "enchanted crossbow piercing skeleton ambush",
        "wandering trader selling blue orchids",
        "terracotta mesa mineshaft rails ahead",
        "phantom swooping above spruce watchtower",
        "shulker shells inside chorus fruit city",
        "prismarine monument elder guardian mining",
        "glowstone bridge crossing crimson valley",
        "honeycomb beehive orchard beside waterfall",
        "amethyst geode sparkling beneath tundra",
        "redstone comparator hopper clock circuit",
        "netherite pickaxe fortune enchantment table",
    ]
    segs_a = [_make_words_segment(i, _timed_sentence(p, 30.0 + i * 5.5)) for i, p in enumerate(phrases)]
    segs_b = [_make_words_segment(i, _timed_sentence(p, 40.0 + i * 5.5)) for i, p in enumerate(phrases)]
    t_a = TranscriptionResult(wav_path="a.wav", language="en", language_probability=0.99, duration_seconds=180.0, total_segments=len(segs_a), segments=segs_a)
    t_b = TranscriptionResult(wav_path="b.wav", language="en", language_probability=0.99, duration_seconds=180.0, total_segments=len(segs_b), segments=segs_b)

    words_by_id = {"a": extract_spoken_words(t_a), "b": extract_spoken_words(t_b)}
    specs = compute_token_specificity(words_by_id)
    unthinned = find_stt_lexical_candidates(
        "a", words_by_id["a"], specs["a"], "b", words_by_id["b"], specs["b"], thin_spacing_seconds=0.0
    )
    thinned = find_stt_lexical_candidates(
        "a", words_by_id["a"], specs["a"], "b", words_by_id["b"], specs["b"], thin_spacing_seconds=12.0
    )
    assert len(unthinned) >= 10
    assert 4 <= len(thinned) < len(unthinned)
    assert thinned[0].time_a_seconds == unthinned[0].time_a_seconds
    assert thinned[-1].time_a_seconds == unthinned[-1].time_a_seconds

    # 2) Scene boundary isolation: words straddling a hard jump cut at t=50.0 must not align across the cut.
    cut_words = [
        ("emerald", 49.2, 49.5, 0.95),
        ("bastion", 49.55, 49.85, 0.95),
        ("crimson", 50.10, 50.40, 0.95),
        ("hoglin", 50.45, 50.80, 0.95),
    ]
    t_cut = TranscriptionResult(wav_path="c.wav", language="en", language_probability=0.99, duration_seconds=100.0, total_segments=1, segments=[_make_words_segment(0, cut_words)])
    t_uncut = TranscriptionResult(wav_path="u.wav", language="en", language_probability=0.99, duration_seconds=100.0, total_segments=1, segments=[_make_words_segment(0, cut_words)])
    w_cut = extract_spoken_words(t_cut)
    w_uncut = extract_spoken_words(t_uncut)
    sp = compute_token_specificity({"c": w_cut, "u": w_uncut})
    scenes_cut = [
        SceneInterval(scene_id="c:s000", index=0, src_start=0.0, src_end=50.0, duration_seconds=50.0),
        SceneInterval(scene_id="c:s001", index=1, src_start=50.0, src_end=100.0, duration_seconds=50.0),
    ]
    idx_cut = build_transcript_index(w_cut, scenes=scenes_cut, duration_seconds=100.0)
    idx_uncut = build_transcript_index(w_uncut, duration_seconds=100.0)
    assert find_stt_lexical_candidates("c", w_cut, sp["c"], "u", w_uncut, sp["u"], index_a=idx_cut, index_b=idx_uncut) == []


def test_single_stt_outlier_does_not_split_scene():
    sc = SceneInterval(scene_id="v:s000", index=0, src_start=0.0, src_end=120.0, duration_seconds=120.0)
    # Two consistent anchors at offset 0.0, plus ONE stray STT-only outlier at t=90.0 (offset +30.0)
    tgts = [(10.0, 10.0), (40.0, 40.0), (90.0, 120.0)]
    res = _split_conflicting_scenes(
        [sc],
        tgts,
        {"v:s000": []},
        {"v:s000": 3},
        stt_only_timestamps=[90.0],
    )
    assert len(res) == 1

    # When TWO agreeing STT anchors support the shifted offset, the undetected cut IS split
    tgts_two = [(10.0, 10.0), (40.0, 40.0), (80.0, 110.0), (95.0, 125.0)]
    res_split = _split_conflicting_scenes(
        [sc],
        tgts_two,
        {"v:s000": []},
        {"v:s000": 4},
        stt_only_timestamps=[80.0, 95.0],
    )
    assert len(res_split) == 2


@patch("backend.tasks.pipeline._resolve_video_path")
@patch("backend.tasks.pipeline.extract_normalized_wav")
@patch("backend.tasks.pipeline.transcribe_audio_whisper")
@patch("backend.tasks.base.publish_progress_event")
def test_pipeline_reuses_existing_transcript_without_reextracting_wav(
    mock_publish,
    mock_whisper,
    mock_extract_wav,
    mock_resolve_path,
    tmp_path,
    monkeypatch,
):
    from backend.tasks.pipeline import extract_audio_task, transcribe_speech_task

    proc_dir = tmp_path / "processing"
    monkeypatch.setattr(settings, "processing_dir", proc_dir)
    video_file = tmp_path / "clip.mp4"
    video_file.write_bytes(b"video")
    mock_resolve_path.return_value = video_file

    # Simulate completed video where audio_16k.wav was cleaned up post-HLS, leaving transcript.json
    existing_tr = proc_dir / "s_old" / "vid_cached" / "transcript.json"
    existing_tr.parent.mkdir(parents=True, exist_ok=True)
    existing_tr.write_text('{"wav_path":"x","language":"en","language_probability":0.99,"duration_seconds":10.0,"total_segments":0,"segments":[]}', encoding="utf-8")

    payload = {"session_id": "s_new", "video_id": "vid_cached", "force_reprocess": False}
    res1 = extract_audio_task.apply(args=[payload]).get()
    assert res1["audio_extracted"] is True
    assert "wav_path" not in res1
    mock_extract_wav.assert_not_called()

    res2 = transcribe_speech_task.apply(args=[res1]).get()
    assert res2["stt_completed"] is True
    assert res2["transcript_path"] == str(existing_tr)
    mock_whisper.assert_not_called()


def test_scrollback_reread_dedupe_and_causal_inversion_pruning():
    from backend.app.services.sync import dedupe_ocr_events

    # 1) Long chat line re-appearing 24s later in scrollback collapses to the earliest arrival
    events = [
        OCRTextEvent(timestamp_seconds=1259.08, text="<Etho> Grian come to village, we have an offer!", normalized_text="etho grian come to village we have an offer", confidence=0.91),
        OCRTextEvent(timestamp_seconds=1283.00, text="<Etho> Grian come to village, we have an offer!", normalized_text="etho grian come to village we have an offer", confidence=0.95),
        OCRTextEvent(timestamp_seconds=1300.00, text="<Grian> okay", normalized_text="grian okay", confidence=0.90),
        OCRTextEvent(timestamp_seconds=1320.00, text="<Grian> okay", normalized_text="grian okay", confidence=0.90),
    ]
    ded = dedupe_ocr_events(events)
    etho_evs = [e for e in ded if "village" in e.norm_text]
    assert len(etho_evs) == 1
    assert etho_evs[0].timestamp_seconds == pytest.approx(1259.08, abs=0.01)
    # Short chat (<12 chars) outside 12s window remains distinct
    ok_evs = [e for e in ded if "okay" in e.norm_text]
    assert len(ok_evs) == 2

    # 2) Even if a 24s-late poisoned observation enters a 3-way cluster directly,
    #    _build_global_anchor_targets prunes the causal inversion so Grian and Scar stay aligned.
    scenes = {
        "scar": [SceneInterval(scene_id="scar:s000", index=0, src_start=1240.0, src_end=1295.0, duration_seconds=55.0)],
        "grian": [SceneInterval(scene_id="grian:s000", index=0, src_start=900.0, src_end=945.0, duration_seconds=45.0)],
        "tango": [SceneInterval(scene_id="tango:s000", index=0, src_start=2095.0, src_end=2120.0, duration_seconds=25.0)],
    }
    solved = {"scar": (0.0, 0.9, True), "grian": (345.0, 0.9, True), "tango": (-845.0, 0.9, True)}
    chains = {
        ("scar", "grian"): [
            OCRAnchorMatch(video_a_id="scar", video_b_id="grian", text_a="<Skizzleman> coords -19 82 -14", text_b="<Skizzleman> coords -19 82 -14", time_a_seconds=1259.08, time_b_seconds=910.92, offset_ab_seconds=348.16, similarity=0.95, source="ocr"),
            OCRAnchorMatch(video_a_id="scar", video_b_id="grian", text_a="cooperative minecraft experience competing resources", text_b="cooperative minecraft experience competing resources", time_a_seconds=1260.32, time_b_seconds=915.20, offset_ab_seconds=345.12, similarity=0.99, source="stt"),
            OCRAnchorMatch(video_a_id="scar", video_b_id="grian", text_a="limited map space", text_b="limited map space", time_a_seconds=1268.02, time_b_seconds=922.90, offset_ab_seconds=345.12, similarity=0.99, source="stt"),
        ],
        ("grian", "tango"): [
            OCRAnchorMatch(video_a_id="grian", video_b_id="tango", text_a="<Skizzleman> coords -19 82 -14", text_b="<Skizzleman> coords -19 82 -14", time_a_seconds=910.92, time_b_seconds=2104.00, offset_ab_seconds=-1193.08, similarity=0.95, source="ocr"),
            OCRAnchorMatch(video_a_id="grian", video_b_id="tango", text_a="<Etho> Grian come to village offer", text_b="<Etho> Grian come to village offer", time_a_seconds=913.58, time_b_seconds=2107.50, offset_ab_seconds=-1193.92, similarity=0.90, source="ocr"),
        ],
        ("scar", "tango"): [
            OCRAnchorMatch(video_a_id="scar", video_b_id="tango", text_a="<Skizzleman> coords -19 82 -14", text_b="<Skizzleman> coords -19 82 -14", time_a_seconds=1259.08, time_b_seconds=2104.00, offset_ab_seconds=-844.92, similarity=0.95, source="ocr"),
            # Poisoned 24s-late re-read on Scar:
            OCRAnchorMatch(video_a_id="scar", video_b_id="tango", text_a="<Etho> Grian come to village offer", text_b="<Etho> Grian come to village offer", time_a_seconds=1283.00, time_b_seconds=2107.50, offset_ab_seconds=-824.50, similarity=0.94, source="ocr"),
        ],
    }

    targets = _build_global_anchor_targets(["scar", "grian", "tango"], chains, scenes, solved)
    g_scar_coop = next(gt for lt, gt in targets["scar"] if abs(lt - 1260.32) < 0.2)
    g_grian_coop = next(gt for lt, gt in targets["grian"] if abs(lt - 915.20) < 0.2)
    assert abs(g_scar_coop - g_grian_coop) <= 0.5


def test_gcc_phat_recovers_submillisecond_lag_and_rejects_noise():
    import numpy as np
    from backend.app.services.acoustic_sync import estimate_gcc_phat_lag

    rng = np.random.default_rng(42)
    sr = 16000
    n = sr * 6
    # Generate synthetic speech-band signal + uncorrelated bass rumble + additive noise
    base = rng.standard_normal(n + sr).astype(np.float32)
    # Bandpass base to ~400..2800 Hz
    spec = np.fft.rfft(base)
    freqs = np.fft.rfftfreq(base.size, d=1.0 / sr)
    spec[(freqs < 400) | (freqs > 2800)] = 0.0
    speech = np.fft.irfft(spec, n=base.size).astype(np.float32)
    speech /= np.max(np.abs(speech)) + 1e-6

    true_shift_samples = 2198  # +137.375 ms (event occurs 137.375ms later in sig_a than sig_b)
    t_axis = np.arange(n, dtype=np.float32) / sr
    rumble_a = 0.4 * np.sin(2 * np.pi * 80.0 * t_axis)
    rumble_b = 0.4 * np.sin(2 * np.pi * 110.0 * t_axis)

    sig_b = speech[true_shift_samples : true_shift_samples + n] + rumble_b + 0.15 * rng.standard_normal(n).astype(np.float32)
    sig_a = speech[:n] + rumble_a + 0.15 * rng.standard_normal(n).astype(np.float32)

    lag, snr = estimate_gcc_phat_lag(sig_a, sig_b, sample_rate=sr)
    assert lag is not None
    assert snr >= 8.0
    assert lag == pytest.approx(true_shift_samples / sr, abs=0.001)

    # Pure uncorrelated noise must be rejected
    noise_a = rng.standard_normal(n).astype(np.float32)
    noise_b = rng.standard_normal(n).astype(np.float32)
    lag_n, _ = estimate_gcc_phat_lag(noise_a, noise_b, sample_rate=sr)
    assert lag_n is None


def test_refine_stt_chain_acoustically_from_wav(tmp_path):
    import wave
    import numpy as np
    from backend.app.services.acoustic_sync import refine_stt_chain_acoustically

    sr = 16000
    rng = np.random.default_rng(7)
    total_sec = 14
    raw = rng.standard_normal(sr * total_sec).astype(np.float32)
    spec = np.fft.rfft(raw)
    freqs = np.fft.rfftfreq(raw.size, d=1.0 / sr)
    spec[(freqs < 350) | (freqs > 3000)] = 0.0
    sig = np.fft.irfft(spec, n=raw.size)
    sig = (sig / (np.max(np.abs(sig)) + 1e-6) * 0.6).astype(np.float32)

    # True offset: event at t_A = 6.237s matches t_B = 2.000s (offset_ab = +4.237s)
    true_off_samples = int(round(4.237 * sr))
    wav_a = tmp_path / "a.wav"
    wav_b = tmp_path / "b.wav"

    def _write_wav(path: Path, samples: np.ndarray) -> None:
        pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())

    _write_wav(wav_a, sig)
    _write_wav(wav_b, sig[true_off_samples:])

    # Coarse Whisper anchor is off by 117ms (+4.120s instead of +4.237s)
    anchor = OCRAnchorMatch(
        video_a_id="a",
        video_b_id="b",
        text_a="cooperative minecraft experience",
        text_b="cooperative minecraft experience",
        time_a_seconds=6.237,
        time_b_seconds=2.117,
        offset_ab_seconds=4.120,
        similarity=0.96,
        source="stt",
    )
    refined = refine_stt_chain_acoustically([anchor], {"a": (wav_a, True), "b": (wav_b, True)})
    assert refined == 1
    assert anchor.acoustic_refined is True
    assert anchor.acoustic_snr is not None and anchor.acoustic_snr >= 8.0
    assert anchor.offset_ab_seconds == pytest.approx(4.237, abs=0.002)


def test_place_video_scenes_prioritizes_acoustic_refined_over_coarse_ocr():
    from backend.app.services.sync import _place_video_scenes

    sc = SceneInterval(scene_id="v:s000", index=0, src_start=10.0, src_end=40.0, duration_seconds=30.0)
    # Coarse OCR target implies scene start = 110.350, fine GCC-PHAT target implies scene start = 110.004
    targets = [(15.0, 115.350), (22.0, 122.004)]
    placed = _place_video_scenes(
        [sc],
        targets,
        macro_offset=100.0,
        macro_conf=0.9,
        is_synced=True,
        anchor_precision_tiers=[(22.0, 2)],
    )
    assert placed[0]["g_start"] == pytest.approx(110.004, abs=0.001)


def test_clamp_events_to_assigned_scenes_prevents_backward_cut_leak():
    from backend.app.services.sync import _clamp_events_to_assigned_scenes

    scenes = [
        SceneInterval(scene_id="g:s006", index=6, src_start=46.47, src_end=51.80, duration_seconds=5.33),
        SceneInterval(scene_id="g:s007", index=7, src_start=51.80, src_end=58.47, duration_seconds=6.67),
    ]
    ev = OCRTextEvent(
        timestamp_seconds=51.17,
        scene_id="g:s007",
        scene_relative_seconds=0.0,
        text="InTheLittleWood has made the advancement [Stone Age]",
        normalized_text="inthelittlewood has made the advancement stone age",
        confidence=0.95,
    )
    clamped = _clamp_events_to_assigned_scenes([ev], scenes)
    assert clamped[0].timestamp_seconds == pytest.approx(51.80, abs=0.001)
    assert clamped[0].scene_id == "g:s007"


def test_acoustic_continuation_probe_locks_unanchored_shared_intro_tail(tmp_path, monkeypatch):
    import wave
    import numpy as np

    up_dir = tmp_path / "uploads"
    proc_dir = tmp_path / "processing"
    thumb_dir = tmp_path / "thumbnails"
    up_dir.mkdir()
    proc_dir.mkdir()
    thumb_dir.mkdir()
    monkeypatch.setattr(settings, "upload_dir", up_dir)
    monkeypatch.setattr(settings, "processing_dir", proc_dir)
    monkeypatch.setattr(settings, "thumbnails_dir", thumb_dir)

    for name in ("tango.mp4", "scar.mp4"):
        (up_dir / name).write_bytes(b"video")
    fid_t = _fid("tango.mp4")
    fid_s = _fid("scar.mp4")

    # Build 40s synthetic voice-band audio:
    # - 0..16s: identical shared explainer audio across both POVs (tango 0..16, scar 0..16)
    # - 16..40s: tango plays continuously (16..40); scar cuts 14s and resumes at global 30..40 (scar local 16..26)
    sr = 16000
    rng = np.random.default_rng(123)

    def _voice_noise(seconds: float) -> np.ndarray:
        n = int(round(seconds * sr))
        raw = rng.standard_normal(n).astype(np.float32)
        sp = np.fft.rfft(raw)
        fr = np.fft.rfftfreq(n, d=1.0 / sr)
        sp[(fr < 350) | (fr > 3000)] = 0.0
        out = np.fft.irfft(sp, n=n)
        return (out / (np.max(np.abs(out)) + 1e-6) * 0.55).astype(np.float32)

    shared_intro = _voice_noise(16.0)
    tango_mid = _voice_noise(14.0)
    shared_end = _voice_noise(10.0)
    wav_t = np.concatenate([shared_intro, tango_mid, shared_end])
    wav_s = np.concatenate([shared_intro, shared_end])

    def _save_wav(fid: str, samples: np.ndarray) -> None:
        out = proc_dir / "s_intro" / fid / "audio_16k.wav"
        out.parent.mkdir(parents=True, exist_ok=True)
        pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
        with wave.open(str(out), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())

    _save_wav(fid_t, wav_t)
    _save_wav(fid_s, wav_s)

    # Scenes: scar s001 (10..16s, unanchored tail of explainer) has a higher transition_score (80.0)
    # than s002 (16..26s, gameplay, tscore=30.0) so naive transition_score would pause BEFORE s001!
    def _write_scored_scenes(fid: str, dur: float, items: list[tuple[float, float, float]]) -> None:
        out = proc_dir / "s_intro" / fid / "scenes.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        scs = [
            SceneInterval(
                scene_id=f"{fid}:s{i:03d}",
                index=i,
                src_start=s0,
                src_end=s1,
                duration_seconds=round(s1 - s0, 3),
                detection_method="adaptive",
                transition_score=ts,
            )
            for i, (s0, s1, ts) in enumerate(items)
        ]
        res = SceneDetectionResult(
            video_id=fid,
            input_video_path=f"uploads/{fid}.mp4",
            output_json_path=str(out),
            duration_seconds=dur,
            total_scenes=len(scs),
            scenes=scs,
        )
        out.write_text(res.model_dump_json(), encoding="utf-8")

    _write_scored_scenes(fid_t, 40.0, [(0.0, 10.0, 0.0), (10.0, 16.0, 80.0), (16.0, 30.0, 30.0), (30.0, 40.0, 20.0)])
    _write_scored_scenes(fid_s, 26.0, [(0.0, 10.0, 0.0), (10.0, 16.0, 80.0), (16.0, 26.0, 30.0)])

    # OCR anchors only in s000 (t=5s) and final gameplay scene (tango=34s, scar=20s) — ZERO anchors in s001!
    _write_ocr(
        proc_dir, "s_intro", fid_t, 40.0,
        [
            OCRTextEvent(timestamp_seconds=5.0, scene_id=f"{fid_t}:s000", text="Grian was blown up by Creeper", normalized_text="grian was blown up by creeper", confidence=0.95),
            OCRTextEvent(timestamp_seconds=34.0, scene_id=f"{fid_t}:s003", text="Smajor1995 has made the advancement [Monster Hunter]", normalized_text="smajor1995 has made the advancement monster hunter", confidence=0.95),
        ],
    )
    _write_ocr(
        proc_dir, "s_intro", fid_s, 26.0,
        [
            OCRTextEvent(timestamp_seconds=5.0, scene_id=f"{fid_s}:s000", text="Grian was blown up by Creeper", normalized_text="grian was blown up by creeper", confidence=0.95),
            OCRTextEvent(timestamp_seconds=20.0, scene_id=f"{fid_s}:s002", text="Smajor1995 has made the advancement [Monster Hunter]", normalized_text="smajor1995 has made the advancement monster hunter", confidence=0.95),
        ],
    )

    manifest = compute_ocr_sync_manifest()
    by_id = {v.file_id: v for v in manifest.videos}
    scar_segs = by_id[fid_s].segments
    # Scar s001 (the unanchored shared explainer tail 10..16s) MUST play continuously at global 10..16s,
    # with the 14s pause gap placed AFTER s001 (before s002 at global 30s)!
    assert scar_segs[1].global_start == pytest.approx(10.0, abs=0.05)
    assert scar_segs[1].global_end == pytest.approx(16.0, abs=0.05)
    assert scar_segs[2].global_start == pytest.approx(30.0, abs=0.1)

    # End-to-end manifest also populates precomputed acoustic proximity intervals
    assert len(manifest.proximity_intervals) >= 2
    assert any(
        iv.global_start <= 4.0 and iv.global_end >= 12.0 and set(iv.video_ids) == {fid_t, fid_s}
        for iv in manifest.proximity_intervals
    )
    assert any(
        iv.global_start <= 32.0 and iv.global_end >= 38.0 and set(iv.video_ids) == {fid_t, fid_s}
        for iv in manifest.proximity_intervals
    )


def test_detect_audio_proximity_intervals_groups_shared_voices_and_ignores_solo(tmp_path):
    import wave
    import numpy as np
    from backend.app.services.acoustic_sync import (
        detect_audio_proximity_intervals,
        load_full_audio_track,
    )

    sr = 16000
    rng = np.random.default_rng(2026)

    def _voice_band(seconds: float) -> np.ndarray:
        n = int(round(seconds * sr))
        raw = rng.standard_normal(n).astype(np.float32)
        sp = np.fft.rfft(raw)
        fr = np.fft.rfftfreq(n, d=1.0 / sr)
        sp[(fr < 350) | (fr > 3000)] = 0.0
        out = np.fft.irfft(sp, n=n)
        return (out / (np.max(np.abs(out)) + 1e-6) * 0.5).astype(np.float32)

    # 48s timeline across 3 POVs:
    # - 0..16s: A, B, C all share the same group intro speech (C delayed by 40ms VoIP lag)
    # - 16..32s: A, B, C are all independent solo voices (zero proximity)
    # - 32..48s: A and B share a 2-way conversation while C is solo
    shared_all = _voice_band(16.0)
    voip_pad = np.zeros(int(0.04 * sr), dtype=np.float32)
    shared_all_voip = np.concatenate([voip_pad, shared_all[:-voip_pad.size]])
    shared_ab = _voice_band(16.0)

    wav_a = np.concatenate([shared_all, _voice_band(16.0), shared_ab])
    wav_b = np.concatenate([shared_all, _voice_band(16.0), shared_ab])
    wav_c = np.concatenate([shared_all_voip, _voice_band(32.0)])

    tracks = {}
    for vid, samples in (("a", wav_a), ("b", wav_b), ("c", wav_c)):
        p = tmp_path / f"{vid}.wav"
        pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
        with wave.open(str(p), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())
        loaded = load_full_audio_track(p, is_wav=True, sample_rate=sr)
        assert loaded is not None and loaded.size == samples.size
        tracks[vid] = loaded

    segments_by_video = {
        vid: [
            SyncedSceneSegment(
                scene_id=f"{vid}:s000",
                index=0,
                src_start=0.0,
                src_end=48.0,
                duration_seconds=48.0,
                global_start=0.0,
                global_end=48.0,
                offset_seconds=0.0,
                sync_status="synced",
                confidence=1.0,
                matched_anchor_count=2,
            )
        ]
        for vid in ("a", "b", "c")
    }

    intervals = detect_audio_proximity_intervals(segments_by_video, tracks)
    assert len(intervals) >= 2

    # 3-way proximity interval covering the shared intro [0..16s]
    intro_3way = [iv for iv in intervals if set(iv["video_ids"]) == {"a", "b", "c"}]
    assert len(intro_3way) == 1
    assert intro_3way[0]["global_start"] <= 4.0
    assert intro_3way[0]["global_end"] >= 12.0
    assert intro_3way[0]["peak_snr"] >= 8.5

    # Solo middle region [18..30s] must not trigger any proximity interval
    for iv in intervals:
        assert not (iv["global_start"] < 24.0 < iv["global_end"])

    # 2-way proximity interval covering the A+B conversation [32..48s] without C
    late_ab = [
        iv
        for iv in intervals
        if set(iv["video_ids"]) == {"a", "b"} and iv["global_end"] >= 40.0
    ]
    assert len(late_ab) == 1
    assert late_ab[0]["global_start"] <= 36.0
    assert late_ab[0]["peak_snr"] >= 8.5




