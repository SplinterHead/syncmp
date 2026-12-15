import logging
import subprocess
import uuid
import wave
from pathlib import Path
from typing import Any

import numpy as np

from backend.app.config import settings

logger = logging.getLogger(__name__)

_DEFAULT_SAMPLE_RATE = 16000


def find_latest_wav_file(file_id: str) -> Path | None:
    """Locate the newest non-empty 16kHz audio_16k.wav for a video file_id if retained."""
    if not settings.processing_dir.exists():
        return None
    matches = [
        p
        for p in settings.processing_dir.rglob(f"{file_id}/audio_16k.wav")
        if p.is_file() and p.stat().st_size > 44
    ]
    if not matches:
        return None
    matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return matches[0]


def build_video_path_map() -> dict[str, Path]:
    """Map stable upload file_id -> video file Path on disk."""
    mapping: dict[str, Path] = {}
    upload_root = settings.upload_dir.resolve()
    if not upload_root.exists():
        return mapping
    for p in upload_root.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() not in settings.allowed_extensions:
            continue
        if any(part.startswith(".") for part in p.relative_to(upload_root).parts):
            continue
        rel_path = p.relative_to(upload_root).as_posix()
        fid = str(uuid.uuid5(uuid.NAMESPACE_URL, rel_path))
        mapping[fid] = p
    return mapping


def resolve_audio_source(
    file_id: str,
    video_path_map: dict[str, Path] | None = None,
) -> tuple[Path, bool] | None:
    """Return (path, is_wav) preferring cached 16kHz WAV or falling back to source video."""
    wav_path = find_latest_wav_file(file_id)
    if wav_path is not None:
        return wav_path, True
    if video_path_map and file_id in video_path_map:
        vp = video_path_map[file_id]
        if vp.is_file() and vp.stat().st_size > 1024:
            return vp, False
    return None


def _read_wav_window(
    wav_path: Path,
    start_seconds: float,
    duration_seconds: float,
    expected_sr: int = _DEFAULT_SAMPLE_RATE,
) -> tuple[np.ndarray, int] | None:
    try:
        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate()
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            if sampwidth != 2 or sr <= 0:
                return None
            total_frames = wf.getnframes()
            start_frame = max(0, int(round(start_seconds * sr)))
            if start_frame >= total_frames:
                return None
            req_frames = max(1, int(round(duration_seconds * sr)))
            avail = min(req_frames, total_frames - start_frame)
            if avail < int(0.5 * sr):
                return None
            wf.setpos(start_frame)
            raw = wf.readframes(avail)
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if channels > 1:
            arr = arr.reshape(-1, channels).mean(axis=1)
        if sr != expected_sr:
            return None
        return arr, sr
    except Exception:
        return None


def _read_ffmpeg_pcm_window(
    video_path: Path,
    start_seconds: float,
    duration_seconds: float,
    sample_rate: int = _DEFAULT_SAMPLE_RATE,
) -> tuple[np.ndarray, int] | None:
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        f"{max(0.0, start_seconds):.3f}",
        "-t",
        f"{max(0.5, duration_seconds):.3f}",
        "-i",
        str(video_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        "-f",
        "s16le",
        "-",
    ]
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )
        if proc.returncode != 0 or len(proc.stdout) < int(sample_rate * 0.5) * 2:
            return None
        usable = len(proc.stdout) - (len(proc.stdout) % 2)
        arr = np.frombuffer(proc.stdout[:usable], dtype=np.int16).astype(np.float32) / 32768.0
        return arr, sample_rate
    except Exception:
        return None


def load_full_audio_track(
    source_path: Path,
    is_wav: bool,
    sample_rate: int = _DEFAULT_SAMPLE_RATE,
) -> np.ndarray | None:
    """Decode an entire audio track once into compact 16kHz mono int16 PCM in RAM.

    Eliminates hundreds of per-window FFmpeg process spawns during GCC-PHAT refinement,
    gap continuation probing, and full-session proximity detection.
    """
    if is_wav:
        try:
            with wave.open(str(source_path), "rb") as wf:
                sr = wf.getframerate()
                channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                if sampwidth == 2 and sr == sample_rate:
                    raw = wf.readframes(wf.getnframes())
                    usable = len(raw) - (len(raw) % (2 * max(1, channels)))
                    arr = np.frombuffer(raw[:usable], dtype=np.int16)
                    if channels > 1:
                        arr = arr.reshape(-1, channels).mean(axis=1).astype(np.int16)
                    return arr if arr.size >= int(0.5 * sample_rate) else None
        except Exception:
            pass

    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(source_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        "-f",
        "s16le",
        "-",
    ]
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=60,
            check=False,
        )
        if proc.returncode != 0 or len(proc.stdout) < int(sample_rate * 0.5) * 2:
            return None
        usable = len(proc.stdout) - (len(proc.stdout) % 2)
        return np.frombuffer(proc.stdout[:usable], dtype=np.int16).copy()
    except Exception:
        return None


def slice_audio_track(
    track: np.ndarray,
    start_seconds: float,
    duration_seconds: float,
    sample_rate: int = _DEFAULT_SAMPLE_RATE,
) -> np.ndarray | None:
    """Extract a normalized float32 window from an in-memory int16 PCM track in O(1)."""
    if track.size == 0:
        return None
    s_idx = max(0, int(round(start_seconds * sample_rate)))
    if s_idx >= track.size:
        return None
    e_idx = min(track.size, s_idx + max(1, int(round(duration_seconds * sample_rate))))
    if e_idx - s_idx < int(0.5 * sample_rate):
        return None
    return track[s_idx:e_idx].astype(np.float32) / 32768.0


def load_audio_window(
    source_path: Path,
    is_wav: bool,
    start_seconds: float,
    duration_seconds: float,
    sample_rate: int = _DEFAULT_SAMPLE_RATE,
) -> np.ndarray | None:
    """Load a mono float32 PCM slice at sample_rate from WAV (O(1) seek) or container via FFmpeg."""
    if is_wav:
        res = _read_wav_window(source_path, start_seconds, duration_seconds, expected_sr=sample_rate)
        if res is not None:
            return res[0]
    res = _read_ffmpeg_pcm_window(source_path, start_seconds, duration_seconds, sample_rate=sample_rate)
    return res[0] if res is not None else None


def estimate_gcc_phat_lag(
    sig_a: np.ndarray,
    sig_b: np.ndarray,
    *,
    sample_rate: int = _DEFAULT_SAMPLE_RATE,
    max_lag_seconds: float = 1.25,
    band_low_hz: float = 300.0,
    band_high_hz: float = 3400.0,
    min_snr: float = 5.5,
) -> tuple[float | None, float]:
    """Estimate sub-millisecond lag (t_A_event - t_B_event) between two mono audio slices via GCC-PHAT.

    Returns (lag_seconds, peak_snr). Positive lag means the shared sound occurs later
    inside sig_a than inside sig_b: sig_a[n] ~= sig_b[n - lag_samples].
    """
    if sig_a.size < int(0.5 * sample_rate) or sig_b.size < int(0.5 * sample_rate):
        return None, 0.0

    a = sig_a.astype(np.float64, copy=False) - float(np.mean(sig_a))
    b = sig_b.astype(np.float64, copy=False) - float(np.mean(sig_b))

    rms_a = float(np.sqrt(np.mean(a * a)))
    rms_b = float(np.sqrt(np.mean(b * b)))
    if rms_a < 1e-4 or rms_b < 1e-4:
        return None, 0.0

    # Hann window suppresses spectral leakage at slice edges
    a = a * np.hanning(a.size)
    b = b * np.hanning(b.size)

    n_lin = a.size + b.size - 1
    n_fft = 1 << (n_lin - 1).bit_length()

    fa = np.fft.rfft(a, n=n_fft)
    fb = np.fft.rfft(b, n=n_fft)
    cross = fa * np.conj(fb)

    # Voice-band mask (300..3400 Hz) strips bass music rumble and high-frequency hiss
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    band_mask = (freqs >= band_low_hz) & (freqs <= band_high_hz)

    mag = np.abs(cross)
    eps = 1e-8 * float(np.max(mag)) + 1e-12
    weighted = np.zeros_like(cross)
    weighted[band_mask] = cross[band_mask] / (mag[band_mask] + eps)

    corr = np.fft.irfft(weighted, n=n_fft)

    max_shift = min(int(round(max_lag_seconds * sample_rate)), (n_fft // 2) - 2)
    if max_shift < 4:
        return None, 0.0

    # Arrange lags contiguously from [-max_shift .. +max_shift]
    # corr[k] corresponds to lag +k for k >= 0, and corr[n_fft - k] corresponds to lag -k
    cc = np.concatenate((corr[n_fft - max_shift :], corr[: max_shift + 1]))

    peak_idx = int(np.argmax(cc))
    peak_val = float(cc[peak_idx])

    # Compute peak-to-sidelobe SNR excluding +/- 25ms around the peak
    guard = max(4, int(round(0.025 * sample_rate)))
    mask = np.ones(cc.size, dtype=bool)
    lo_g = max(0, peak_idx - guard)
    hi_g = min(cc.size, peak_idx + guard + 1)
    mask[lo_g:hi_g] = False
    sidelobes = cc[mask]
    if sidelobes.size < 16:
        return None, 0.0

    bg_mean = float(np.mean(sidelobes))
    bg_std = float(np.std(sidelobes))
    if bg_std <= 1e-12:
        return None, 0.0

    snr = (peak_val - bg_mean) / bg_std
    if snr < min_snr:
        return None, round(snr, 2)

    # 3-point parabolic sub-sample interpolation around peak for sub-millisecond accuracy
    sub_offset = 0.0
    if 0 < peak_idx < cc.size - 1:
        y0 = float(cc[peak_idx - 1])
        y1 = peak_val
        y2 = float(cc[peak_idx + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            delta_k = 0.5 * (y0 - y2) / denom
            if -1.0 <= delta_k <= 1.0:
                sub_offset = delta_k

    lag_samples = (peak_idx - max_shift) + sub_offset
    lag_seconds = lag_samples / float(sample_rate)
    return round(lag_seconds, 5), round(snr, 2)


def refine_stt_chain_acoustically(
    chain: list[Any],
    audio_sources: dict[str, tuple[Path, bool]],
    *,
    audio_tracks: dict[str, np.ndarray] | None = None,
    pre_pad_seconds: float = 1.5,
    post_pad_seconds: float = 4.5,
    max_lag_seconds: float = 1.25,
    min_snr: float = 5.5,
) -> int:
    """Refine accepted STT anchors in-place to millisecond precision using GCC-PHAT.

    Modifies `time_a_seconds`, `time_b_seconds`, `offset_ab_seconds`, `acoustic_refined`,
    and `acoustic_snr` on each refined `OCRAnchorMatch`. Leaves non-STT or low-SNR anchors intact.
    """
    refined_count = 0
    window_dur = pre_pad_seconds + post_pad_seconds

    for anchor in chain:
        if getattr(anchor, "source", "ocr") != "stt":
            continue
        track_a = audio_tracks.get(anchor.video_a_id) if audio_tracks else None
        track_b = audio_tracks.get(anchor.video_b_id) if audio_tracks else None
        src_a = audio_sources.get(anchor.video_a_id)
        src_b = audio_sources.get(anchor.video_b_id)
        if (track_a is None and src_a is None) or (track_b is None and src_b is None):
            continue

        win_a0 = max(0.0, float(anchor.time_a_seconds) - pre_pad_seconds)
        win_b0 = max(0.0, float(anchor.time_b_seconds) - pre_pad_seconds)

        sig_a = (
            slice_audio_track(track_a, win_a0, window_dur)
            if track_a is not None
            else load_audio_window(src_a[0], src_a[1], win_a0, window_dur)  # type: ignore[index]
        )
        if sig_a is None:
            continue
        sig_b = (
            slice_audio_track(track_b, win_b0, window_dur)
            if track_b is not None
            else load_audio_window(src_b[0], src_b[1], win_b0, window_dur)  # type: ignore[index]
        )
        if sig_b is None:
            continue

        lag_sec, snr = estimate_gcc_phat_lag(
            sig_a,
            sig_b,
            max_lag_seconds=max_lag_seconds,
            min_snr=min_snr,
        )
        if lag_sec is None:
            continue

        refined_offset_ab = (win_a0 - win_b0) + lag_sec
        if abs(refined_offset_ab - float(anchor.offset_ab_seconds)) > max_lag_seconds:
            continue

        new_ta = round(float(anchor.time_a_seconds), 3)
        new_tb = round(max(0.0, new_ta - refined_offset_ab), 3)
        anchor.time_a_seconds = new_ta
        anchor.time_b_seconds = new_tb
        anchor.offset_ab_seconds = round(new_ta - new_tb, 3)
        anchor.acoustic_refined = True
        anchor.acoustic_snr = snr
        refined_count += 1

    return refined_count


def probe_scene_acoustic_continuation(
    src_a: tuple[Path, bool] | None,
    start_a: float,
    src_b: tuple[Path, bool] | None,
    start_b: float,
    duration_seconds: float,
    *,
    track_a: np.ndarray | None = None,
    track_b: np.ndarray | None = None,
    max_lag_seconds: float = 0.35,
    max_accept_lag_seconds: float = 0.20,
    min_snr: float = 8.0,
) -> tuple[float, float] | None:
    """Test whether two candidate scene slices share identical/co-present audio via GCC-PHAT.

    Returns (lag_seconds, snr) where positive lag means the audio occurs later in src_a
    than src_b (i.e. true_offset_ab = (start_a - start_b) + lag_seconds), or None if unmatched.
    """
    probe_dur = min(6.0, float(duration_seconds))
    if probe_dur < 1.8:
        return None

    sig_a = (
        slice_audio_track(track_a, max(0.0, start_a), probe_dur)
        if track_a is not None
        else (load_audio_window(src_a[0], src_a[1], max(0.0, start_a), probe_dur) if src_a is not None else None)
    )
    if sig_a is None:
        return None
    sig_b = (
        slice_audio_track(track_b, max(0.0, start_b), probe_dur)
        if track_b is not None
        else (load_audio_window(src_b[0], src_b[1], max(0.0, start_b), probe_dur) if src_b is not None else None)
    )
    if sig_b is None:
        return None

    lag_sec, snr = estimate_gcc_phat_lag(
        sig_a,
        sig_b,
        max_lag_seconds=max_lag_seconds,
        min_snr=min_snr,
    )
    if lag_sec is None or abs(lag_sec) > max_accept_lag_seconds:
        return None
    return lag_sec, snr


def detect_audio_proximity_intervals(
    segments_by_video: dict[str, list[Any]],
    audio_tracks: dict[str, np.ndarray],
    *,
    window_seconds: float = 8.0,
    step_seconds: float = 4.0,
    max_lag_seconds: float = 0.30,
    min_snr: float = 8.5,
    merge_gap_seconds: float = 6.5,
) -> list[dict[str, Any]]:
    """Detect global-timeline intervals where 2+ perspectives share co-present voice audio.

    Uses sliding voice-band GCC-PHAT over in-memory 16kHz tracks across overlapping synced
    segments, then merges pairwise hits into multi-POV connected components via sweep-line.
    """
    video_ids = [vid for vid in segments_by_video if vid in audio_tracks and segments_by_video[vid]]
    if len(video_ids) < 2:
        return []

    # 1. Pairwise sliding-window GCC-PHAT across overlapping aligned segments
    pair_intervals: list[tuple[float, float, str, str, float]] = []

    for i in range(len(video_ids)):
        va = video_ids[i]
        segs_a = [s for s in segments_by_video[va] if getattr(s, "sync_status", "") in ("synced", "estimated")]
        track_a = audio_tracks[va]
        for j in range(i + 1, len(video_ids)):
            vb = video_ids[j]
            segs_b = [s for s in segments_by_video[vb] if getattr(s, "sync_status", "") in ("synced", "estimated")]
            track_b = audio_tracks[vb]

            raw_hits: list[tuple[float, float, float]] = []
            ia = 0
            ib = 0
            while ia < len(segs_a) and ib < len(segs_b):
                sa = segs_a[ia]
                sb = segs_b[ib]
                ov_s = max(float(sa.global_start), float(sb.global_start))
                ov_e = min(float(sa.global_end), float(sb.global_end))
                if ov_e - ov_s >= 2.0:
                    off_a = float(sa.offset_seconds)
                    off_b = float(sb.offset_seconds)
                    t = ov_s
                    while t < ov_e - 1.5:
                        w_end = min(ov_e, t + window_seconds)
                        w_dur = w_end - t
                        if w_dur < 2.0:
                            break
                        sig_a = slice_audio_track(track_a, max(0.0, t - off_a), w_dur)
                        sig_b = slice_audio_track(track_b, max(0.0, t - off_b), w_dur)
                        if sig_a is not None and sig_b is not None:
                            lag_sec, snr = estimate_gcc_phat_lag(
                                sig_a,
                                sig_b,
                                max_lag_seconds=max_lag_seconds,
                                min_snr=min_snr,
                            )
                            if lag_sec is not None and abs(lag_sec) <= max_lag_seconds:
                                raw_hits.append((t, w_end, snr))
                        if w_end >= ov_e:
                            break
                        t += step_seconds

                if float(sa.global_end) <= float(sb.global_end):
                    ia += 1
                else:
                    ib += 1

            if not raw_hits:
                continue

            # Merge adjacent/nearby hits for this pair so Auto-Solo does not chatter across pauses
            raw_hits.sort(key=lambda item: item[0])
            merged_s, merged_e, merged_snr = raw_hits[0]
            for hs, he, hsnr in raw_hits[1:]:
                if hs <= merged_e + merge_gap_seconds:
                    merged_e = max(merged_e, he)
                    merged_snr = max(merged_snr, hsnr)
                else:
                    pair_intervals.append((round(merged_s, 3), round(merged_e, 3), va, vb, round(merged_snr, 2)))
                    merged_s, merged_e, merged_snr = hs, he, hsnr
            pair_intervals.append((round(merged_s, 3), round(merged_e, 3), va, vb, round(merged_snr, 2)))

    if not pair_intervals:
        return []

    # 2. Sweep-line over pairwise boundaries to emit connected multi-POV proximity groups
    boundaries = sorted({pt for gs, ge, _, _, _ in pair_intervals for pt in (gs, ge)})
    grouped_out: list[dict[str, Any]] = []

    for idx in range(len(boundaries) - 1):
        t0 = boundaries[idx]
        t1 = boundaries[idx + 1]
        if t1 - t0 < 0.25:
            continue
        mid = 0.5 * (t0 + t1)

        adj: dict[str, set[str]] = {}
        edge_snrs: dict[tuple[str, str], float] = {}
        for gs, ge, va, vb, snr in pair_intervals:
            if gs <= mid <= ge:
                adj.setdefault(va, set()).add(vb)
                adj.setdefault(vb, set()).add(va)
                key = (va, vb) if va < vb else (vb, va)
                edge_snrs[key] = max(edge_snrs.get(key, 0.0), snr)

        visited: set[str] = set()
        for start_v in sorted(adj.keys()):
            if start_v in visited:
                continue
            comp: list[str] = []
            stack = [start_v]
            visited.add(start_v)
            while stack:
                u = stack.pop()
                comp.append(u)
                for nxt in adj.get(u, ()):
                    if nxt not in visited:
                        visited.add(nxt)
                        stack.append(nxt)
            if len(comp) < 2:
                continue
            comp.sort()
            comp_snr = max(
                (
                    snr
                    for (u, v), snr in edge_snrs.items()
                    if u in comp and v in comp
                ),
                default=0.0,
            )
            # Coalesce consecutive elementary intervals with identical video_ids
            if (
                grouped_out
                and grouped_out[-1]["video_ids"] == comp
                and abs(grouped_out[-1]["global_end"] - t0) <= 0.05
            ):
                grouped_out[-1]["global_end"] = round(t1, 3)
                grouped_out[-1]["peak_snr"] = round(max(grouped_out[-1]["peak_snr"], comp_snr), 2)
            else:
                grouped_out.append(
                    {
                        "global_start": round(t0, 3),
                        "global_end": round(t1, 3),
                        "video_ids": comp,
                        "peak_snr": round(comp_snr, 2),
                    }
                )

    return grouped_out
