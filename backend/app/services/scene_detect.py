import json
import logging
import subprocess
import tempfile
import time
from collections.abc import Callable
from contextvars import ContextVar
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from backend.app.config import settings
from backend.app.services.hardware import ensure_cuda_shared_libs_loaded, resolve_gpu_target
from backend.app.services.hls import probe_hls_source
from backend.tasks.base import purge_gpu_memory

logger = logging.getLogger(__name__)
_ACTIVE_CUT_SCORES: ContextVar[dict[float, float] | None] = ContextVar("_ACTIVE_CUT_SCORES", default=None)


class SceneInterval(BaseModel):
    scene_id: str
    index: int
    src_start: float
    src_end: float
    duration_seconds: float
    detection_method: str = "adaptive"
    transition_score: float = 0.0


class SceneDetectionResult(BaseModel):
    video_id: str
    input_video_path: str
    output_json_path: str
    duration_seconds: float
    total_scenes: int
    scenes: list[SceneInterval] = Field(default_factory=list)


def _normalize_scene_bounds(
    raw_bounds: list[tuple[float, float]],
    total_duration: float,
    min_scene_seconds: float,
) -> list[tuple[float, float]]:
    """Clamp intervals to [0, duration], eliminate gaps, and merge ultra-short trailing slivers."""
    if total_duration <= 0:
        return []

    cleaned: list[tuple[float, float]] = []
    for start, end in sorted(raw_bounds, key=lambda b: b[0]):
        s = max(0.0, min(total_duration, float(start)))
        e = max(s, min(total_duration, float(end)))
        if e - s > 0.05:
            cleaned.append((s, e))

    if not cleaned:
        return [(0.0, round(total_duration, 3))]

    # Snap first start to 0 and last end to total_duration, filling any tiny rounding gaps
    stitched: list[list[float]] = [[0.0, cleaned[0][1]]]
    for s, e in cleaned[1:]:
        prev = stitched[-1]
        if s > prev[1]:
            prev[1] = s
        if e > prev[1]:
            stitched.append([prev[1], e])
    stitched[-1][1] = total_duration

    # Merge tiny edge slivers (< min_scene_seconds) into neighbors when multiple cuts exist
    if min_scene_seconds > 0 and len(stitched) > 1:
        merged: list[list[float]] = []
        for seg in stitched:
            if merged and (seg[1] - seg[0]) < min_scene_seconds * 0.5:
                merged[-1][1] = seg[1]
            else:
                merged.append(list(seg))
        if len(merged) > 1 and (merged[0][1] - merged[0][0]) < min_scene_seconds * 0.5:
            merged[1][0] = merged[0][0]
            merged.pop(0)
        stitched = merged

    return [(round(s, 3), round(e, 3)) for s, e in stitched if e > s]


def _timecode_seconds(timecode: object) -> float:
    sec = getattr(timecode, "seconds", None)
    if sec is not None:
        return float(sec)
    if hasattr(timecode, "get_seconds"):
        return float(timecode.get_seconds())
    return 0.0


def _build_fade_aware_detector(
    adaptive_threshold: float,
    min_scene_frames: int,
    effective_fps: float,
) -> object:
    """Create an AdaptiveDetector subclass that also detects cross-dissolves/fades.

    Standard AdaptiveDetector (window_width=2) compares each frame strictly against its
    immediate +/-2 neighbors, causing smooth cross-fades across 4-15 frames to self-dilute.
    Evaluating an outer baseline excluding the inner dissolve core catches fade peaks in a
    single HSV pass without tripping on sustained fast gameplay motion.
    """
    from scenedetect import AdaptiveDetector

    dissolve_half = max(4, int(round(0.75 * effective_fps)))
    outer_half = max(dissolve_half + 4, int(round(1.5 * effective_fps)))
    fade_min_val = 4.0

    class _FadeAwareAdaptiveDetector(AdaptiveDetector):
        def __init__(self) -> None:
            super().__init__(
                adaptive_threshold=adaptive_threshold,
                min_scene_len=min_scene_frames,
            )
            self._inner_w = self.window_width
            self._dissolve_w = max(self._inner_w + 2, dissolve_half)
            self._fade_w = max(self._dissolve_w + 4, outer_half)
            self._peak_w = max(self._inner_w, int(round(0.35 * effective_fps)))
            self._fade_buf: list[tuple[object, float]] = []

        def process_frame(self, timecode: object, frame_img: object) -> list[object]:
            super(AdaptiveDetector, self).process_frame(timecode=timecode, frame_img=frame_img)
            if self._frame_score is None:
                return []
            if self._last_cut is None:
                self._last_cut = timecode

            self._fade_buf.append((timecode, float(self._frame_score)))
            req = 1 + 2 * self._fade_w
            if len(self._fade_buf) < req:
                return []
            self._fade_buf = self._fade_buf[-req:]

            c = self._fade_w
            target_tc, target_score = self._fade_buf[c]

            inner_scores = [
                s
                for _, s in self._fade_buf[c - self._inner_w : c]
                + self._fade_buf[c + 1 : c + self._inner_w + 1]
            ]
            inner_avg = sum(inner_scores) / max(1, len(inner_scores))
            inner_ratio = (
                min(target_score / inner_avg, 255.0)
                if inner_avg > 1e-5
                else (255.0 if target_score >= self.min_content_val else 0.0)
            )
            hard_cut = inner_ratio >= self.adaptive_threshold and target_score >= self.min_content_val

            outer_scores = [
                s
                for _, s in self._fade_buf[: c - self._dissolve_w]
                + self._fade_buf[c + self._dissolve_w + 1 :]
            ]
            outer_avg = sum(outer_scores) / max(1, len(outer_scores))
            outer_ratio = (
                min(target_score / outer_avg, 255.0)
                if outer_avg > 1e-5
                else (255.0 if target_score >= fade_min_val else 0.0)
            )
            core_scores = [s for _, s in self._fade_buf[c - self._peak_w : c + self._peak_w + 1]]
            is_peak = target_score >= max(core_scores)
            fade_cut = (
                is_peak
                and outer_ratio >= max(2.2, self.adaptive_threshold - 0.5)
                and target_score >= fade_min_val
            )

            if (hard_cut or fade_cut) and (target_tc - self._last_cut) >= self.min_scene_len:
                self._last_cut = target_tc
                scores_map = _ACTIVE_CUT_SCORES.get()
                if scores_map is not None:
                    cut_sec = round(_timecode_seconds(target_tc), 3)
                    scores_map[cut_sec] = round(max(float(target_score), scores_map.get(cut_sec, 0.0)), 3)
                return [target_tc]
            return []

    return _FadeAwareAdaptiveDetector()


def _probe_video_fps(video_path: Path, default_fps: float = 30.0) -> float:
    """Query source stream frame rate via ffprobe, falling back cleanly."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=r_frame_rate,avg_frame_rate",
        "-of",
        "json",
        str(video_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=8, check=False)
        if proc.returncode == 0 and proc.stdout:
            data = json.loads(proc.stdout)
            for stream in data.get("streams", []):
                for key in ("avg_frame_rate", "r_frame_rate"):
                    raw = stream.get(key)
                    if isinstance(raw, str) and "/" in raw:
                        num_s, den_s = raw.split("/", 1)
                        num, den = float(num_s), float(den_s)
                        if den > 0 and 1.0 <= (num / den) <= 240.0:
                            return num / den
    except Exception:
        pass
    return default_fps


def _run_scenedetect(
    video_path: Path,
    adaptive_threshold: float,
    min_length_seconds: float,
    frame_skip: int,
    downscale_factor: int,
    total_duration: float,
    on_progress: Callable[[int, str], None] | None = None,
) -> list[tuple[float, float]]:
    """Invoke fade-aware AdaptiveDetector + ThresholdDetector over a fast downscaled FFmpeg pipe."""
    from scenedetect import FrameTimecode, ThresholdDetector

    stream_info = probe_hls_source(video_path)
    src_w = max(64, int(stream_info.width or 1280))
    src_h = max(64, int(stream_info.height or 720))
    src_fps = _probe_video_fps(video_path, default_fps=30.0)

    eff_downscale = max(1, downscale_factor)
    target_w = min(src_w, max(320, min(540, src_w // eff_downscale))) & ~1
    target_h = max(64, int(round(src_h * (target_w / src_w))) & ~1)

    skip = max(0, frame_skip)
    effective_fps = round(max(12.0, min(30.0, src_fps / (1 + skip))), 3)

    min_scene_frames = max(1, int(round(min_length_seconds * effective_fps)))
    min_black_out_frames = max(
        1, int(round((settings.scene_min_black_frames * (1 + skip)) * (effective_fps / max(1.0, src_fps))))
    )

    det_adaptive = _build_fade_aware_detector(
        adaptive_threshold=adaptive_threshold,
        min_scene_frames=min_scene_frames,
        effective_fps=effective_fps,
    )
    det_threshold = ThresholdDetector(
        threshold=settings.scene_black_threshold,
        min_scene_len=min_scene_frames,
        fade_bias=0.0,
        min_out_length=min_black_out_frames,
    )

    frame_bytes = target_w * target_h * 3
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"fps={effective_fps},scale={target_w}:{target_h}",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "pipe:1",
    ]

    last_emit = time.monotonic()
    last_pct = 10
    cuts: list[float] = []
    frame_idx = 0

    with tempfile.TemporaryFile(mode="w+b") as stderr_file:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=stderr_file)
        assert proc.stdout is not None
        try:
            while True:
                raw = proc.stdout.read(frame_bytes)
                if len(raw) < frame_bytes:
                    break
                frame_bgr = np.frombuffer(raw, dtype=np.uint8).reshape((target_h, target_w, 3))
                tc = FrameTimecode(frame_idx, fps=effective_fps)
                for detector in (det_adaptive, det_threshold):
                    found = detector.process_frame(tc, frame_bgr)
                    if found:
                        for cut_tc in found:
                            cuts.append(round(_timecode_seconds(cut_tc), 3))

                frame_idx += 1
                if on_progress and total_duration > 0:
                    now = time.monotonic()
                    if now - last_emit >= 1.2:
                        sec = frame_idx / effective_fps
                        pct = min(95, max(10, 10 + int((sec / total_duration) * 85)))
                        if pct > last_pct or now - last_emit >= 2.5:
                            last_pct = pct
                            last_emit = now
                            on_progress(
                                pct,
                                f"Analyzing scene cuts ({round(sec)}s / {round(total_duration)}s)",
                            )

            end_tc = FrameTimecode(frame_idx, fps=effective_fps)
            for detector in (det_adaptive, det_threshold):
                tail = detector.post_process(end_tc)
                if tail:
                    for cut_tc in tail:
                        cuts.append(round(_timecode_seconds(cut_tc), 3))
        finally:
            try:
                proc.stdout.close()
            except OSError:
                pass
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

        return_code = proc.returncode
        stderr_file.seek(0)
        stderr_bytes = stderr_file.read()

    if return_code not in (0, None) and frame_idx == 0:
        raise RuntimeError(
            f"FFmpeg scene scan failed (code {return_code}): "
            f"{stderr_bytes.decode('utf-8', errors='ignore').strip()}"
        )

    stream_end = round(max(total_duration, frame_idx / effective_fps), 3)
    if stream_end <= 0.0:
        return []

    filtered_cuts: list[float] = []
    for c in sorted(cuts):
        if c <= 0.05 or c >= stream_end - 0.05:
            continue
        if filtered_cuts and (c - filtered_cuts[-1]) < max(0.25, min_length_seconds - 0.05):
            continue
        filtered_cuts.append(c)

    if not filtered_cuts:
        return [(0.0, stream_end)]

    bounds: list[tuple[float, float]] = []
    prev = 0.0
    for c in filtered_cuts:
        if c > prev + 0.05:
            bounds.append((prev, c))
            prev = c
    if stream_end > prev + 0.05:
        bounds.append((prev, stream_end))
    return bounds


def _get_transnetv2_model_path() -> Path:
    """Resolve or download the lightweight TransNetV2 ONNX shot-boundary model into persistent storage."""
    model_dir = Path(settings.scene_model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import hf_hub_download

    downloaded = hf_hub_download(
        repo_id="elya5/transnetv2",
        filename="transnetv2.onnx",
        cache_dir=str(model_dir),
    )
    return Path(downloaded)


def _group_active_indices(indices: np.ndarray, max_bridge: int = 3) -> list[list[int]]:
    if len(indices) == 0:
        return []
    groups: list[list[int]] = [[int(indices[0])]]
    for idx_val in indices[1:]:
        idx = int(idx_val)
        if idx - groups[-1][-1] <= max_bridge:
            groups[-1].append(idx)
        else:
            groups.append([idx])
    return groups


def _extract_transnetv2_cuts(
    single_preds: np.ndarray,
    all_preds: np.ndarray,
    effective_fps: float,
    threshold: float,
    min_length_seconds: float,
    frame_lumas: np.ndarray | None = None,
) -> tuple[list[float], dict[float, float]]:
    """Convert frame-level TransNetV2 probabilities and dip-to-dark valleys into cut timestamps."""
    if len(single_preds) == 0:
        return [], {}

    raw_cuts: list[tuple[float, float]] = []

    # 1. Hard cuts and medium-speed transitions exceeding threshold
    scores = np.maximum(single_preds, all_preds)
    for grp in _group_active_indices(np.where(scores >= threshold)[0], max_bridge=3):
        best_idx = max(grp, key=lambda i: float(scores[i]))
        cut_sec = round((best_idx + 1) / effective_fps, 3)
        raw_cuts.append((cut_sec, float(scores[best_idx])))

    # 2. Slow gradual dissolves/fades where all_frame_pred spreads across >= 0.25s below threshold
    gradual_floor = min(threshold * 0.45, 0.18)
    min_plateau_frames = max(5, int(round(0.25 * effective_fps)))
    for grp in _group_active_indices(np.where(all_preds >= max(0.10, threshold * 0.28))[0], max_bridge=3):
        if len(grp) < min_plateau_frames:
            continue
        grp_vals = all_preds[grp]
        peak_prob = float(grp_vals.max())
        if float(grp_vals.sum()) >= 1.2 or peak_prob >= gradual_floor:
            best_idx = max(grp, key=lambda i: float(all_preds[i]))
            cut_sec = round((best_idx + 1) / effective_fps, 3)
            raw_cuts.append((cut_sec, peak_prob))

    # 3. Dip-to-dark / fade-through-black valleys (catches fades even with HUD/watermark overlays)
    if frame_lumas is not None and len(frame_lumas) > 4:
        look_frames = max(6, int(round(2.0 * effective_fps)))
        dark_dips = _group_active_indices(np.where(frame_lumas <= 14.0)[0], max_bridge=2)
        for grp in dark_dips:
            if len(grp) < 2:
                continue
            start_i, end_i = grp[0], grp[-1]
            pre_slice = frame_lumas[max(0, start_i - look_frames) : start_i]
            post_slice = frame_lumas[end_i + 1 : min(len(frame_lumas), end_i + 1 + look_frames)]
            if len(pre_slice) == 0 or len(post_slice) == 0:
                continue
            if float(pre_slice.max()) >= 22.0 and float(post_slice.max()) >= 22.0:
                darkest_idx = min(grp, key=lambda i: float(frame_lumas[i]))
                cut_sec = round((darkest_idx + 1) / effective_fps, 3)
                raw_cuts.append((cut_sec, max(threshold, 0.75)))

    filtered_cuts: list[float] = []
    cut_scores: dict[float, float] = {}
    min_gap = max(0.25, min_length_seconds - 0.05)
    for cut_sec, prob in sorted(raw_cuts, key=lambda item: (item[0], -item[1])):
        if cut_sec <= 0.05:
            continue
        if filtered_cuts and (cut_sec - filtered_cuts[-1]) < min_gap:
            continue
        filtered_cuts.append(cut_sec)
        cut_scores[cut_sec] = round(prob * 100.0, 2)

    return filtered_cuts, cut_scores


def _build_transnetv2_session(
    model_path: Path,
    use_gpu: bool,
    gpu_device_index: int,
):
    import onnxruntime as ort

    avail = ort.get_available_providers()
    if use_gpu and "CUDAExecutionProvider" in avail:
        ensure_cuda_shared_libs_loaded()
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        provider_options = [{"device_id": str(gpu_device_index)}, {}]
        return ort.InferenceSession(str(model_path), providers=providers, provider_options=provider_options), True
    return ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"]), False


def _run_transnetv2(
    video_path: Path,
    threshold: float,
    min_length_seconds: float,
    total_duration: float,
    use_gpu: bool = True,
    gpu_device_index: int = 0,
    on_progress: Callable[[int, str], None] | None = None,
) -> tuple[list[tuple[float, float]], dict[float, float]]:
    """Run TransNetV2 ONNX in streaming 100-frame windows (48x27 RGB) with explicit GPU cleanup."""
    model_path = _get_transnetv2_model_path()
    src_fps = _probe_video_fps(video_path, default_fps=30.0)
    effective_fps = round(max(12.0, min(30.0, src_fps)), 3)

    tw, th = 48, 27
    frame_bytes = tw * th * 3
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"fps={effective_fps},scale={tw}:{th}",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]

    sess, using_cuda = _build_transnetv2_session(model_path, use_gpu=use_gpu, gpu_device_index=gpu_device_index)
    input_name = sess.get_inputs()[0].name

    single_chunks: list[np.ndarray] = []
    all_chunks: list[np.ndarray] = []
    total_frames = 0
    last_emit = time.monotonic()
    last_pct = 10

    def _infer_window(win: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        nonlocal sess, using_cuda
        batch = win[None, ...].astype(np.float32, copy=False)
        try:
            o0, o1 = sess.run(None, {input_name: batch})
        except Exception as exc:
            if using_cuda:
                logger.warning("TransNetV2 CUDA inference failed (%s); falling back to CPU.", exc)
                del sess
                purge_gpu_memory()
                sess, using_cuda = _build_transnetv2_session(model_path, use_gpu=False, gpu_device_index=0)
                o0, o1 = sess.run(None, {input_name: batch})
            else:
                raise
        return o0[0, 25:75, 0], o1[0, 25:75, 0]

    buf: list[np.ndarray] = []
    frame_lumas: list[float] = []
    last_frame: np.ndarray | None = None

    try:
        with tempfile.TemporaryFile(mode="w+b") as stderr_file:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=stderr_file)
            assert proc.stdout is not None
            try:
                while True:
                    raw = proc.stdout.read(frame_bytes)
                    if len(raw) < frame_bytes:
                        break
                    frame = np.frombuffer(raw, dtype=np.uint8).reshape((th, tw, 3))
                    if last_frame is None:
                        buf.extend([frame] * 25)
                    last_frame = frame
                    buf.append(frame)
                    frame_lumas.append(float(frame.mean()))
                    total_frames += 1

                    if len(buf) == 100:
                        s_pred, a_pred = _infer_window(np.stack(buf, axis=0))
                        single_chunks.append(s_pred)
                        all_chunks.append(a_pred)
                        buf = buf[50:]

                        if on_progress and total_duration > 0:
                            now = time.monotonic()
                            if now - last_emit >= 1.2:
                                sec = total_frames / effective_fps
                                pct = min(95, max(10, 10 + int((sec / total_duration) * 85)))
                                if pct > last_pct or now - last_emit >= 2.5:
                                    last_pct = pct
                                    last_emit = now
                                    on_progress(
                                        pct,
                                        f"TransNetV2 scene scan ({round(sec)}s / {round(total_duration)}s)",
                                    )
            finally:
                try:
                    proc.stdout.close()
                except OSError:
                    pass
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()

            return_code = proc.returncode
            stderr_file.seek(0)
            stderr_bytes = stderr_file.read()

        if return_code not in (0, None) and total_frames == 0:
            raise RuntimeError(
                f"FFmpeg TransNetV2 decode failed (code {return_code}): "
                f"{stderr_bytes.decode('utf-8', errors='ignore').strip()}"
            )

        if total_frames == 0 or last_frame is None:
            return [], {}

        # Flush remaining buffered frames with tail padding
        collected = sum(len(c) for c in single_chunks)
        while collected < total_frames:
            while len(buf) < 100:
                buf.append(last_frame)
            s_pred, a_pred = _infer_window(np.stack(buf[:100], axis=0))
            single_chunks.append(s_pred)
            all_chunks.append(a_pred)
            collected += 50
            buf = buf[50:]
    finally:
        if "sess" in locals() and sess is not None:
            del sess
        purge_gpu_memory()

    single_preds = np.concatenate(single_chunks)[:total_frames]
    all_preds = np.concatenate(all_chunks)[:total_frames]

    stream_end = round(max(total_duration, total_frames / effective_fps), 3)
    if stream_end <= 0.0:
        return [], {}

    raw_cuts, cut_scores = _extract_transnetv2_cuts(
        single_preds=single_preds,
        all_preds=all_preds,
        effective_fps=effective_fps,
        threshold=threshold,
        min_length_seconds=min_length_seconds,
        frame_lumas=np.asarray(frame_lumas, dtype=np.float32),
    )
    filtered_cuts = [c for c in raw_cuts if c < stream_end - 0.05]
    if not filtered_cuts:
        return [(0.0, stream_end)], {}

    bounds: list[tuple[float, float]] = []
    prev = 0.0
    for c in filtered_cuts:
        if c > prev + 0.05:
            bounds.append((prev, c))
            prev = c
    if stream_end > prev + 0.05:
        bounds.append((prev, stream_end))
    return bounds, cut_scores


def detect_video_scenes(
    video_path: Path,
    output_json_path: Path,
    video_id: str,
    detector: str | None = None,
    transnet_threshold: float | None = None,
    min_length_seconds: float | None = None,
    adaptive_threshold: float | None = None,
    frame_skip: int | None = None,
    downscale_factor: int | None = None,
    gpu_enabled: bool | None = None,
    gpu_device_index: int | None = None,
    on_progress: Callable[[int, str], None] | None = None,
) -> SceneDetectionResult:
    """Detect editorial cut intervals for a video and persist scenes.json."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    min_len = min_length_seconds if min_length_seconds is not None else settings.scene_min_length_seconds
    threshold = adaptive_threshold if adaptive_threshold is not None else settings.scene_adaptive_threshold
    skip = frame_skip if frame_skip is not None else settings.scene_frame_skip
    downscale = downscale_factor if downscale_factor is not None else settings.scene_downscale_factor
    det_mode = (detector or getattr(settings, "scene_detector", "auto")).strip().lower()
    tn_thresh = (
        float(transnet_threshold)
        if transnet_threshold is not None
        else float(getattr(settings, "scene_transnet_threshold", 0.4))
    )

    if on_progress:
        on_progress(5, "Probing video duration before scene cut detection")

    stream_info = probe_hls_source(video_path)
    duration = float(stream_info.duration_seconds or 0.0)

    scores_map: dict[float, float] = {}
    used_method = "adaptive"

    if det_mode in ("auto", "transnetv2"):
        eff_gpu, eff_gpu_idx = resolve_gpu_target(gpu_enabled, gpu_device_index)
        if on_progress:
            dev_label = f"CUDA:{eff_gpu_idx}" if eff_gpu else "CPU"
            on_progress(10, f"Scanning editorial & fade cuts via TransNetV2 ({dev_label})")
        try:
            raw_bounds, scores_map = _run_transnetv2(
                video_path=video_path,
                threshold=tn_thresh,
                min_length_seconds=min_len,
                total_duration=duration,
                use_gpu=eff_gpu,
                gpu_device_index=eff_gpu_idx,
                on_progress=on_progress,
            )
            used_method = "transnetv2"
        except Exception as exc:
            if det_mode == "transnetv2":
                raise
            logger.warning("TransNetV2 unavailable (%s); falling back to PySceneDetect.", exc)
            det_mode = "adaptive"

    if det_mode == "adaptive":
        if on_progress:
            on_progress(10, "Scanning editorial cuts via PySceneDetect")
        token = _ACTIVE_CUT_SCORES.set(scores_map)
        try:
            raw_bounds = _run_scenedetect(
                video_path=video_path,
                adaptive_threshold=threshold,
                min_length_seconds=min_len,
                frame_skip=skip,
                downscale_factor=downscale,
                total_duration=duration,
                on_progress=on_progress,
            )
        finally:
            _ACTIVE_CUT_SCORES.reset(token)
        used_method = "adaptive"

    inferred_dur = max([duration, *(end for _, end in raw_bounds)], default=0.0)
    normalized = _normalize_scene_bounds(raw_bounds, inferred_dur, min_len)

    def _lookup_cut_score(ts: float) -> float:
        if not scores_map or ts <= 0.0:
            return 0.0
        best_val = 0.0
        best_dist = 0.6
        for cut_t, val in scores_map.items():
            dist = abs(cut_t - ts)
            if dist <= best_dist:
                best_dist = dist
                best_val = val
        return best_val if best_val > 0.0 else 1.0

    method = used_method if len(normalized) > 1 else "single_cut"
    scenes = [
        SceneInterval(
            scene_id=f"{video_id}:s{idx:03d}",
            index=idx,
            src_start=start,
            src_end=end,
            duration_seconds=round(end - start, 3),
            detection_method=method,
            transition_score=_lookup_cut_score(start) if idx > 0 else 0.0,
        )
        for idx, (start, end) in enumerate(normalized)
    ]

    result = SceneDetectionResult(
        video_id=video_id,
        input_video_path=str(video_path),
        output_json_path=str(output_json_path),
        duration_seconds=round(inferred_dur, 3),
        total_scenes=len(scenes),
        scenes=scenes,
    )

    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")

    if on_progress:
        on_progress(100, f"Detected {len(scenes)} scene segment{'s' if len(scenes) != 1 else ''}")

    return result


def find_latest_scenes_file(file_id: str) -> Path | None:
    """Locate the newest non-empty scenes.json produced for a video file_id."""
    if not settings.processing_dir.exists():
        return None
    matches = [
        p
        for p in settings.processing_dir.rglob(f"{file_id}/scenes.json")
        if p.is_file() and p.stat().st_size > 0
    ]
    if not matches:
        return None
    matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return matches[0]


def load_scenes_result(file_id: str) -> SceneDetectionResult | None:
    path = find_latest_scenes_file(file_id)
    if not path:
        return None
    try:
        return SceneDetectionResult.model_validate_json(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Failed to parse scenes JSON for %s: %s", file_id, exc)
        return None


def find_scene_for_timestamp(scenes: list[SceneInterval], timestamp_seconds: float) -> SceneInterval | None:
    """Return the enclosing SceneInterval for a timestamp (falling back to closest bound)."""
    if not scenes:
        return None
    for idx, scene in enumerate(scenes):
        is_last = idx == len(scenes) - 1
        if scene.src_start <= timestamp_seconds and (
            timestamp_seconds < scene.src_end or (is_last and timestamp_seconds <= scene.src_end + 0.5)
        ):
            return scene
    if timestamp_seconds < scenes[0].src_start:
        return scenes[0]
    return scenes[-1]

