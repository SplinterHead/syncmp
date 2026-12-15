import json
import logging
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel

from backend.app.config import settings
from backend.app.services.hardware import resolve_gpu_target

logger = logging.getLogger(__name__)

_SUPPORTED_ENCODERS = ("h264_nvenc", "h264_videotoolbox", "libx264")


class HLSStreamInfo(BaseModel):
    width: int
    height: int
    duration_seconds: float
    has_audio: bool
    video_codec: str
    audio_codec: str | None = None


class HLSSegmentationResult(BaseModel):
    file_id: str
    input_video_path: str
    output_dir: str
    playlist_path: str
    segment_count: int
    duration_seconds: float
    video_encoder: str
    total_size_bytes: int


def is_hls_playlist_ready(playlist_path: Path) -> bool:
    """Verify an HLS VOD playlist exists, is non-empty, and terminated cleanly."""
    if not playlist_path.is_file() or playlist_path.stat().st_size == 0:
        return False
    try:
        content = playlist_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    if "playlist.m4s" in content:
        m4s = playlist_path.parent / "playlist.m4s"
        if not m4s.is_file() or m4s.stat().st_size == 0:
            return False
    return "#EXTM3U" in content and "#EXT-X-ENDLIST" in content


def probe_hls_source(video_path: Path) -> HLSStreamInfo:
    """Probe video dimensions, duration, and audio presence via ffprobe."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found at: {video_path}")

    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
        str(video_path),
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {result.stderr.strip()}")

    data = json.loads(result.stdout)
    streams = data.get("streams", [])
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    if not video_streams:
        raise ValueError(f"No video stream found in container: {video_path}")

    v_stream = video_streams[0]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]

    duration_raw = (
        v_stream.get("duration")
        or data.get("format", {}).get("duration")
        or 0.0
    )
    return HLSStreamInfo(
        width=int(v_stream.get("width") or 0),
        height=int(v_stream.get("height") or 0),
        duration_seconds=max(0.0, float(duration_raw)),
        has_audio=len(audio_streams) > 0,
        video_codec=str(v_stream.get("codec_name") or "unknown").lower(),
        audio_codec=str(audio_streams[0].get("codec_name") or "").lower() if audio_streams else None,
    )


def _probe_encoder_usable(encoder: str, gpu_device_index: int = 0) -> bool:
    """Test whether an FFmpeg video encoder succeeds on a single synthetic frame."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=256x144:d=0.04",
        "-frames:v",
        "1",
        "-c:v",
        encoder,
    ]
    if encoder == "h264_nvenc":
        cmd.extend(["-gpu", str(gpu_device_index)])
    cmd.extend([
        "-pix_fmt",
        "yuv420p",
        "-f",
        "null",
        "-",
    ])
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            timeout=5,
        )
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def clear_encoder_probe_cache() -> None:
    """Clear cached FFmpeg encoder probe results (e.g. after hardware refresh)."""
    detect_h264_encoder.cache_clear()


@lru_cache(maxsize=16)
def detect_h264_encoder(
    preferred: str = "auto",
    gpu_enabled: bool = True,
    gpu_device_index: int = 0,
) -> str:
    """Select the fastest working H.264 encoder: nvenc -> videotoolbox -> libx264."""
    normalized = preferred.strip().lower()
    if normalized in _SUPPORTED_ENCODERS:
        candidates = [normalized] + ([] if normalized == "libx264" else ["libx264"])
    else:
        candidates = list(_SUPPORTED_ENCODERS)

    if not gpu_enabled:
        candidates = [c for c in candidates if c != "h264_nvenc"]
        if normalized == "h264_nvenc":
            candidates = ["h264_videotoolbox", "libx264"]
        elif not candidates:
            candidates = ["libx264"]

    for candidate in candidates:
        if _probe_encoder_usable(candidate, gpu_device_index=gpu_device_index):
            logger.info(
                "Selected H.264 encoder for HLS segmentation: %s (gpu_enabled=%s, gpu=%d)",
                candidate,
                gpu_enabled,
                gpu_device_index,
            )
            return candidate

    logger.warning("Encoder probes failed; defaulting to libx264")
    return "libx264"


def _encoder_video_args(
    encoder: str,
    segment_seconds: int,
    gpu_device_index: int = 0,
) -> list[str]:
    if encoder == "h264_nvenc":
        return [
            "-c:v",
            "h264_nvenc",
            "-gpu",
            str(gpu_device_index),
            "-preset",
            "p4",
            "-rc",
            "vbr",
            "-cq",
            "23",
            "-b:v",
            "0",
            "-maxrate",
            "4500k",
            "-bufsize",
            "9000k",
            "-pix_fmt",
            "yuv420p",
        ]
    if encoder == "h264_videotoolbox":
        return [
            "-c:v",
            "h264_videotoolbox",
            "-q:v",
            "65",
            "-pix_fmt",
            "yuv420p",
        ]
    return [
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-maxrate",
        "4500k",
        "-bufsize",
        "9000k",
        "-sc_threshold",
        "0",
        "-pix_fmt",
        "yuv420p",
    ]


def segment_video_to_hls(
    video_path: Path,
    output_dir: Path,
    file_id: str,
    segment_seconds: int = 4,
    max_height: int = 720,
    preferred_encoder: str = "auto",
    segment_type: str | None = None,
    gpu_enabled: bool | None = None,
    gpu_device_index: int | None = None,
    on_progress: Callable[[int, str], None] | None = None,
) -> HLSSegmentationResult:
    """Transcode or stream-copy a video into single-file fMP4 or VOD TS HLS."""
    source_info = probe_hls_source(video_path)
    active_seg_type = (segment_type or settings.hls_segment_type or "fmp4").strip().lower()

    eff_gpu = settings.gpu_enabled if gpu_enabled is None else bool(gpu_enabled)
    if gpu_device_index is not None:
        eff_gpu_idx = int(gpu_device_index)
    elif eff_gpu:
        _, eff_gpu_idx = resolve_gpu_target(eff_gpu, settings.gpu_device_index)
    else:
        eff_gpu_idx = 0

    # Determine stream copy capabilities
    can_copy_video = (
        preferred_encoder.strip().lower() in ("auto", "copy")
        and source_info.video_codec == "h264"
        and (source_info.height == 0 or source_info.height <= max_height)
    )
    can_copy_audio = not source_info.has_audio or source_info.audio_codec == "aac"

    if can_copy_video and can_copy_audio:
        encoder = "copy"
    elif can_copy_video:
        encoder = "copy_video"
    else:
        encoder = detect_h264_encoder(
            preferred_encoder,
            gpu_enabled=eff_gpu,
            gpu_device_index=eff_gpu_idx,
        )

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = output_dir.parent / f".{output_dir.name}.staging"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    playlist_staging = staging_dir / "playlist.m3u8"
    segment_pattern = staging_dir / "seg_%05d.ts"

    cmd: list[str] = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-map",
        "0:v:0",
    ]

    if source_info.has_audio:
        cmd.extend(["-map", "0:a:0"])

    if encoder == "copy":
        cmd.extend(["-c:v", "copy"])
        if source_info.has_audio:
            cmd.extend(["-c:a", "copy"])
    elif encoder == "copy_video":
        cmd.extend(["-c:v", "copy"])
        if source_info.has_audio:
            cmd.extend([
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-ac",
                "2",
                "-ar",
                "48000",
            ])
    else:
        cmd.extend([
            "-vf",
            f"scale=-2:'min({max_height},ih)'",
            *_encoder_video_args(encoder, segment_seconds, gpu_device_index=eff_gpu_idx),
            "-force_key_frames",
            f"expr:gte(t,n_forced*{segment_seconds})",
        ])

        if source_info.has_audio:
            cmd.extend([
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-ac",
                "2",
                "-ar",
                "48000",
            ])

    cmd.extend([
        "-f",
        "hls",
        "-hls_time",
        str(segment_seconds),
        "-hls_playlist_type",
        "vod",
    ])

    if active_seg_type == "fmp4":
        cmd.extend([
            "-hls_segment_type",
            "fmp4",
            "-hls_flags",
            "single_file",
        ])
    else:
        cmd.extend([
            "-hls_segment_type",
            "mpegts",
            "-hls_flags",
            "independent_segments",
            "-hls_segment_filename",
            str(segment_pattern),
        ])

    cmd.extend([
        "-progress",
        "pipe:1",
        "-nostats",
        str(playlist_staging),
    ])

    if on_progress:
        on_progress(
            5,
            f"Segmenting HLS ({encoder}, {active_seg_type}, <= {max_height}p, {segment_seconds}s chunks)",
        )

    total_dur = max(source_info.duration_seconds, 0.1)
    last_pct = 5
    last_emit = time.monotonic()

    try:
        with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as stderr_file:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=stderr_file,
                text=True,
                bufsize=1,
            )

            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.strip()
                if line.startswith("out_time_us=") or line.startswith("out_time_ms="):
                    _, _, value = line.partition("=")
                    try:
                        # Both out_time_us and out_time_ms report microseconds in modern FFmpeg
                        out_seconds = int(value) / 1_000_000.0
                    except ValueError:
                        continue

                    pct = min(99, max(5, int((out_seconds / total_dur) * 100)))
                    now = time.monotonic()
                    if on_progress and (pct - last_pct >= 2 or now - last_emit >= 1.5):
                        last_pct = pct
                        last_emit = now
                        on_progress(
                            pct,
                            f"Processing HLS ({int(out_seconds)}s / {int(total_dur)}s via {encoder})",
                        )

            return_code = proc.wait()
            stderr_file.seek(0)
            stderr_output = stderr_file.read().strip()

        if return_code != 0:
            raise RuntimeError(f"FFmpeg HLS segmentation failed (code {return_code}): {stderr_output}")

        if not is_hls_playlist_ready(playlist_staging):
            raise RuntimeError("FFmpeg finished without writing a complete VOD playlist.")

        if active_seg_type == "fmp4":
            m4s_file = staging_dir / "playlist.m4s"
            if not m4s_file.is_file() or m4s_file.stat().st_size == 0:
                raise RuntimeError("FFmpeg finished without writing fMP4 media stream (playlist.m4s).")
            content = playlist_staging.read_text(encoding="utf-8", errors="ignore")
            segment_count = max(1, sum(1 for l in content.splitlines() if l.startswith("#EXTINF:")))
            total_size = playlist_staging.stat().st_size + m4s_file.stat().st_size
        else:
            segments = sorted(staging_dir.glob("seg_*.ts"))
            if not segments:
                raise RuntimeError("FFmpeg finished without generating any .ts segments.")
            segment_count = len(segments)
            total_size = playlist_staging.stat().st_size + sum(s.stat().st_size for s in segments)

        if output_dir.exists():
            shutil.rmtree(output_dir)
        staging_dir.rename(output_dir)
    except Exception:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    final_playlist = output_dir / "playlist.m3u8"
    if on_progress:
        on_progress(
            100,
            f"HLS ready ({segment_count} segments via {encoder}, {active_seg_type})",
        )

    return HLSSegmentationResult(
        file_id=file_id,
        input_video_path=str(video_path),
        output_dir=str(output_dir),
        playlist_path=str(final_playlist),
        segment_count=segment_count,
        duration_seconds=source_info.duration_seconds,
        video_encoder=encoder,
        total_size_bytes=total_size,
    )

