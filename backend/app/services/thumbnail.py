import json
import logging
import os
from pathlib import Path
import subprocess
import uuid

from backend.app.config import settings

logger = logging.getLogger(__name__)


def find_uploaded_file_by_id(file_id: str) -> Path | None:
    """Locate an uploaded video file on disk by its deterministic file_id (UUIDv5 of relative path)."""
    upload_root = settings.upload_dir.resolve()
    if not upload_root.exists():
        return None

    for root, dirnames, filenames in os.walk(upload_root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        for fname in filenames:
            ext = Path(fname).suffix.lower()
            if ext in settings.allowed_extensions:
                file_path = Path(root) / fname
                try:
                    rel_posix = file_path.relative_to(upload_root).as_posix()
                    if str(uuid.uuid5(uuid.NAMESPACE_URL, rel_posix)) == file_id:
                        return file_path
                except ValueError:
                    continue
    return None


def extract_video_thumbnail(
    video_path: Path,
    output_path: Path | None = None,
    timestamp: float = 1.0,
    width: int = 640,
) -> Path:
    """Extract a single frame thumbnail using FFmpeg and cache it on disk."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    if output_path is None:
        upload_root = settings.upload_dir.resolve()
        try:
            rel_posix = video_path.resolve().relative_to(upload_root).as_posix()
            file_id = str(uuid.uuid5(uuid.NAMESPACE_URL, rel_posix))
        except ValueError:
            file_id = video_path.stem
        output_path = settings.thumbnails_dir / f"{file_id}.jpg"

    if output_path.exists() and output_path.stat().st_size > 0:
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg",
        "-y",
        "-ss",
        f"{timestamp:.2f}",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-update",
        "1",
        "-vf",
        f"scale={width}:-2",
        "-q:v",
        "2",
        str(output_path),
    ]

    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0 or not output_path.exists() or output_path.stat().st_size == 0:
        # Fallback to beginning frame if seeking at timestamp failed (e.g. video shorter than 1s)
        cmd_fallback = [
            "ffmpeg",
            "-y",
            "-ss",
            "00:00:00",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-update",
            "1",
            "-vf",
            f"scale={width}:-2",
            "-q:v",
            "2",
            str(output_path),
        ]
        result_fallback = subprocess.run(
            cmd_fallback, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        if result_fallback.returncode != 0 or not output_path.exists() or output_path.stat().st_size == 0:
            logger.error(
                "FFmpeg thumbnail extraction failed for %s: %s",
                video_path,
                result_fallback.stderr.strip(),
            )
            raise RuntimeError(f"FFmpeg thumbnail extraction failed: {result_fallback.stderr.strip()}")

    return output_path


def read_video_meta(file_id: str) -> dict[str, object]:
    """Read cached metadata JSON for a video file_id."""
    cache_path = settings.thumbnails_dir / f"{file_id}.meta.json"
    if not cache_path.exists():
        return {}
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def update_video_meta(file_id: str, **fields: object) -> dict[str, object]:
    """Merge and persist metadata fields for a video file_id."""
    meta = read_video_meta(file_id)
    for key, value in fields.items():
        if value is not None:
            meta[key] = value
    cache_path = settings.thumbnails_dir / f"{file_id}.meta.json"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(meta), encoding="utf-8")
    return meta


def probe_video_duration(video_path: Path, file_id: str) -> float | None:
    """Probe container duration via ffprobe and cache the result on disk."""
    cached = read_video_meta(file_id)
    val = cached.get("duration_seconds")
    if isinstance(val, (int, float)) and val > 0:
        return float(val)

    if not video_path.exists():
        return None

    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        str(video_path),
    ]
    try:
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=5)
        if result.returncode != 0:
            return None
        data = json.loads(result.stdout)
        raw_dur = data.get("format", {}).get("duration")
        if raw_dur is None:
            return None
        duration = float(raw_dur)
        if duration <= 0:
            return None
        update_video_meta(file_id, duration_seconds=duration)
        return duration
    except Exception:
        return None


