import logging
import os
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from backend.app.config import settings
from backend.app.services.hls import is_hls_playlist_ready
from backend.app.services.scene_detect import load_scenes_result
from backend.app.services.sync import find_latest_ocr_file

logger = logging.getLogger(__name__)


@dataclass
class VideoArtifactReport:
    file_id: str
    filename: str
    relative_path: str
    video_path: Path
    missing_files: list[str] = field(default_factory=list)


@dataclass
class InventoryScanReport:
    total_videos: int
    videos_with_missing_files: int
    reports: list[VideoArtifactReport] = field(default_factory=list)


def _has_processing_artifact(file_id: str, filename: str) -> bool:
    if not settings.processing_dir.exists():
        return False
    for path in settings.processing_dir.rglob(f"{file_id}/{filename}"):
        if path.is_file() and path.stat().st_size > 0:
            return True
    return False


def get_missing_artifacts_for_video(file_id: str) -> list[str]:
    """Inspect local storage for missing generated artifacts for a single uploaded video."""
    missing: list[str] = []

    thumb_path = settings.thumbnails_dir / f"{file_id}.jpg"
    if not thumb_path.is_file() or thumb_path.stat().st_size == 0:
        missing.append("thumbnail")

    if not settings.pipeline_skip_stt:
        has_transcript = _has_processing_artifact(file_id, "transcript.json")
        # audio_16k.wav is cleaned up after HLS segmentation; only treat it as missing
        # if transcript.json itself hasn't been produced yet.
        if not has_transcript:
            if not _has_processing_artifact(file_id, "audio_16k.wav"):
                missing.append("audio")
            missing.append("transcript")

    if load_scenes_result(file_id) is None:
        missing.append("scenes")

    if find_latest_ocr_file(file_id) is None:
        missing.append("ocr")

    hls_playlist = settings.hls_dir / file_id / "playlist.m3u8"
    if not is_hls_playlist_ready(hls_playlist):
        missing.append("hls")

    return missing


def scan_all_uploaded_videos() -> InventoryScanReport:
    """Scan uploaded videos on disk and report any missing generated artifacts per video."""
    upload_root = settings.upload_dir.resolve()
    if not upload_root.exists():
        logger.info("Startup scan: upload directory %s does not exist yet.", upload_root)
        return InventoryScanReport(total_videos=0, videos_with_missing_files=0)

    reports: list[VideoArtifactReport] = []
    for root, dirnames, filenames in os.walk(upload_root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        for fname in sorted(filenames):
            ext = Path(fname).suffix.lower()
            if ext not in settings.allowed_extensions:
                continue
            file_path = Path(root) / fname
            rel_path = file_path.relative_to(upload_root).as_posix()
            file_id = str(uuid.uuid5(uuid.NAMESPACE_URL, rel_path))
            missing = get_missing_artifacts_for_video(file_id)
            reports.append(
                VideoArtifactReport(
                    file_id=file_id,
                    filename=fname,
                    relative_path=rel_path,
                    video_path=file_path,
                    missing_files=missing,
                )
            )

    missing_count = sum(1 for r in reports if r.missing_files)
    if missing_count:
        summary = ", ".join(
            f"{r.filename} ({','.join(r.missing_files)})" for r in reports if r.missing_files
        )
        logger.warning(
            "Startup local file scan: %d/%d video(s) missing artifacts: %s",
            missing_count,
            len(reports),
            summary,
        )
    else:
        logger.info(
            "Startup local file scan: %d video(s) checked, all artifacts present.",
            len(reports),
        )

    return InventoryScanReport(
        total_videos=len(reports),
        videos_with_missing_files=missing_count,
        reports=reports,
    )
