import logging
import shutil
from pathlib import Path

from backend.app.config import settings
from backend.app.services.events import clear_active_job, get_active_job, mark_job_cancelled
from backend.app.services.library import remove_video_from_all_sessions
from backend.app.services.sync import compute_ocr_sync_manifest, load_sync_manifest
from backend.app.services.thumbnail import find_uploaded_file_by_id, read_video_meta
from backend.app.services.youtube import extract_youtube_video_id
from backend.celery_app import celery_app

logger = logging.getLogger(__name__)


def _cleanup_empty_parents(start_dir: Path, stop_dir: Path) -> None:
    """Remove empty nested folders up to stop_dir without deleting stop_dir itself."""
    resolved_stop = stop_dir.resolve()
    current = start_dir.resolve()
    while current != resolved_stop and resolved_stop in current.parents:
        try:
            current.rmdir()
        except OSError:
            break
        current = current.parent


def purge_video_artifacts(
    file_id: str,
    *,
    recompute_sync: bool = True,
) -> tuple[bool, int]:
    """Cancel active Celery/yt-dlp work for file_id and delete all related files on disk.

    Returns (existed_anywhere, revoked_task_count).
    """
    upload_root = settings.upload_dir.resolve()
    active_job = get_active_job(file_id)
    video_path = find_uploaded_file_by_id(file_id)
    thumb_path = settings.thumbnails_dir / f"{file_id}.jpg"
    meta_path = settings.thumbnails_dir / f"{file_id}.meta.json"
    meta = read_video_meta(file_id)
    hls_dir = settings.hls_dir / file_id

    processing_dirs: list[Path] = []
    if settings.processing_dir.exists():
        direct_dir = settings.processing_dir / file_id
        if direct_dir.exists():
            processing_dirs.append(direct_dir)
        for child in settings.processing_dir.iterdir():
            if not child.is_dir() or child.name.startswith(".") or child.name == "sessions":
                continue
            candidate = child / file_id
            if candidate.exists():
                processing_dirs.append(candidate)

    youtube_id = active_job.youtube_id if active_job else None
    if not youtube_id:
        raw_source = meta.get("source_url")
        if isinstance(raw_source, str) and raw_source:
            try:
                youtube_id = extract_youtube_video_id(raw_source)
            except ValueError:
                youtube_id = None
    staging_dir = upload_root / "youtube" / f".{youtube_id}.staging" if youtube_id else None

    manifest = load_sync_manifest()
    in_manifest = bool(manifest and any(entry.file_id == file_id for entry in manifest.videos))

    affected_sessions = remove_video_from_all_sessions(file_id)

    exists_anywhere = any(
        [
            active_job is not None,
            video_path is not None and video_path.exists(),
            thumb_path.exists(),
            meta_path.exists(),
            hls_dir.exists(),
            bool(processing_dirs),
            bool(staging_dir and staging_dir.exists()),
            in_manifest,
            bool(affected_sessions),
        ]
    )
    if not exists_anywhere:
        return False, 0

    mark_job_cancelled(file_id)

    task_ids = list(active_job.celery_task_ids) if active_job else []
    for tid in task_ids:
        try:
            celery_app.control.revoke(tid, terminate=True, signal="SIGTERM")
        except Exception as exc:
            logger.debug("Celery revoke skipped for task %s: %s", tid, exc)

    if video_path and video_path.exists():
        parent = video_path.parent
        video_path.unlink(missing_ok=True)
        _cleanup_empty_parents(parent, upload_root)

    if staging_dir and staging_dir.exists():
        shutil.rmtree(staging_dir, ignore_errors=True)
        _cleanup_empty_parents(staging_dir.parent, upload_root)

    thumb_path.unlink(missing_ok=True)
    meta_path.unlink(missing_ok=True)

    for pdir in processing_dirs:
        shutil.rmtree(pdir, ignore_errors=True)

    if hls_dir.exists():
        shutil.rmtree(hls_dir, ignore_errors=True)

    clear_active_job(file_id)

    if recompute_sync:
        try:
            if affected_sessions:
                for sid in affected_sessions:
                    compute_ocr_sync_manifest(library_session_id=sid)
            else:
                compute_ocr_sync_manifest()
        except Exception as exc:
            logger.warning("Failed to refresh sync manifest after deleting %s: %s", file_id, exc)

    return True, len(task_ids)
