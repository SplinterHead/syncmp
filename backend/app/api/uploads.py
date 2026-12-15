import logging
import os
import shutil
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import aiofiles
from fastapi import APIRouter, Form, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse

from backend.app.config import settings
from backend.app.models import (
    InventoryScanResponse,
    InventoryVideoStatus,
    ReingestMissingRequest,
    ReingestMissingResponse,
    UploadedFileInfo,
    UploadedFileListResponse,
    UploadResponse,
    YouTubeIngestRequest,
    YouTubeIngestResponse,
)
from backend.app.services.cleanup import purge_video_artifacts
from backend.app.services.events import (
    attach_job_task_ids,
    clear_job_cancelled,
    collect_chain_task_ids,
    list_active_jobs,
    reconcile_orphaned_active_jobs,
    register_active_job,
)
from backend.app.services.hls import is_hls_playlist_ready
from backend.app.services.inventory import (
    get_missing_artifacts_for_video,
    scan_all_uploaded_videos,
)
from backend.app.services.runtime_settings import get_effective_settings
from backend.app.services.library import (
    attach_videos_to_session,
    get_session,
)
from backend.app.services.scene_detect import load_scenes_result
from backend.app.services.sync import (
    find_latest_ocr_file,
    load_sync_manifest,
)
from backend.app.services.thumbnail import (
    extract_video_thumbnail,
    find_uploaded_file_by_id,
    probe_video_duration,
    read_video_meta,
)
from backend.app.services.youtube import (
    canonical_youtube_url,
    deterministic_youtube_paths,
    extract_youtube_video_id,
)
from backend.tasks.pipeline import (
    dispatch_sequential_video_pipeline,
    dispatch_youtube_ingestion_pipeline,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/uploads", tags=["uploads"])


def _check_processing_status(file_id: str) -> tuple[bool, bool]:
    """Check if audio or transcript have already been generated for this file_id."""
    has_audio = False
    has_transcript = False
    if settings.processing_dir.exists():
        for p in settings.processing_dir.rglob(f"{file_id}/audio_16k.wav"):
            if p.is_file() and p.stat().st_size > 0:
                has_audio = True
                break
        for p in settings.processing_dir.rglob(f"{file_id}/transcript.json"):
            if p.is_file() and p.stat().st_size > 0:
                has_transcript = True
                break
    return has_audio, has_transcript


def _sanitize_path(base_dir: Path, relative_path: str) -> Path:
    """Resolve and ensure the target path stays within base_dir to avoid traversal."""
    # Strip leading/trailing slashes and resolve path
    cleaned = Path(relative_path.strip("/\\")).as_posix()
    target = (base_dir / cleaned).resolve()
    base_resolved = base_dir.resolve()
    if not str(target).startswith(str(base_resolved)):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid relative path '{relative_path}': directory traversal detected.",
        )
    return target


@router.post("", response_model=UploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_video(
    file: UploadFile,
    relative_path: str | None = Form(default=None),
    session_id: str | None = Form(default=None),
) -> UploadResponse:
    filename = file.filename or "unknown"
    ext = Path(filename).suffix.lower()

    if ext not in settings.allowed_extensions:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported file extension '{ext}'. "
                f"Allowed extensions: {sorted(settings.allowed_extensions)}"
            ),
        )

    # Use temporary file id for conflict avoidance during path generation
    temp_id = str(uuid.uuid4())

    # Build target destination path
    rel_path_str = relative_path.strip() if relative_path else filename
    # Prefix destination with file_id or preserve path
    target_path = _sanitize_path(settings.upload_dir, rel_path_str)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    # Avoid silent overwrite by appending id suffix if file exists
    if target_path.exists():
        stem = target_path.stem
        target_path = target_path.with_name(f"{stem}_{temp_id[:8]}{ext}")

    total_bytes = 0
    try:
        async with aiofiles.open(target_path, "wb") as out_file:
            while chunk := await file.read(settings.max_chunk_size_bytes):
                total_bytes += len(chunk)
                await out_file.write(chunk)
    except Exception as exc:
        if target_path.exists():
            target_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to stream write file: {str(exc)}",
        ) from exc
    finally:
        await file.close()

    rel_posix = str(target_path.relative_to(settings.upload_dir.resolve()).as_posix())
    file_id = str(uuid.uuid5(uuid.NAMESPACE_URL, rel_posix))
    clear_job_cancelled(file_id)
    if session_id and get_session(session_id) is not None:
        attach_videos_to_session(session_id, [file_id])
    thumbnail_url = f"/api/uploads/{file_id}/thumbnail"

    # Best-effort inline thumbnail and duration metadata extraction
    try:
        extract_video_thumbnail(target_path, settings.thumbnails_dir / f"{file_id}.jpg")
    except Exception:
        pass

    duration_seconds = probe_video_duration(target_path, file_id)
    hls_playlist = settings.hls_dir / file_id / "playlist.m3u8"
    hls_url = f"/api/hls/{file_id}/playlist.m3u8" if is_hls_playlist_ready(hls_playlist) else None

    info = UploadedFileInfo(
        file_id=file_id,
        filename=filename,
        relative_path=rel_posix,
        size_bytes=total_bytes,
        content_type=file.content_type,
        thumbnail_url=thumbnail_url,
        hls_url=hls_url,
        duration_seconds=duration_seconds,
        created_at=datetime.now(timezone.utc),
    )

    return UploadResponse(
        status="success",
        message=f"Uploaded '{filename}' successfully.",
        file=info,
    )


@router.post(
    "/youtube",
    response_model=YouTubeIngestResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def ingest_youtube_video(request: YouTubeIngestRequest) -> YouTubeIngestResponse:
    """Validate a single YouTube video URL and queue download + processing pipeline."""
    if not request.session_id.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="session_id cannot be empty.",
        )

    try:
        youtube_id = extract_youtube_video_id(request.url)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    watch_url = canonical_youtube_url(youtube_id)
    rel_posix, target_path, file_id = deterministic_youtube_paths(
        youtube_id,
        settings.upload_dir.resolve(),
    )
    clear_job_cancelled(file_id)
    if get_session(request.session_id) is not None:
        attach_videos_to_session(request.session_id, [file_id])

    cached_meta = read_video_meta(file_id)
    cached_title = cached_meta.get("title")
    cached_channel = cached_meta.get("channel_name")
    cached_source = cached_meta.get("source_url") or watch_url
    channel_name = str(cached_channel).strip() if isinstance(cached_channel, str) and cached_channel else None
    source_url = str(cached_source).strip() if isinstance(cached_source, str) and cached_source else watch_url
    display_name = (
        f"{cached_title}.mp4" if isinstance(cached_title, str) and cached_title else f"{youtube_id}.mp4"
    )

    has_audio, has_transcript = _check_processing_status(file_id)
    duration_seconds = probe_video_duration(target_path, file_id) if target_path.exists() else None
    hls_playlist = settings.hls_dir / file_id / "playlist.m3u8"
    hls_url = f"/api/hls/{file_id}/playlist.m3u8" if is_hls_playlist_ready(hls_playlist) else None
    size_bytes = target_path.stat().st_size if target_path.exists() else 0

    initial_detail = f"Queued YouTube download for '{youtube_id}'"
    active_job = register_active_job(
        file_id=file_id,
        filename=display_name,
        relative_path=rel_posix,
        session_id=request.session_id,
        stage="download",
        progress=0 if not target_path.exists() else 100,
        detail=initial_detail if not target_path.exists() else "Reusing cached YouTube video; queued pipeline",
        youtube_id=youtube_id,
        channel_name=channel_name,
        source_url=source_url,
    )

    payload = {
        "session_id": request.session_id,
        "video_id": file_id,
        "youtube_id": youtube_id,
        "youtube_url": watch_url,
        "video_path": str(target_path),
        "relative_path": rel_posix,
    }
    async_result = dispatch_youtube_ingestion_pipeline(payload)
    attach_job_task_ids(file_id, collect_chain_task_ids(async_result))

    info = UploadedFileInfo(
        file_id=file_id,
        filename=display_name,
        relative_path=rel_posix,
        channel_name=channel_name,
        source_url=source_url,
        size_bytes=size_bytes,
        content_type="video/mp4",
        thumbnail_url=f"/api/uploads/{file_id}/thumbnail" if target_path.exists() else None,
        hls_url=hls_url,
        duration_seconds=duration_seconds,
        audio_extracted=has_audio,
        transcript_ready=has_transcript,
        pipeline_status=active_job.status,
        active_stage=active_job.active_stage,
        active_progress=active_job.active_progress,
        active_detail=active_job.active_detail,
        stage_progress=active_job.stage_progress,
        created_at=datetime.now(timezone.utc),
    )

    return YouTubeIngestResponse(
        status="queued",
        message=f"Queued YouTube ingestion for '{youtube_id}'.",
        task_id=async_result.id,
        youtube_id=youtube_id,
        canonical_url=watch_url,
        file=info,
    )


_LAST_RECONCILE_AT = 0.0


def build_uploaded_file_list(
    allowed_ids: set[str] | None = None,
    library_session_id: str | None = None,
) -> UploadedFileListResponse:
    global _LAST_RECONCILE_AT
    now_mono = time.monotonic()
    if now_mono - _LAST_RECONCILE_AT >= 30.0:
        _LAST_RECONCILE_AT = now_mono
        reconcile_orphaned_active_jobs()

    upload_root = settings.upload_dir.resolve()
    active_jobs = list_active_jobs()

    if not upload_root.exists() and not active_jobs:
        return UploadedFileListResponse(total_files=0, total_size_bytes=0, files=[])

    manifest = load_sync_manifest(library_session_id=library_session_id)
    sync_by_id = {entry.file_id: entry for entry in manifest.videos} if manifest else {}

    files: list[UploadedFileInfo] = []
    seen_ids: set[str] = set()
    total_size = 0

    if upload_root.exists():
        for root, dirnames, filenames in os.walk(upload_root):
            dirnames[:] = [d for d in dirnames if not d.startswith(".")]
            for fname in filenames:
                ext = Path(fname).suffix.lower()
                if ext in settings.allowed_extensions:
                    file_path = Path(root) / fname
                    stat = file_path.stat()
                    rel_path = file_path.relative_to(upload_root).as_posix()
                    file_id = str(uuid.uuid5(uuid.NAMESPACE_URL, rel_path))
                    if allowed_ids is not None and file_id not in allowed_ids:
                        continue
                    seen_ids.add(file_id)
                    job = active_jobs.get(file_id)
                    has_audio, has_transcript = _check_processing_status(file_id)
                    has_ocr = find_latest_ocr_file(file_id) is not None
                    scenes_res = load_scenes_result(file_id)
                    sync_entry = sync_by_id.get(file_id)
                    duration_seconds = probe_video_duration(file_path, file_id)
                    meta = read_video_meta(file_id)
                    title = meta.get("title")
                    raw_channel = meta.get("channel_name") or (job.channel_name if job else None)
                    raw_source = meta.get("source_url") or (job.source_url if job else None)
                    channel_name = str(raw_channel).strip() if isinstance(raw_channel, str) and raw_channel else None
                    source_url = str(raw_source).strip() if isinstance(raw_source, str) and raw_source else None
                    display_filename = f"{title}.mp4" if isinstance(title, str) and title else fname
                    hls_playlist = settings.hls_dir / file_id / "playlist.m3u8"
                    hls_ready = is_hls_playlist_ready(hls_playlist)
                    hls_url = (
                        f"/api/hls/{file_id}/playlist.m3u8"
                        if hls_ready
                        else None
                    )
                    scenes_done = scenes_res is not None or bool(job and job.scenes_ready)
                    all_media_done = hls_ready and has_ocr and scenes_done
                    resolved_pipeline_status = (
                        None
                        if all_media_done and job and job.status != "error"
                        else (job.status if job else None)
                    )

                    # Mark audio ready when downstream STT/HLS exists (WAV may be cleaned post-HLS);
                    # only backfill transcript_ready when running in explicit skip-STT OCR-only mode.
                    if get_effective_settings().pipeline_skip_stt:
                        if (
                            hls_ready
                            or has_ocr
                            or (scenes_res is not None)
                            or (
                                job
                                and (
                                    job.stage_progress.get("scene_detect", 0) == 100
                                    or job.stage_progress.get("ocr", 0) > 0
                                    or job.scenes_ready
                                )
                            )
                        ):
                            has_audio = True
                            has_transcript = True
                    elif has_transcript or hls_ready:
                        has_audio = True

                    files.append(
                        UploadedFileInfo(
                            file_id=file_id,
                            filename=display_filename,
                            relative_path=rel_path,
                            channel_name=channel_name,
                            source_url=source_url,
                            size_bytes=stat.st_size,
                            content_type="video/mp4" if ext == ".mp4" else f"video/{ext.lstrip('.')}",
                            thumbnail_url=f"/api/uploads/{file_id}/thumbnail",
                            hls_url=hls_url,
                            duration_seconds=duration_seconds,
                            audio_extracted=has_audio,
                            transcript_ready=has_transcript,
                            ocr_ready=has_ocr,
                            scenes_ready=scenes_res is not None or bool(job and job.scenes_ready),
                            scene_count=scenes_res.total_scenes if scenes_res else (job.scene_count if job and job.scene_count else 0),
                            offset_seconds=sync_entry.offset_seconds if sync_entry else 0.0,
                            sync_status=sync_entry.sync_status if sync_entry else ("unmatched" if has_ocr else "pending"),
                            sync_confidence=sync_entry.confidence if sync_entry else 0.0,
                            pipeline_status=resolved_pipeline_status,
                            active_stage=job.active_stage if job else None,
                            active_progress=job.active_progress if job else None,
                            active_detail=job.active_detail if job else None,
                            stage_progress=job.stage_progress if job else {},
                            missing_files=(
                                []
                                if resolved_pipeline_status in {"queued", "processing"}
                                else get_missing_artifacts_for_video(file_id)
                            ),
                            created_at=datetime.fromtimestamp(stat.st_ctime, tz=timezone.utc),
                        )
                    )
                    total_size += stat.st_size

    # Include in-flight imports (e.g. active yt-dlp downloads before final .mp4 is moved into uploads/)
    for file_id, job in active_jobs.items():
        if file_id in seen_ids:
            continue
        if allowed_ids is not None and file_id not in allowed_ids:
            continue
        staging_bytes = 0
        if job.youtube_id:
            staging_dir = upload_root / "youtube" / f".{job.youtube_id}.staging"
            if staging_dir.exists():
                staging_bytes = sum(
                    p.stat().st_size for p in staging_dir.iterdir() if p.is_file()
                )
        thumb_path = settings.thumbnails_dir / f"{file_id}.jpg"
        meta = read_video_meta(file_id)
        meta_title = meta.get("title")
        meta_channel = meta.get("channel_name")
        meta_source = meta.get("source_url")
        inflight_filename = (
            f"{meta_title}.mp4"
            if isinstance(meta_title, str) and meta_title
            else job.filename
        )
        inflight_channel = (
            str(meta_channel).strip()
            if isinstance(meta_channel, str) and meta_channel
            else job.channel_name
        )
        inflight_source = (
            str(meta_source).strip()
            if isinstance(meta_source, str) and meta_source
            else job.source_url
        )
        inflight_scenes = load_scenes_result(file_id)
        inflight_scenes_ready = inflight_scenes is not None or bool(job.scenes_ready)
        inflight_scene_count = inflight_scenes.total_scenes if inflight_scenes else (job.scene_count or 0)
        files.append(
            UploadedFileInfo(
                file_id=file_id,
                filename=inflight_filename,
                relative_path=job.relative_path,
                channel_name=inflight_channel,
                source_url=inflight_source,
                size_bytes=staging_bytes,
                content_type=job.content_type or "video/mp4",
                thumbnail_url=f"/api/uploads/{file_id}/thumbnail" if thumb_path.is_file() else None,
                hls_url=None,
                duration_seconds=None,
                scenes_ready=inflight_scenes_ready,
                scene_count=inflight_scene_count,
                pipeline_status=job.status,
                active_stage=job.active_stage,
                active_progress=job.active_progress,
                active_detail=job.active_detail,
                stage_progress=job.stage_progress,
                created_at=job.updated_at,
            )
        )
        total_size += staging_bytes

    # Sort newest first
    files.sort(key=lambda x: x.created_at, reverse=True)

    return UploadedFileListResponse(
        total_files=len(files),
        total_size_bytes=total_size,
        files=files,
    )


@router.get("", response_model=UploadedFileListResponse)
async def list_uploads(
    session_id: str | None = Query(default=None, description="Optional library session ID filter"),
) -> UploadedFileListResponse:
    if session_id:
        sess = get_session(session_id)
        if sess is None:
            return UploadedFileListResponse(total_files=0, total_size_bytes=0, files=[])
        return build_uploaded_file_list(
            allowed_ids=set(sess.video_ids),
            library_session_id=session_id,
        )
    return build_uploaded_file_list()


@router.get("/scan", response_model=InventoryScanResponse)
async def scan_local_uploads() -> InventoryScanResponse:
    """Scan local uploaded videos on disk and report missing derived artifacts per video."""
    report = scan_all_uploaded_videos()
    return InventoryScanResponse(
        total_videos=report.total_videos,
        videos_with_missing_files=report.videos_with_missing_files,
        videos=[
            InventoryVideoStatus(
                file_id=r.file_id,
                filename=r.filename,
                relative_path=r.relative_path,
                missing_files=r.missing_files,
            )
            for r in report.reports
        ],
    )


@router.post(
    "/reingest-missing",
    response_model=ReingestMissingResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def reingest_missing_artifacts(
    request: ReingestMissingRequest,
) -> ReingestMissingResponse:
    """Queue sequential re-ingestion only for videos with missing artifacts, skipping existing files."""
    if not request.session_id.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="session_id cannot be empty.",
        )

    report = scan_all_uploaded_videos()
    active_jobs = list_active_jobs()
    requested_ids = set(request.video_ids) if request.video_ids else None
    if requested_ids is None and request.scope_to_session:
        sess = get_session(request.session_id)
        requested_ids = set(sess.video_ids) if sess else set()

    queued_ids: list[str] = []
    skipped_ids: list[str] = []
    last_task_id = ""

    for item in report.reports:
        if requested_ids is not None and item.file_id not in requested_ids:
            continue

        if not item.missing_files:
            skipped_ids.append(item.file_id)
            continue

        existing_job = active_jobs.get(item.file_id)
        if existing_job and existing_job.status in {"queued", "processing"}:
            skipped_ids.append(item.file_id)
            continue

        # Backfill missing thumbnail immediately on the API side when possible
        if "thumbnail" in item.missing_files:
            try:
                extract_video_thumbnail(
                    item.video_path,
                    settings.thumbnails_dir / f"{item.file_id}.jpg",
                )
            except Exception as exc:
                logger.debug("Inline thumbnail backfill failed for %s: %s", item.file_id, exc)

        pipeline_missing = [m for m in item.missing_files if m != "thumbnail"]
        if not pipeline_missing:
            skipped_ids.append(item.file_id)
            continue

        clear_job_cancelled(item.file_id)
        meta = read_video_meta(item.file_id)
        meta_title = meta.get("title")
        meta_channel = meta.get("channel_name")
        meta_source = meta.get("source_url")
        display_name = (
            f"{meta_title}.mp4" if isinstance(meta_title, str) and meta_title else item.filename
        )

        register_active_job(
            file_id=item.file_id,
            filename=display_name,
            relative_path=item.relative_path,
            session_id=request.session_id,
            stage="queued",
            progress=0,
            detail=f"Re-ingesting missing files: {', '.join(pipeline_missing)}",
            channel_name=str(meta_channel).strip() if isinstance(meta_channel, str) and meta_channel else None,
            source_url=str(meta_source).strip() if isinstance(meta_source, str) and meta_source else None,
            scenes_ready="scenes" not in pipeline_missing,
        )
        payload = {
            "session_id": request.session_id,
            "video_id": item.file_id,
            "video_path": str(item.video_path),
            "relative_path": item.relative_path,
            "force_reprocess": False,
        }
        async_result = dispatch_sequential_video_pipeline(payload)
        attach_job_task_ids(item.file_id, collect_chain_task_ids(async_result))
        last_task_id = getattr(async_result, "id", "") or ""
        queued_ids.append(item.file_id)

    return ReingestMissingResponse(
        session_id=request.session_id,
        queued_count=len(queued_ids),
        skipped_count=len(skipped_ids),
        queued_video_ids=queued_ids,
        skipped_video_ids=skipped_ids,
        task_id=last_task_id,
    )


@router.get("/{file_id}/thumbnail")
async def get_video_thumbnail(file_id: str) -> FileResponse:
    """Retrieve video thumbnail image or extract it dynamically via FFmpeg."""
    thumb_path = settings.thumbnails_dir / f"{file_id}.jpg"
    if thumb_path.exists() and thumb_path.stat().st_size > 0:
        return FileResponse(thumb_path, media_type="image/jpeg")

    video_path = find_uploaded_file_by_id(file_id)
    if not video_path or not video_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Video file with id '{file_id}' not found.",
        )

    try:
        extract_video_thumbnail(video_path, thumb_path)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate thumbnail: {str(exc)}",
        ) from exc

    return FileResponse(thumb_path, media_type="image/jpeg")


@router.delete("/{file_id}")
async def delete_uploaded_video(file_id: str) -> dict[str, object]:
    """Cancel active processing for a video and delete all associated media and JSON artifacts."""
    if not file_id or "/" in file_id or "\\" in file_id or ".." in file_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid video file_id.",
        )

    existed, revoked = purge_video_artifacts(file_id, recompute_sync=True)
    if not existed:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Video file with id '{file_id}' not found.",
        )

    return {
        "status": "deleted",
        "file_id": file_id,
        "revoked_tasks": revoked,
    }


