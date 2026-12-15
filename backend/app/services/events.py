import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import AsyncGenerator

import redis
import redis.asyncio as aioredis
from pydantic import BaseModel, Field

from backend.app.config import settings
from backend.app.models import ProcessingProgressEvent, ProcessingStage

logger = logging.getLogger(__name__)
GLOBAL_SESSION_ID = "global"


class ActiveJobState(BaseModel):
    file_id: str
    filename: str
    relative_path: str
    session_id: str
    status: str = "processing"  # queued | processing | error
    active_stage: str = "queued"
    active_progress: int = 0
    active_detail: str | None = None
    stage_progress: dict[str, int] = Field(default_factory=dict)
    celery_task_ids: list[str] = Field(default_factory=list)
    content_type: str | None = "video/mp4"
    youtube_id: str | None = None
    channel_name: str | None = None
    source_url: str | None = None
    scene_count: int | None = None
    scenes_ready: bool = False
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


def _active_jobs_dir() -> Path:
    return settings.processing_dir / ".active_jobs"


def _cancelled_marker_path(file_id: str) -> Path:
    return _active_jobs_dir() / f".{file_id}.cancelled"


def mark_job_cancelled(file_id: str) -> None:
    """Persist cancellation tombstones on disk and in Redis so active tasks abort cleanly."""
    if not file_id:
        return
    jobs_dir = _active_jobs_dir()
    jobs_dir.mkdir(parents=True, exist_ok=True)
    _cancelled_marker_path(file_id).write_text("cancelled", encoding="utf-8")
    try:
        r = get_sync_redis()
        r.set(f"syncmp:cancelled:{file_id}", "1", ex=3600)
    except Exception:
        pass


def clear_job_cancelled(file_id: str) -> None:
    """Clear cancellation markers when a video is newly uploaded or re-ingested."""
    if not file_id:
        return
    _cancelled_marker_path(file_id).unlink(missing_ok=True)
    try:
        r = get_sync_redis()
        r.delete(f"syncmp:cancelled:{file_id}")
    except Exception:
        pass


def is_job_cancelled(file_id: str) -> bool:
    """Return True if a video deletion/cancellation was requested."""
    if not file_id or file_id == "unknown":
        return False
    if _cancelled_marker_path(file_id).is_file():
        return True
    try:
        r = get_sync_redis()
        return bool(r.exists(f"syncmp:cancelled:{file_id}"))
    except Exception:
        return False


def collect_chain_task_ids(async_result: object) -> list[str]:
    """Walk a Celery AsyncResult parent chain to collect all queued task IDs."""
    ids: list[str] = []
    seen: set[str] = set()
    cur = async_result
    while cur is not None:
        tid = getattr(cur, "id", None)
        if not tid or tid in seen:
            break
        seen.add(tid)
        ids.append(str(tid))
        cur = getattr(cur, "parent", None)
    return ids


def _write_active_job(job: ActiveJobState) -> None:
    jobs_dir = _active_jobs_dir()
    jobs_dir.mkdir(parents=True, exist_ok=True)
    target = jobs_dir / f"{job.file_id}.json"
    tmp_path = jobs_dir / f".{job.file_id}.{os.getpid()}.tmp"
    tmp_path.write_text(job.model_dump_json(), encoding="utf-8")
    os.replace(tmp_path, target)


def get_active_job(file_id: str) -> ActiveJobState | None:
    path = _active_jobs_dir() / f"{file_id}.json"
    if not path.is_file() or path.stat().st_size == 0:
        return None
    try:
        return ActiveJobState.model_validate_json(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def list_active_jobs() -> dict[str, ActiveJobState]:
    jobs_dir = _active_jobs_dir()
    if not jobs_dir.exists():
        return {}
    result: dict[str, ActiveJobState] = {}
    for p in jobs_dir.glob("*.json"):
        if p.name.startswith("."):
            continue
        try:
            job = ActiveJobState.model_validate_json(p.read_text(encoding="utf-8"))
            result[job.file_id] = job
        except Exception:
            continue
    return result


def clear_active_job(file_id: str) -> None:
    path = _active_jobs_dir() / f"{file_id}.json"
    path.unlink(missing_ok=True)


def reconcile_orphaned_active_jobs(stale_after_seconds: float = 90.0) -> list[str]:
    """Remove persisted active-job markers whose Celery tasks are neither queued nor running.

    Protects against worker crashes (e.g. SIGSEGV) or ephemeral Redis resets leaving
    videos permanently stuck in 'processing' and hiding the UI's Re-ingest Missing action.
    """
    jobs = list_active_jobs()
    if not jobs:
        return []

    now = datetime.now(timezone.utc)
    stale_jobs = [
        job
        for job in jobs.values()
        if job.status in {"queued", "processing"}
        and (now - job.updated_at).total_seconds() >= stale_after_seconds
    ]
    if not stale_jobs:
        return []

    # Collect currently queued task IDs in Redis and actively running task IDs on Celery workers
    live_task_ids: set[str] = set()
    try:
        import base64
        r = get_sync_redis()
        r.ping()
        for raw in r.lrange("celery", 0, -1):
            try:
                msg = json.loads(raw)
                tid = (msg.get("headers") or {}).get("id")
                if tid:
                    live_task_ids.add(str(tid))
                body_b64 = msg.get("body")
                if body_b64:
                    body = json.loads(base64.b64decode(body_b64).decode("utf-8", errors="ignore"))
                    if isinstance(body, list) and body and isinstance(body[0], list) and body[0]:
                        arg0 = body[0][0]
                        if isinstance(arg0, dict) and arg0.get("video_id"):
                            live_task_ids.add(f"vid:{arg0['video_id']}")
            except Exception:
                continue
    except Exception:
        # Fail closed if Redis is unreachable (e.g. isolated unit tests)
        return []

    try:
        from backend.celery_app import celery_app

        active_map = celery_app.control.inspect(timeout=0.5).active() or {}
        for worker_tasks in active_map.values():
            for t in worker_tasks or ():
                if t.get("id"):
                    live_task_ids.add(str(t["id"]))
                args = t.get("args")
                if isinstance(args, list) and args and isinstance(args[0], dict) and args[0].get("video_id"):
                    live_task_ids.add(f"vid:{args[0]['video_id']}")
    except Exception:
        pass

    cleared: list[str] = []
    for job in stale_jobs:
        if f"vid:{job.file_id}" in live_task_ids:
            continue
        if any(tid in live_task_ids for tid in job.celery_task_ids):
            continue
        clear_active_job(job.file_id)
        cleared.append(job.file_id)

    if cleared:
        logger.warning(
            "Cleared %d orphaned active job marker(s) with no live Celery tasks: %s",
            len(cleared),
            ", ".join(cleared),
        )
    return cleared


def register_active_job(
    *,
    file_id: str,
    filename: str,
    relative_path: str,
    session_id: str,
    stage: str = "queued",
    progress: int = 0,
    detail: str | None = None,
    content_type: str | None = "video/mp4",
    youtube_id: str | None = None,
    channel_name: str | None = None,
    source_url: str | None = None,
    scene_count: int | None = None,
    scenes_ready: bool = False,
) -> ActiveJobState:
    existing = get_active_job(file_id)
    stage_progress = dict(existing.stage_progress) if existing else {}
    stage_progress[stage] = progress
    job = ActiveJobState(
        file_id=file_id,
        filename=filename or (existing.filename if existing else file_id),
        relative_path=relative_path or (existing.relative_path if existing else filename),
        session_id=session_id,
        status="processing",
        active_stage=stage,
        active_progress=progress,
        active_detail=detail,
        stage_progress=stage_progress,
        celery_task_ids=list(existing.celery_task_ids) if existing else [],
        content_type=content_type,
        youtube_id=youtube_id or (existing.youtube_id if existing else None),
        channel_name=channel_name or (existing.channel_name if existing else None),
        source_url=source_url or (existing.source_url if existing else None),
        scene_count=scene_count if scene_count is not None else (existing.scene_count if existing else None),
        scenes_ready=scenes_ready or (existing.scenes_ready if existing else False),
    )
    _write_active_job(job)
    return job


def attach_job_task_ids(file_id: str, task_ids: list[str]) -> ActiveJobState | None:
    """Attach Celery task IDs to an active job so deletion can revoke queued work."""
    if not task_ids:
        return None
    job = get_active_job(file_id)
    if job is None:
        return None
    merged = list(dict.fromkeys([*job.celery_task_ids, *task_ids]))
    job.celery_task_ids = merged
    job.updated_at = datetime.now(timezone.utc)
    _write_active_job(job)
    return job


def update_active_job_metadata(
    file_id: str,
    *,
    filename: str | None = None,
    channel_name: str | None = None,
    source_url: str | None = None,
    scene_count: int | None = None,
    scenes_ready: bool | None = None,
) -> ActiveJobState | None:
    """Update display metadata on an existing active job without overwriting progress."""
    job = get_active_job(file_id)
    if job is None:
        return None
    if filename:
        job.filename = filename
    if channel_name:
        job.channel_name = channel_name
    if source_url:
        job.source_url = source_url
    if scene_count is not None:
        job.scene_count = scene_count
    if scenes_ready is not None:
        job.scenes_ready = scenes_ready
    job.updated_at = datetime.now(timezone.utc)
    _write_active_job(job)
    return job


def record_job_progress(event: ProcessingProgressEvent) -> None:
    """Persist latest stage progress for a video so page reloads restore in-flight imports."""
    file_id = event.video_id
    if not file_id or file_id == "unknown" or is_job_cancelled(file_id):
        return

    stage = event.stage.value if isinstance(event.stage, ProcessingStage) else str(event.stage)
    if stage == ProcessingStage.COMPLETED.value:
        clear_active_job(file_id)
        return

    existing = get_active_job(file_id)
    stage_progress = dict(existing.stage_progress) if existing else {}
    stage_progress[stage] = event.progress

    filename = existing.filename if existing else file_id
    if stage == ProcessingStage.DOWNLOAD.value and event.progress == 100 and event.detail:
        # Match "Downloaded '<title>'"
        prefix = "Downloaded '"
        if event.detail.startswith(prefix) and event.detail.endswith("'"):
            filename = f"{event.detail[len(prefix):-1]}.mp4"

    scene_count = existing.scene_count if existing else None
    scenes_ready = existing.scenes_ready if existing else False
    if stage == ProcessingStage.SCENE_DETECT.value:
        if event.progress == 100:
            scenes_ready = True
        if event.detail:
            import re
            m = re.search(r"Detected (\d+) scene", event.detail)
            if m:
                scene_count = int(m.group(1))

    job = ActiveJobState(
        file_id=file_id,
        filename=filename,
        relative_path=existing.relative_path if existing else filename,
        session_id=event.session_id,
        status="error" if stage == ProcessingStage.FAILED.value else "processing",
        active_stage=stage,
        active_progress=event.progress,
        active_detail=event.detail,
        stage_progress=stage_progress,
        celery_task_ids=list(existing.celery_task_ids) if existing else [],
        content_type=existing.content_type if existing else "video/mp4",
        youtube_id=existing.youtube_id if existing else None,
        channel_name=existing.channel_name if existing else None,
        source_url=existing.source_url if existing else None,
        scene_count=scene_count,
        scenes_ready=scenes_ready,
        updated_at=event.timestamp,
    )
    _write_active_job(job)


def get_sync_redis() -> redis.Redis:
    """Synchronous Redis client for Celery tasks."""
    return redis.Redis.from_url(settings.redis_url, decode_responses=True)


def publish_progress_event(event: ProcessingProgressEvent) -> None:
    """Persist progress state and publish to Redis Pub/Sub (session + global channels)."""
    try:
        record_job_progress(event)
    except Exception as exc:
        logger.warning("Failed to persist job progress for %s: %s", event.video_id, exc)

    channel = f"session:{event.session_id}:progress"
    global_channel = f"session:{GLOBAL_SESSION_ID}:progress"
    payload = event.model_dump_json()
    try:
        r = get_sync_redis()
        r.publish(channel, payload)
        if channel != global_channel:
            r.publish(global_channel, payload)
    except Exception as exc:
        logger.error(f"Failed to publish progress event to {channel}: {exc}")


async def subscribe_progress_stream(session_id: str) -> AsyncGenerator[dict[str, str], None]:
    """Asynchronous Redis Pub/Sub subscriber yielding SSE payloads."""
    channel = f"session:{session_id}:progress"
    r = aioredis.from_url(settings.redis_url, decode_responses=True)
    pubsub = r.pubsub()

    try:
        await pubsub.subscribe(channel)
        logger.info(f"Client subscribed to progress channel: {channel}")

        # Send initial connection confirmation event
        yield {
            "event": "connected",
            "data": json.dumps({"session_id": session_id, "status": "listening"}),
        }

        async for message in pubsub.listen():
            if message["type"] == "message":
                yield {
                    "event": "progress",
                    "data": message["data"],
                }
    except Exception as exc:
        logger.warning(f"Error or client disconnect in SSE stream for {session_id}: {exc}")
    finally:
        await pubsub.unsubscribe(channel)
        await pubsub.close()
        await r.close()
        logger.info(f"Client unsubscribed and closed stream for: {channel}")

