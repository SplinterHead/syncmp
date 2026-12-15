from fastapi import APIRouter, HTTPException, status

from backend.app.models import ProcessSessionRequest, ProcessSessionResponse
from backend.app.services.events import (
    attach_job_task_ids,
    clear_job_cancelled,
    collect_chain_task_ids,
    register_active_job,
)
from backend.app.services.thumbnail import find_uploaded_file_by_id
from backend.tasks.pipeline import dispatch_sequential_video_pipeline

router = APIRouter(prefix="/api/sessions", tags=["pipeline"])


@router.post("/process", response_model=ProcessSessionResponse, status_code=status.HTTP_202_ACCEPTED)
async def process_session(request: ProcessSessionRequest) -> ProcessSessionResponse:
    if not request.session_id.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="session_id cannot be empty.",
        )

    # If no specific video_ids provided, generate a default video ID
    target_videos = request.video_ids or ["video_default"]

    last_task_id = ""
    for video_id in target_videos:
        clear_job_cancelled(video_id)
        found = find_uploaded_file_by_id(video_id)
        register_active_job(
            file_id=video_id,
            filename=found.name if found else video_id,
            relative_path=found.name if found else video_id,
            session_id=request.session_id,
            stage="queued",
            progress=0,
            detail="Queued for sequential processing pipeline",
        )
        payload = {
            "session_id": request.session_id,
            "video_id": video_id,
        }
        async_result = dispatch_sequential_video_pipeline(payload)
        attach_job_task_ids(video_id, collect_chain_task_ids(async_result))
        last_task_id = async_result.id

    return ProcessSessionResponse(
        session_id=request.session_id,
        task_id=last_task_id,
        status="queued",
        message=f"Dispatched sequential processing pipeline for {len(target_videos)} video(s).",
    )

