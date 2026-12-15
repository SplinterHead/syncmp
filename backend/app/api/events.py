from fastapi import APIRouter, Request, status
from sse_starlette.sse import EventSourceResponse

from backend.app.models import ProcessingProgressEvent, ProcessingStage
from backend.app.services.events import publish_progress_event, subscribe_progress_stream

router = APIRouter(prefix="/api/sessions", tags=["sessions", "events"])


@router.get("/{session_id}/events")
async def session_progress_events(
    session_id: str,
    request: Request,
) -> EventSourceResponse:
    """Server-Sent Events endpoint streaming granular video processing progress."""
    generator = subscribe_progress_stream(session_id)
    return EventSourceResponse(generator)


@router.post("/{session_id}/test-event", status_code=status.HTTP_200_OK)
async def emit_test_event(
    session_id: str,
    stage: ProcessingStage = ProcessingStage.OCR,
    progress: int = 50,
    detail: str = "Test OCR progress tick",
) -> dict[str, str]:
    """Development testing endpoint to verify SSE broadcasting across Redis."""
    event = ProcessingProgressEvent(
        session_id=session_id,
        video_id="test_video_1",
        stage=stage,
        progress=progress,
        detail=detail,
    )
    publish_progress_event(event)
    return {"status": "dispatched", "channel": f"session:{session_id}:progress"}

