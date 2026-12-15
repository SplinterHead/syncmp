from fastapi import APIRouter, HTTPException, Query, status
from pydantic import BaseModel, Field

from backend.app.services.library import find_session_for_video
from backend.app.services.ocr import OCRExtractionResult
from backend.app.services.scene_detect import SceneDetectionResult, load_scenes_result
from backend.app.services.sync import (
    GlobalTimeline,
    OCRAnchorMatch,
    SyncManifest,
    VideoSyncEntry,
    add_video_to_global_timeline,
    compute_ocr_sync_manifest,
    load_global_timeline,
    load_ocr_result,
    load_sync_manifest,
    rebuild_global_timeline,
)

router = APIRouter(prefix="/api/sync", tags=["sync"])


class VideoOCRInspectionResponse(BaseModel):
    file_id: str
    ocr: OCRExtractionResult
    scenes: SceneDetectionResult | None = None
    sync_entry: VideoSyncEntry | None = None
    anchors: list[OCRAnchorMatch] = Field(default_factory=list)


@router.get("/manifest", response_model=SyncManifest)
async def get_sync_manifest(
    session_id: str | None = Query(default=None, description="Optional library session ID scope"),
) -> SyncManifest:
    """Return latest compiled OCR sync manifest (computing on demand if absent)."""
    manifest = load_sync_manifest(library_session_id=session_id)
    if manifest is not None:
        return manifest
    return compute_ocr_sync_manifest(library_session_id=session_id)


@router.post("/recompute", response_model=SyncManifest)
async def recompute_sync_manifest(
    session_id: str | None = Query(default=None, description="Optional library session ID scope"),
) -> SyncManifest:
    """Recompute cross-video timeline offsets strictly from extracted OCR records."""
    return compute_ocr_sync_manifest(library_session_id=session_id)


@router.get("/timeline", response_model=GlobalTimeline)
async def get_global_timeline(
    file_id: str | None = Query(default=None, description="Optional video file_id filter"),
    session_id: str | None = Query(default=None, description="Optional library session ID scope"),
) -> GlobalTimeline:
    """Return the persisted global OCR timeline of matching text across videos and timestamps."""
    timeline = load_global_timeline(library_session_id=session_id)
    if timeline is None:
        timeline = rebuild_global_timeline(library_session_id=session_id)

    if file_id:
        filtered = [entry for entry in timeline.entries if file_id in entry.video_ids]
        return timeline.model_copy(
            update={
                "total_matching_entries": len(filtered),
                "entries": filtered,
            }
        )
    return timeline


@router.post("/timeline/add/{file_id}", response_model=GlobalTimeline)
async def add_video_timeline_entry(
    file_id: str,
    session_id: str | None = Query(default=None, description="Optional library session ID scope"),
) -> GlobalTimeline:
    """Add or update a single video's OCR records in the global timeline."""
    resolved_session = session_id
    if resolved_session is None:
        owner = find_session_for_video(file_id)
        resolved_session = owner.id if owner else None
    try:
        return add_video_to_global_timeline(file_id, library_session_id=resolved_session)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@router.post("/timeline/rebuild", response_model=GlobalTimeline)
async def rebuild_sync_timeline(
    session_id: str | None = Query(default=None, description="Optional library session ID scope"),
) -> GlobalTimeline:
    """Rebuild the global OCR timeline across all OCR-ready videos in the session."""
    return rebuild_global_timeline(library_session_id=session_id)


@router.get("/scenes/{file_id}", response_model=SceneDetectionResult)
async def get_video_scenes(file_id: str) -> SceneDetectionResult:
    """Return detected editorial scene cuts (scenes.json) for a video."""
    scenes_res = load_scenes_result(file_id)
    if scenes_res is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No scene cuts detected for video '{file_id}'. Run processing first.",
        )
    return scenes_res


@router.get("/ocr/{file_id}", response_model=VideoOCRInspectionResponse)
async def get_video_ocr_records(file_id: str) -> VideoOCRInspectionResponse:
    """Inspect raw OCR chat records, detected scenes, and matched sync anchors for a video."""
    ocr_res = load_ocr_result(file_id)
    if ocr_res is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No OCR records found for video '{file_id}'. Run processing first.",
        )

    owner = find_session_for_video(file_id)
    manifest = load_sync_manifest(library_session_id=owner.id if owner else None)
    sync_entry = None
    anchors: list[OCRAnchorMatch] = []
    if manifest is not None:
        sync_entry = next((v for v in manifest.videos if v.file_id == file_id), None)
        anchors = [
            a
            for a in manifest.anchors
            if a.video_a_id == file_id or a.video_b_id == file_id
        ]

    return VideoOCRInspectionResponse(
        file_id=file_id,
        ocr=ocr_res,
        scenes=load_scenes_result(file_id),
        sync_entry=sync_entry,
        anchors=anchors,
    )

