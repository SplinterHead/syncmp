from fastapi import APIRouter, HTTPException, Query, status

from backend.app.api.uploads import build_uploaded_file_list
from backend.app.models import (
    AttachVideosRequest,
    CreateFolderRequest,
    CreateSessionRequest,
    DeleteLibraryItemResponse,
    LibraryFolderSummary,
    LibrarySession,
    LibrarySessionSummary,
    LibraryTreeResponse,
    UpdateFolderRequest,
    UpdateSessionRequest,
    UploadedFileInfo,
)
from backend.app.services.cleanup import purge_video_artifacts
from backend.app.services.library import (
    attach_videos_to_session,
    create_folder,
    create_session,
    delete_folder_record,
    delete_session_record,
    detach_video_from_session,
    get_folder,
    get_session,
    load_library,
    update_folder,
    update_session,
)
from backend.app.services.sync import SyncManifest, compute_ocr_sync_manifest, load_sync_manifest
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api/library", tags=["library"])


class LibrarySessionDetailResponse(BaseModel):
    session: LibrarySessionSummary
    folder: LibraryFolderSummary | None = None
    files: list[UploadedFileInfo] = Field(default_factory=list)
    manifest: SyncManifest | None = None


def _summarize_session(
    sess: LibrarySession,
    files_by_id: dict[str, UploadedFileInfo],
    manifest: SyncManifest | None = None,
) -> LibrarySessionSummary:
    synced_count = 0
    processing_count = 0
    missing_count = 0
    previews: list[str] = []

    manifest_by_id = {e.file_id: e for e in manifest.videos} if manifest else {}
    for vid in sess.video_ids:
        f = files_by_id.get(vid)
        entry = manifest_by_id.get(vid)
        if f is not None:
            if f.pipeline_status in {"queued", "processing"}:
                processing_count += 1
            if f.missing_files:
                missing_count += 1
            if len(previews) < 4 and f.thumbnail_url:
                previews.append(f.thumbnail_url)
        status_val = entry.sync_status if entry else (f.sync_status if f else "pending")
        if status_val == "synced":
            synced_count += 1

    return LibrarySessionSummary(
        id=sess.id,
        title=sess.title,
        description=sess.description,
        folder_id=sess.folder_id,
        sort_order=sess.sort_order,
        video_ids=list(sess.video_ids),
        video_count=len(sess.video_ids),
        synced_count=synced_count,
        processing_count=processing_count,
        missing_files_count=missing_count,
        preview_thumbnails=previews,
        created_at=sess.created_at,
        updated_at=sess.updated_at,
    )


def _refresh_affected_sessions(session_ids: set[str]) -> None:
    for sid in session_ids:
        try:
            compute_ocr_sync_manifest(library_session_id=sid)
        except Exception:
            pass


@router.get("", response_model=LibraryTreeResponse)
async def get_library_tree() -> LibraryTreeResponse:
    state = load_library()
    all_uploads = build_uploaded_file_list()
    files_by_id = {f.file_id: f for f in all_uploads.files}

    assigned_ids = {vid for sess in state.sessions for vid in sess.video_ids}
    unassigned_count = sum(1 for f in all_uploads.files if f.file_id not in assigned_ids)

    ordered_sessions = sorted(state.sessions, key=lambda s: (s.sort_order, s.created_at))
    session_summaries = [
        _summarize_session(
            s,
            files_by_id,
            load_sync_manifest(library_session_id=s.id),
        )
        for s in ordered_sessions
    ]

    ordered_folders = sorted(state.folders, key=lambda f: (f.sort_order, f.created_at))
    folder_summaries = []
    for fld in ordered_folders:
        children = [s for s in session_summaries if s.folder_id == fld.id]
        folder_summaries.append(
            LibraryFolderSummary(
                id=fld.id,
                title=fld.title,
                description=fld.description,
                sort_order=fld.sort_order,
                session_count=len(children),
                video_count=sum(s.video_count for s in children),
                created_at=fld.created_at,
                updated_at=fld.updated_at,
            )
        )

    return LibraryTreeResponse(
        folders=folder_summaries,
        sessions=session_summaries,
        unassigned_videos_count=unassigned_count,
    )


@router.post("/folders", response_model=LibraryFolderSummary, status_code=status.HTTP_201_CREATED)
async def create_library_folder(request: CreateFolderRequest) -> LibraryFolderSummary:
    try:
        folder = create_folder(request.title, request.description)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return LibraryFolderSummary(
        id=folder.id,
        title=folder.title,
        description=folder.description,
        sort_order=folder.sort_order,
        created_at=folder.created_at,
        updated_at=folder.updated_at,
    )


@router.patch("/folders/{folder_id}", response_model=LibraryFolderSummary)
async def update_library_folder(
    folder_id: str,
    request: UpdateFolderRequest,
) -> LibraryFolderSummary:
    try:
        folder = update_folder(
            folder_id,
            title=request.title,
            description=request.description,
            sort_order=request.sort_order,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if folder is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Folder not found.")

    state = load_library()
    children = [s for s in state.sessions if s.folder_id == folder.id]
    return LibraryFolderSummary(
        id=folder.id,
        title=folder.title,
        description=folder.description,
        sort_order=folder.sort_order,
        session_count=len(children),
        video_count=sum(len(s.video_ids) for s in children),
        created_at=folder.created_at,
        updated_at=folder.updated_at,
    )


@router.delete("/folders/{folder_id}", response_model=DeleteLibraryItemResponse)
async def delete_library_folder(
    folder_id: str,
    delete_sessions: bool = Query(default=False),
    delete_files: bool = Query(default=False),
) -> DeleteLibraryItemResponse:
    found, deleted_session_ids, video_ids = delete_folder_record(
        folder_id,
        delete_sessions=delete_sessions or delete_files,
    )
    if not found:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Folder not found.")

    deleted_videos = 0
    if delete_files:
        for vid in video_ids:
            existed, _ = purge_video_artifacts(vid, recompute_sync=False)
            if existed:
                deleted_videos += 1

    return DeleteLibraryItemResponse(
        status="deleted",
        id=folder_id,
        deleted_sessions=len(deleted_session_ids),
        deleted_videos=deleted_videos,
    )


@router.post("/sessions", response_model=LibrarySessionSummary, status_code=status.HTTP_201_CREATED)
async def create_library_session(request: CreateSessionRequest) -> LibrarySessionSummary:
    try:
        sess, affected = create_session(
            request.title,
            description=request.description,
            folder_id=request.folder_id,
            video_ids=request.video_ids,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    if sess.video_ids:
        affected.add(sess.id)
    _refresh_affected_sessions(affected)

    files = build_uploaded_file_list(allowed_ids=set(sess.video_ids), library_session_id=sess.id)
    files_by_id = {f.file_id: f for f in files.files}
    return _summarize_session(sess, files_by_id, load_sync_manifest(library_session_id=sess.id))


@router.get("/sessions/{session_id}", response_model=LibrarySessionDetailResponse)
async def get_library_session_detail(session_id: str) -> LibrarySessionDetailResponse:
    sess = get_session(session_id)
    if sess is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found.")

    files_resp = build_uploaded_file_list(
        allowed_ids=set(sess.video_ids),
        library_session_id=sess.id,
    )
    files_by_id = {f.file_id: f for f in files_resp.files}
    manifest = load_sync_manifest(library_session_id=sess.id)
    summary = _summarize_session(sess, files_by_id, manifest)

    folder_summary = None
    if sess.folder_id:
        fld = get_folder(sess.folder_id)
        if fld is not None:
            state = load_library()
            children = [s for s in state.sessions if s.folder_id == fld.id]
            folder_summary = LibraryFolderSummary(
                id=fld.id,
                title=fld.title,
                description=fld.description,
                sort_order=fld.sort_order,
                session_count=len(children),
                video_count=sum(len(s.video_ids) for s in children),
                created_at=fld.created_at,
                updated_at=fld.updated_at,
            )

    return LibrarySessionDetailResponse(
        session=summary,
        folder=folder_summary,
        files=files_resp.files,
        manifest=manifest,
    )


@router.patch("/sessions/{session_id}", response_model=LibrarySessionSummary)
async def update_library_session(
    session_id: str,
    request: UpdateSessionRequest,
) -> LibrarySessionSummary:
    try:
        sess, affected = update_session(
            session_id,
            title=request.title,
            description=request.description,
            folder_id=request.folder_id,
            clear_folder=request.clear_folder,
            sort_order=request.sort_order,
            video_ids=request.video_ids,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    if sess is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found.")

    _refresh_affected_sessions(affected)
    files = build_uploaded_file_list(allowed_ids=set(sess.video_ids), library_session_id=sess.id)
    files_by_id = {f.file_id: f for f in files.files}
    return _summarize_session(sess, files_by_id, load_sync_manifest(library_session_id=sess.id))


@router.post("/sessions/{session_id}/videos", response_model=LibrarySessionSummary)
async def attach_library_videos(
    session_id: str,
    request: AttachVideosRequest,
) -> LibrarySessionSummary:
    sess, affected = attach_videos_to_session(session_id, request.video_ids)
    if sess is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found.")

    _refresh_affected_sessions(affected)
    files = build_uploaded_file_list(allowed_ids=set(sess.video_ids), library_session_id=sess.id)
    files_by_id = {f.file_id: f for f in files.files}
    return _summarize_session(sess, files_by_id, load_sync_manifest(library_session_id=sess.id))


@router.delete("/sessions/{session_id}/videos/{file_id}", response_model=LibrarySessionSummary)
async def detach_library_video(session_id: str, file_id: str) -> LibrarySessionSummary:
    sess = detach_video_from_session(session_id, file_id)
    if sess is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found.")

    _refresh_affected_sessions({session_id})
    files = build_uploaded_file_list(allowed_ids=set(sess.video_ids), library_session_id=sess.id)
    files_by_id = {f.file_id: f for f in files.files}
    return _summarize_session(sess, files_by_id, load_sync_manifest(library_session_id=sess.id))


@router.delete("/sessions/{session_id}", response_model=DeleteLibraryItemResponse)
async def delete_library_session(
    session_id: str,
    delete_files: bool = Query(default=False),
) -> DeleteLibraryItemResponse:
    video_ids = delete_session_record(session_id)
    if video_ids is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found.")

    deleted_videos = 0
    if delete_files:
        for vid in video_ids:
            existed, _ = purge_video_artifacts(vid, recompute_sync=False)
            if existed:
                deleted_videos += 1

    return DeleteLibraryItemResponse(
        status="deleted",
        id=session_id,
        deleted_sessions=1,
        deleted_videos=deleted_videos,
    )
