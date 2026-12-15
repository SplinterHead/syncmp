from datetime import datetime, timezone
from enum import Enum
from pydantic import BaseModel, Field


class UploadedFileInfo(BaseModel):
    file_id: str
    filename: str
    relative_path: str
    channel_name: str | None = None
    source_url: str | None = None
    size_bytes: int
    content_type: str | None = None
    thumbnail_url: str | None = None
    hls_url: str | None = None
    duration_seconds: float | None = None
    audio_extracted: bool = False
    transcript_ready: bool = False
    ocr_ready: bool = False
    scenes_ready: bool = False
    scene_count: int = 0
    offset_seconds: float = 0.0
    sync_status: str = "pending"
    sync_confidence: float = 0.0
    pipeline_status: str | None = None
    active_stage: str | None = None
    active_progress: int | None = None
    active_detail: str | None = None
    stage_progress: dict[str, int] = Field(default_factory=dict)
    missing_files: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class UploadResponse(BaseModel):
    status: str
    message: str
    file: UploadedFileInfo


class UploadedFileListResponse(BaseModel):
    total_files: int
    total_size_bytes: int
    files: list[UploadedFileInfo]


class ProcessingStage(str, Enum):
    QUEUED = "queued"
    DOWNLOAD = "download"
    PROBE = "probe"
    SCENE_DETECT = "scene_detect"
    AUDIO_EXTRACT = "audio_extract"
    STT = "stt"
    OCR = "ocr"
    HLS_TRANSCODE = "hls_transcode"
    SYNC_MANIFEST = "sync_manifest"
    COMPLETED = "completed"
    FAILED = "failed"


class ProcessingProgressEvent(BaseModel):
    session_id: str
    video_id: str
    stage: ProcessingStage
    progress: int = Field(ge=0, le=100)
    detail: str | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ProcessSessionRequest(BaseModel):
    session_id: str
    video_ids: list[str] = Field(default_factory=list)


class ProcessSessionResponse(BaseModel):
    session_id: str
    task_id: str
    status: str
    message: str


class YouTubeIngestRequest(BaseModel):
    url: str
    session_id: str = "default"


class YouTubeIngestResponse(BaseModel):
    status: str
    message: str
    task_id: str
    youtube_id: str
    canonical_url: str
    file: UploadedFileInfo


class InventoryVideoStatus(BaseModel):
    file_id: str
    filename: str
    relative_path: str
    missing_files: list[str] = Field(default_factory=list)


class InventoryScanResponse(BaseModel):
    total_videos: int
    videos_with_missing_files: int
    videos: list[InventoryVideoStatus] = Field(default_factory=list)


class ReingestMissingRequest(BaseModel):
    session_id: str = "default"
    video_ids: list[str] = Field(default_factory=list)
    scope_to_session: bool = False


class ReingestMissingResponse(BaseModel):
    session_id: str
    queued_count: int
    skipped_count: int
    queued_video_ids: list[str] = Field(default_factory=list)
    skipped_video_ids: list[str] = Field(default_factory=list)
    task_id: str = ""


class LibraryFolder(BaseModel):
    id: str
    title: str
    description: str | None = None
    sort_order: int = 0
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class LibrarySession(BaseModel):
    id: str
    title: str
    description: str | None = None
    folder_id: str | None = None
    sort_order: int = 0
    video_ids: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class LibraryState(BaseModel):
    folders: list[LibraryFolder] = Field(default_factory=list)
    sessions: list[LibrarySession] = Field(default_factory=list)


class CreateFolderRequest(BaseModel):
    title: str
    description: str | None = None


class UpdateFolderRequest(BaseModel):
    title: str | None = None
    description: str | None = None
    sort_order: int | None = None


class CreateSessionRequest(BaseModel):
    title: str
    description: str | None = None
    folder_id: str | None = None
    video_ids: list[str] = Field(default_factory=list)


class UpdateSessionRequest(BaseModel):
    title: str | None = None
    description: str | None = None
    folder_id: str | None = None
    clear_folder: bool = False
    sort_order: int | None = None
    video_ids: list[str] | None = None


class AttachVideosRequest(BaseModel):
    video_ids: list[str]


class LibraryFolderSummary(BaseModel):
    id: str
    title: str
    description: str | None = None
    sort_order: int = 0
    session_count: int = 0
    video_count: int = 0
    created_at: datetime
    updated_at: datetime


class LibrarySessionSummary(BaseModel):
    id: str
    title: str
    description: str | None = None
    folder_id: str | None = None
    sort_order: int = 0
    video_ids: list[str] = Field(default_factory=list)
    video_count: int = 0
    synced_count: int = 0
    processing_count: int = 0
    missing_files_count: int = 0
    preview_thumbnails: list[str] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime


class LibraryTreeResponse(BaseModel):
    folders: list[LibraryFolderSummary] = Field(default_factory=list)
    sessions: list[LibrarySessionSummary] = Field(default_factory=list)
    unassigned_videos_count: int = 0


class DeleteLibraryItemResponse(BaseModel):
    status: str
    id: str
    deleted_sessions: int = 0
    deleted_videos: int = 0
