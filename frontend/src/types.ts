export type UploadStatus = 'queued' | 'uploading' | 'completed' | 'error' | 'cancelled';

export interface UploadItem {
  id: string;
  sessionId?: string;
  file: File;
  relativePath: string;
  progress: number;
  bytesUploaded: number;
  totalBytes: number;
  status: UploadStatus;
  speedBytesPerSec?: number;
  errorMessage?: string;
  abortController?: AbortController;
}

export interface UploadedFileInfo {
  file_id: string;
  filename: string;
  relative_path: string;
  channel_name?: string | null;
  source_url?: string | null;
  size_bytes: number;
  content_type: string | null;
  thumbnail_url?: string;
  hls_url?: string | null;
  duration_seconds?: number | null;
  audio_extracted?: boolean;
  transcript_ready?: boolean;
  ocr_ready?: boolean;
  scenes_ready?: boolean;
  scene_count?: number;
  offset_seconds?: number;
  sync_status?: 'synced' | 'unmatched' | 'pending';
  sync_confidence?: number;
  pipeline_status?: 'queued' | 'processing' | 'ready' | 'error' | null;
  active_stage?: ProcessingStageType | null;
  active_progress?: number | null;
  active_detail?: string | null;
  stage_progress?: Record<string, number>;
  missing_files?: string[];
  created_at: string;
}

export interface UploadedFileListResponse {
  total_files: number;
  total_size_bytes: number;
  files: UploadedFileInfo[];
}

export type ProcessingStageType =
  | 'queued'
  | 'download'
  | 'probe'
  | 'scene_detect'
  | 'audio_extract'
  | 'stt'
  | 'ocr'
  | 'hls_transcode'
  | 'sync_manifest'
  | 'completed'
  | 'failed';

export interface ProcessingProgressEvent {
  session_id: string;
  video_id: string;
  stage: ProcessingStageType;
  progress: number;
  detail: string | null;
  timestamp: string;
}

export interface UnifiedVideo {
  id: string; // client upload id or server file_id
  file_id?: string;
  filename: string;
  relativePath: string;
  channelName?: string | null;
  sourceUrl?: string | null;
  sizeBytes: number;
  thumbnailUrl: string | null;
  hlsUrl?: string | null;
  durationSeconds?: number | null;
  status: 'uploading' | 'queued' | 'processing' | 'ready' | 'error';
  // Progress sub-states
  uploadProgress: number; // 0 - 100
  uploadDetail?: string;
  uploadSpeedBytesPerSec?: number;
  audioProgress: number; // 0 - 100
  audioDetail?: string;
  sttProgress: number; // 0 - 100
  sttDetail?: string;
  ocrProgress: number; // 0 - 100
  ocrDetail?: string;
  sceneProgress?: number; // 0 - 100
  sceneDetail?: string;
  scenesReady?: boolean;
  sceneCount?: number;
  hlsProgress: number; // 0 - 100
  hlsDetail?: string;
  // UI & Playback state
  offsetSeconds?: number;
  syncStatus?: 'synced' | 'unmatched' | 'pending';
  syncConfidence?: number;
  ocrReady?: boolean;
  segments?: SyncedSceneSegment[];
  missingFiles?: string[];
  isAudioIsolated: boolean;
  errorMessage?: string;
}

export interface SceneInterval {
  scene_id: string;
  index: number;
  src_start: number;
  src_end: number;
  duration_seconds: number;
  detection_method: string;
}

export interface SceneDetectionResult {
  video_id: string;
  duration_seconds: number;
  total_scenes: number;
  scenes: SceneInterval[];
}

export interface SyncedSceneSegment {
  scene_id: string;
  index: number;
  src_start: number;
  src_end: number;
  duration_seconds: number;
  global_start: number;
  global_end: number;
  offset_seconds: number;
  sync_status: 'synced' | 'unmatched' | 'estimated';
  confidence: number;
  matched_anchor_count: number;
}

export interface OCRTextEvent {
  timestamp_seconds: number;
  text: string;
  normalized_text: string;
  confidence: number;
  is_anchor_candidate: boolean;
  scene_id?: string | null;
  scene_relative_seconds?: number | null;
}

export interface OCRExtractionResult {
  video_id: string;
  duration_seconds: number;
  frames_sampled: number;
  frames_ocr_processed: number;
  total_events: number;
  events: OCRTextEvent[];
}

export interface OCRAnchorMatch {
  video_a_id: string;
  video_b_id: string;
  scene_a_id?: string | null;
  scene_b_id?: string | null;
  text_a: string;
  text_b: string;
  time_a_seconds: number;
  time_b_seconds: number;
  offset_ab_seconds: number;
  similarity: number;
}

export interface VideoSyncEntry {
  file_id: string;
  filename: string;
  offset_seconds: number;
  duration_seconds: number;
  sync_status: 'synced' | 'unmatched' | 'pending';
  confidence: number;
  ocr_event_count: number;
  matched_anchor_count: number;
  scene_count?: number;
  segments?: SyncedSceneSegment[];
}

export interface AudioProximityInterval {
  global_start: number;
  global_end: number;
  video_ids: string[];
  peak_snr: number;
}

export interface SyncManifest {
  generated_at: string;
  global_duration_seconds: number;
  synced_count: number;
  total_videos: number;
  videos: VideoSyncEntry[];
  anchors: OCRAnchorMatch[];
  proximity_intervals?: AudioProximityInterval[];
}

export interface VideoOCRInspectionResponse {
  file_id: string;
  ocr: OCRExtractionResult;
  scenes?: SceneDetectionResult | null;
  sync_entry: VideoSyncEntry | null;
  anchors: OCRAnchorMatch[];
}

export interface YouTubeIngestResponse {
  status: string;
  message: string;
  task_id: string;
  youtube_id: string;
  canonical_url: string;
  file: UploadedFileInfo;
}

export interface LibraryFolder {
  id: string;
  title: string;
  description?: string | null;
  sort_order: number;
  session_count: number;
  video_count: number;
  created_at: string;
  updated_at: string;
}

export interface LibrarySession {
  id: string;
  title: string;
  description?: string | null;
  folder_id?: string | null;
  sort_order: number;
  video_ids: string[];
  video_count: number;
  synced_count: number;
  processing_count: number;
  missing_files_count: number;
  preview_thumbnails: string[];
  created_at: string;
  updated_at: string;
}

export interface LibraryTreeResponse {
  folders: LibraryFolder[];
  sessions: LibrarySession[];
  unassigned_videos_count: number;
}

export interface LibrarySessionDetailResponse {
  session: LibrarySession;
  folder?: LibraryFolder | null;
  files: UploadedFileInfo[];
  manifest?: SyncManifest | null;
}

export interface DeleteLibraryItemResponse {
  status: string;
  id: string;
  deleted_sessions: number;
  deleted_videos: number;
}

export interface GPUDeviceInfo {
  index: number;
  uuid?: string | null;
  name: string;
  vendor: 'nvidia' | 'apple' | 'unknown';
  vram_total_mb: number;
  vram_free_mb: number;
  compute_capability?: string | null;
  supported_whisper_compute_types: string[];
  recommended_whisper_compute_type: 'float16' | 'int8' | 'int8_float32' | 'float32';
  nvenc_supported: boolean;
}

export interface HardwareInventory {
  probed_at: string;
  host_source: 'worker' | 'local';
  cuda_available: boolean;
  onnx_cuda_available: boolean;
  videotoolbox_available: boolean;
  gpus: GPUDeviceInfo[];
  default_gpu_index: number | null;
  available_encoders: string[];
}

export interface STTExecutionPlan {
  device: 'cuda' | 'cpu';
  device_index: number;
  compute_type: 'float16' | 'int8' | 'int8_float32' | 'float32';
  model_size: string;
  estimated_vram_mb: number;
  reason: string;
  vram_warning?: string | null;
}

export interface RuntimePipelineSettings {
  gpu_enabled: boolean;
  gpu_device_index: number | null;
  stt_model_size: string;
  stt_beam_size: number;
  stt_language: string | null;
  pipeline_skip_stt: boolean;
  ocr_engine: 'auto' | 'rapidocr' | 'easyocr';
  ocr_sample_fps: number;
  ocr_upscale_factor: number | string;
  ocr_dynamic_region_snap: boolean;
  ocr_color_gate_enabled: boolean;
  ocr_multiline_merge: boolean;
  ocr_cooldown_seconds: number;
  scene_detector: 'auto' | 'transnetv2' | 'adaptive';
  scene_transnet_threshold: number;
  scene_adaptive_threshold: number;
  scene_min_length_seconds: number;
  scene_frame_skip: number;
  scene_downscale_factor: number;
  hls_video_encoder: 'auto' | 'h264_nvenc' | 'h264_videotoolbox' | 'libx264' | 'copy';
  hls_max_height: number;
  hls_segment_seconds: number;
  hls_segment_type: 'fmp4' | 'mpegts';
  hls_cleanup_wav_after_pipeline: boolean;
  youtube_download_max_height: number;
}

export interface SettingsResponse {
  values: RuntimePipelineSettings;
  defaults: RuntimePipelineSettings;
  hardware: HardwareInventory;
  resolved_stt: STTExecutionPlan;
}
