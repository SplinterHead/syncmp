import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Video, ChevronRight, Folder, Library, GalleryVerticalEnd, Settings } from 'lucide-react';
import { DropZone } from './components/DropZone';
import { VideoGrid } from './components/VideoGrid';
import { MasterControls } from './components/MasterControls';
import { SceneTimelineBar } from './components/SceneTimelineBar';
import { YouTubeUrlForm } from './components/YouTubeUrlForm';
import { OcrInspectorDialog } from './components/OcrInspectorDialog';
import { DeleteVideoDialog } from './components/DeleteVideoDialog';
import { LibraryHome } from './components/LibraryHome';
import { SettingsPage } from './components/SettingsPage';
import {
  AttachVideosDialog,
  DeleteLibraryItemDialog,
  DeleteLibraryTarget,
  LibraryFormDialog,
  LibraryFormTarget,
} from './components/LibraryDialogs';
import { ScannedFile, getFilesFromDataTransfer, getFilesFromInput } from './utils/fileTree';
import { generateClientThumbnail } from './utils/thumbnailPreview';
import {
  AudioProximityInterval,
  UploadItem,
  UploadedFileListResponse,
  UnifiedVideo,
  ProcessingProgressEvent,
  YouTubeIngestResponse,
  SyncManifest,
  LibraryFolder,
  LibrarySession,
  LibraryTreeResponse,
} from './types';
import { uploadFileWithProgress } from './utils/uploader';

const MAX_CONCURRENT_UPLOADS = 2;

type AppRoute =
  | { view: 'library' }
  | { view: 'folder'; folderId: string }
  | { view: 'session'; sessionId: string }
  | { view: 'settings' };

function parseHashRoute(): AppRoute {
  const hash = window.location.hash.replace(/^#/, '');
  const parts = hash.split('/').filter(Boolean);
  if (parts[0] === 'settings') {
    return { view: 'settings' };
  }
  if (parts[0] === 'sessions' && parts[1]) {
    return { view: 'session', sessionId: decodeURIComponent(parts[1]) };
  }
  if (parts[0] === 'folders' && parts[1]) {
    return { view: 'folder', folderId: decodeURIComponent(parts[1]) };
  }
  return { view: 'library' };
}

function isVideoReadyForPlayback(v: {
  hlsUrl?: string | null;
  hlsProgress: number;
  ocrReady?: boolean;
  ocrProgress: number;
  scenesReady?: boolean;
  sceneProgress?: number;
}): boolean {
  return (
    Boolean(v.hlsUrl) &&
    v.hlsProgress === 100 &&
    (Boolean(v.ocrReady) || v.ocrProgress === 100) &&
    (Boolean(v.scenesReady) || v.sceneProgress === 100)
  );
}

function isVideoActiveAtMasterTime(video: UnifiedVideo, masterTime: number): boolean {
  const segs = (video.segments || []).filter(
    (s) => s.sync_status === 'synced' || s.sync_status === 'estimated'
  );
  if (segs.length > 0) {
    const sorted = segs.slice().sort((a, b) => a.global_start - b.global_start);
    const lastIdx = sorted.length - 1;
    return sorted.some(
      (s, idx) =>
        masterTime >= s.global_start &&
        (idx === lastIdx ? masterTime <= s.global_end : masterTime < s.global_end)
    );
  }
  const local = masterTime - (video.offsetSeconds || 0);
  if (local < 0) return false;
  if (typeof video.durationSeconds === 'number' && video.durationSeconds > 0) {
    return local <= video.durationSeconds;
  }
  return true;
}

export function App() {
  const [route, setRoute] = useState<AppRoute>(() => parseHashRoute());
  const activeSessionId = route.view === 'session' ? route.sessionId : null;
  const sessionId = activeSessionId || 'default';

  const [folders, setFolders] = useState<LibraryFolder[]>([]);
  const [sessions, setSessions] = useState<LibrarySession[]>([]);
  const [unassignedVideosCount, setUnassignedVideosCount] = useState(0);
  const [libraryLoading, setLibraryLoading] = useState(true);
  const [libraryFormTarget, setLibraryFormTarget] = useState<LibraryFormTarget | null>(null);
  const [pendingSessionFolderId, setPendingSessionFolderId] = useState<string | null>(null);
  const [deleteLibraryTarget, setDeleteLibraryTarget] = useState<DeleteLibraryTarget | null>(null);
  const [showAttachVideos, setShowAttachVideos] = useState(false);

  const [videos, setVideos] = useState<UnifiedVideo[]>([]);
  const [uploadQueue, setUploadQueue] = useState<UploadItem[]>([]);
  const [proximityIntervals, setProximityIntervals] = useState<AudioProximityInterval[]>([]);
  const [autoSoloEnabled, setAutoSoloEnabled] = useState(false);

  // Master timeline playback state
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [seekVersion, setSeekVersion] = useState(0);
  const [inspectedVideo, setInspectedVideo] = useState<{ id: string; title: string } | null>(null);
  const [videoToDelete, setVideoToDelete] = useState<UnifiedVideo | null>(null);

  const masterDuration = useMemo(() => {
    return videos.reduce((acc, v) => {
      const segs = (v.segments || []).filter(
        (s) => s.sync_status === 'synced' || s.sync_status === 'estimated'
      );
      if (segs.length > 0) {
        const segMax = segs.reduce((m, s) => Math.max(m, s.global_end), 0);
        return Math.max(acc, segMax);
      }
      const fallbackSegMax = (v.segments || []).reduce((m, s) => Math.max(m, s.global_end), 0);
      const mediaMax = (v.offsetSeconds || 0) + (v.durationSeconds || 0);
      return Math.max(acc, fallbackSegMax, mediaMax);
    }, 0);
  }, [videos]);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const folderInputRef = useRef<HTMLInputElement>(null);
  const abortControllersRef = useRef<Map<string, () => void>>(new Map());
  const lastNonSettingsHashRef = useRef<string>(
    parseHashRoute().view === 'settings' ? '#/' : window.location.hash || '#/'
  );

  const navigateTo = useCallback((hashPath: string) => {
    const nextRoute = (() => {
      const cleaned = hashPath.replace(/^#/, '');
      const parts = cleaned.split('/').filter(Boolean);
      return parts[0] === 'settings' ? 'settings' : 'other';
    })();
    if (nextRoute !== 'settings') {
      lastNonSettingsHashRef.current = hashPath || '#/';
    }
    window.location.hash = hashPath;
    setRoute(parseHashRoute());
  }, []);

  useEffect(() => {
    const onHashChange = () => {
      setIsPlaying(false);
      setCurrentTime(0);
      const parsed = parseHashRoute();
      if (parsed.view !== 'settings') {
        lastNonSettingsHashRef.current = window.location.hash || '#/';
      }
      setRoute(parsed);
    };
    window.addEventListener('hashchange', onHashChange);
    return () => window.removeEventListener('hashchange', onHashChange);
  }, []);

  const fetchLibrary = useCallback(async () => {
    try {
      const res = await fetch('/api/library');
      if (res.ok) {
        const data: LibraryTreeResponse = await res.json();
        setFolders(data.folders);
        setSessions(data.sessions);
        setUnassignedVideosCount(data.unassigned_videos_count);
      }
    } catch (err) {
      console.error('Failed to fetch library tree', err);
    } finally {
      setLibraryLoading(false);
    }
  }, []);

  // Redirect invalid/stale session routes back to Library instead of allowing non-session uploads.
  useEffect(() => {
    if (libraryLoading) return;
    if (route.view === 'session' && !sessions.some((s) => s.id === route.sessionId)) {
      navigateTo('#/');
    }
  }, [libraryLoading, route, sessions, navigateTo]);

  // Step 2: Once a new Folder dialog closes after creation, immediately prompt to create its first Session.
  useEffect(() => {
    if (pendingSessionFolderId && !libraryFormTarget) {
      const targetFolderId = pendingSessionFolderId;
      setPendingSessionFolderId(null);
      setLibraryFormTarget({ kind: 'session', mode: 'create', defaultFolderId: targetFolderId });
    }
  }, [pendingSessionFolderId, libraryFormTarget]);

  // 1. Fetch existing uploads for active session
  const fetchUploads = useCallback(async () => {
    if (!activeSessionId) {
      setVideos([]);
      return;
    }
    try {
      const res = await fetch(`/api/uploads?session_id=${encodeURIComponent(activeSessionId)}`);
      if (res.ok) {
        const data: UploadedFileListResponse = await res.json();
        setVideos((prev) => {
          const existingMap = new Map(prev.map((v) => [v.file_id || v.id, v]));
          const merged: UnifiedVideo[] = data.files.map((f) => {
            const existing = existingMap.get(f.file_id);
            const isDownloading =
              f.pipeline_status === 'processing' && f.active_stage === 'download';
            const isActiveJob =
              f.pipeline_status === 'processing' || f.pipeline_status === 'queued';
            const persistedStage = f.stage_progress || {};
            const isScenesDone =
              Boolean(f.scenes_ready) ||
              (!isActiveJob && existing?.sceneProgress === 100) ||
              persistedStage.scene_detect === 100;
            const isOcrDone =
              Boolean(f.ocr_ready) ||
              (!isActiveJob && existing?.ocrProgress === 100) ||
              persistedStage.ocr === 100;
            const isHlsDone =
              Boolean(f.hls_url) ||
              (!isActiveJob && existing?.hlsProgress === 100) ||
              persistedStage.hls_transcode === 100;
            const isAudioDone =
              f.audio_extracted ||
              isScenesDone ||
              isOcrDone ||
              isHlsDone ||
              existing?.audioProgress === 100 ||
              persistedStage.audio_extract === 100;
            const isTranscriptDone =
              f.transcript_ready ||
              isScenesDone ||
              isOcrDone ||
              isHlsDone ||
              existing?.sttProgress === 100 ||
              persistedStage.stt === 100;

            const isComplete =
              Boolean(f.hls_url) && isScenesDone && isOcrDone && isHlsDone;

            const resolvedStatus: UnifiedVideo['status'] =
              f.pipeline_status === 'error'
                ? 'error'
                : isComplete
                ? 'ready'
                : f.pipeline_status === 'processing' || f.pipeline_status === 'queued'
                ? 'processing'
                : f.hls_url || isHlsDone
                ? 'ready'
                : existing?.status === 'processing'
                ? 'processing'
                : existing?.status || 'ready';

            const resolvedUploadProgress = isDownloading
              ? persistedStage.download ?? f.active_progress ?? existing?.uploadProgress ?? 0
              : f.size_bytes > 0 || f.hls_url
              ? 100
              : persistedStage.download ?? existing?.uploadProgress ?? 0;

            return {
              id: f.file_id,
              file_id: f.file_id,
              filename: f.filename,
              relativePath: f.relative_path,
              channelName: f.channel_name ?? existing?.channelName ?? null,
              sourceUrl: f.source_url ?? existing?.sourceUrl ?? null,
              sizeBytes: f.size_bytes,
              thumbnailUrl:
                existing?.thumbnailUrl ||
                f.thumbnail_url ||
                (f.size_bytes > 0 ? `/api/uploads/${f.file_id}/thumbnail` : null),
              hlsUrl: existing?.hlsUrl || f.hls_url || null,
              durationSeconds: f.duration_seconds ?? existing?.durationSeconds ?? null,
              offsetSeconds: f.offset_seconds ?? existing?.offsetSeconds ?? 0,
              syncStatus: f.sync_status ?? existing?.syncStatus ?? 'pending',
              syncConfidence: f.sync_confidence ?? existing?.syncConfidence ?? 0,
              ocrReady: isOcrDone,
              scenesReady: isScenesDone,
              sceneCount:
                typeof f.scene_count === 'number' && f.scene_count > 0
                  ? f.scene_count
                  : typeof existing?.sceneCount === 'number' && existing.sceneCount > 0
                  ? existing.sceneCount
                  : 0,
              segments: existing?.segments,
              status: resolvedStatus,
              errorMessage:
                f.pipeline_status === 'error' ? f.active_detail || existing?.errorMessage : existing?.errorMessage,
              uploadProgress: resolvedUploadProgress,
              uploadDetail:
                f.active_stage === 'download'
                  ? f.active_detail || existing?.uploadDetail
                  : existing?.uploadDetail,
              audioProgress: isAudioDone
                ? 100
                : persistedStage.audio_extract ?? existing?.audioProgress ?? 0,
              audioDetail:
                f.active_stage === 'audio_extract' ? f.active_detail || existing?.audioDetail : existing?.audioDetail,
              sttProgress: isTranscriptDone
                ? 100
                : persistedStage.stt ?? existing?.sttProgress ?? 0,
              sttDetail:
                f.active_stage === 'stt' ? f.active_detail || existing?.sttDetail : existing?.sttDetail,
              sceneProgress: isScenesDone
                ? 100
                : persistedStage.scene_detect ?? existing?.sceneProgress ?? 0,
              sceneDetail:
                f.active_stage === 'scene_detect' ? f.active_detail || existing?.sceneDetail : existing?.sceneDetail,
              ocrProgress: isOcrDone
                ? 100
                : persistedStage.ocr ?? existing?.ocrProgress ?? 0,
              ocrDetail:
                f.active_stage === 'ocr' ? f.active_detail || existing?.ocrDetail : existing?.ocrDetail,
              hlsProgress: f.hls_url || isHlsDone
                ? 100
                : persistedStage.hls_transcode ?? existing?.hlsProgress ?? 0,
              hlsDetail:
                f.active_stage === 'hls_transcode' ? f.active_detail || existing?.hlsDetail : existing?.hlsDetail,
              missingFiles: resolvedStatus === 'processing' ? [] : f.missing_files ?? [],
              isAudioIsolated: existing?.isAudioIsolated || false,
            };
          });

          // Preserve any in-flight uploads belonging to this session that are not yet on backend
          const inFlight = prev.filter(
            (p) =>
              (!p.file_id || !data.files.some((f) => f.file_id === p.file_id)) &&
              (p.status === 'uploading' || p.status === 'queued')
          );

          return [...merged, ...inFlight];
        });
      }
    } catch (err) {
      console.error('Failed to fetch existing uploads', err);
    }
  }, [activeSessionId]);

  const applySyncManifest = useCallback((manifest: SyncManifest) => {
    setProximityIntervals(manifest.proximity_intervals ?? []);
    const byId = new Map(manifest.videos.map((entry) => [entry.file_id, entry]));
    setVideos((prev) =>
      prev.map((v) => {
        const key = v.file_id || v.id;
        const entry = byId.get(key);
        if (!entry) return v;
        return {
          ...v,
          offsetSeconds: entry.offset_seconds,
          syncStatus: entry.sync_status,
          syncConfidence: entry.confidence,
          durationSeconds: entry.duration_seconds > 0 ? entry.duration_seconds : v.durationSeconds,
          ocrReady: entry.ocr_event_count > 0 || v.ocrReady,
          sceneCount:
            typeof entry.scene_count === 'number' && entry.scene_count > 0
              ? entry.scene_count
              : entry.segments && entry.segments.length > 0
              ? entry.segments.length
              : typeof v.sceneCount === 'number' && v.sceneCount > 0
              ? v.sceneCount
              : 0,
          scenesReady: (entry.segments?.length ?? 0) > 0 || v.scenesReady,
          segments: entry.segments ?? v.segments,
        };
      })
    );
  }, []);

  const fetchSyncManifest = useCallback(async () => {
    if (!activeSessionId) return;
    try {
      const res = await fetch(`/api/sync/manifest?session_id=${encodeURIComponent(activeSessionId)}`);
      if (res.ok) {
        const manifest: SyncManifest = await res.json();
        applySyncManifest(manifest);
      }
    } catch (err) {
      console.error('Failed to fetch sync manifest', err);
    }
  }, [activeSessionId, applySyncManifest]);

  useEffect(() => {
    void fetchLibrary();
  }, [fetchLibrary]);

  useEffect(() => {
    setVideos([]);
    setProximityIntervals([]);
    setIsPlaying(false);
    setCurrentTime(0);
    currentTimeRef.current = 0;
    if (activeSessionId) {
      fetchUploads().then(fetchSyncManifest);
    }
  }, [activeSessionId, fetchUploads, fetchSyncManifest]);

  // 2. Setup Server-Sent Events (SSE) listener for progress updates
  useEffect(() => {
    let eventSource: EventSource | null = null;
    let reconnectTimeout: number | undefined;

    function connectSSE() {
      eventSource = new EventSource('/api/sessions/global/events');

      const handleProgressEvent = (raw: string) => {
        try {
          const event: ProcessingProgressEvent = JSON.parse(raw);
          if (
            (event.stage === 'sync_manifest' && event.progress === 100) ||
            event.stage === 'completed'
          ) {
            void fetchSyncManifest();
            void fetchLibrary();
          }

          let shouldRefreshUploads = false;
          setVideos((currentVideos) => {
            const hasMatch = currentVideos.some(
              (video) =>
                video.file_id === event.video_id ||
                video.id === event.video_id ||
                video.filename === event.video_id ||
                video.relativePath.endsWith(event.video_id)
            );
            if (!hasMatch && event.session_id === activeSessionId && event.video_id && event.video_id !== 'unknown') {
              shouldRefreshUploads = true;
              return currentVideos;
            }
            return currentVideos.map((video) => {
              const matches =
                video.file_id === event.video_id ||
                video.id === event.video_id ||
                video.filename === event.video_id ||
                video.relativePath.endsWith(event.video_id);

              if (!matches) return video;

              const next = { ...video };
              if (event.stage === 'download') {
                next.uploadProgress = event.progress;
                next.uploadDetail = event.detail || undefined;
                next.status = 'processing';
                const metaChannelMatch = event.detail?.match(/^Downloading '(.+)' \((.+) on YouTube\)$/);
                if (metaChannelMatch) {
                  next.filename = `${metaChannelMatch[1]}.mp4`;
                  next.channelName = metaChannelMatch[2];
                } else {
                  const metaTitleMatch = event.detail?.match(/^Downloading '(.+)'$/);
                  if (metaTitleMatch?.[1]) {
                    next.filename = `${metaTitleMatch[1]}.mp4`;
                  }
                }
                if (event.progress === 100) {
                  const resolvedId = video.file_id || video.id;
                  next.thumbnailUrl = `/api/uploads/${resolvedId}/thumbnail?t=${Date.now()}`;
                  const titleMatch = event.detail?.match(/^Downloaded '(.+)'$/);
                  if (titleMatch?.[1]) {
                    next.filename = `${titleMatch[1]}.mp4`;
                  }
                  shouldRefreshUploads = true;
                } else if (!video.channelName && event.detail?.startsWith("Downloading '")) {
                  shouldRefreshUploads = true;
                }
              } else if (event.stage === 'audio_extract') {
                next.audioProgress = event.progress;
                next.audioDetail = event.detail || undefined;
                next.status = 'processing';
              } else if (event.stage === 'stt') {
                next.sttProgress = event.progress;
                next.sttDetail = event.detail || undefined;
                next.status = 'processing';
              } else if (event.stage === 'scene_detect') {
                next.sceneProgress = event.progress;
                next.sceneDetail = event.detail || undefined;
                next.status = 'processing';
                const match = event.detail?.match(/Detected (\d+) scene/);
                if (match) {
                  next.sceneCount = parseInt(match[1], 10);
                }
                if (event.progress === 100) {
                  next.scenesReady = true;
                  shouldRefreshUploads = true;
                }
                if (isVideoReadyForPlayback(next)) {
                  next.missingFiles = [];
                  next.status = 'ready';
                }
              } else if (event.stage === 'ocr') {
                next.ocrProgress = event.progress;
                next.ocrDetail = event.detail || undefined;
                next.status = 'processing';
                if (event.progress === 100) {
                  next.ocrReady = true;
                }
                if (isVideoReadyForPlayback(next)) {
                  next.missingFiles = [];
                  next.status = 'ready';
                }
              } else if (event.stage === 'hls_transcode') {
                next.hlsProgress = event.progress;
                next.hlsDetail = event.detail || undefined;
                next.status = 'processing';
                if (event.progress === 100) {
                  const resolvedId = video.file_id || video.id;
                  next.hlsUrl = next.hlsUrl || `/api/hls/${resolvedId}/playlist.m3u8`;
                }
                if (isVideoReadyForPlayback(next)) {
                  next.missingFiles = [];
                  next.status = 'ready';
                }
              } else if (event.stage === 'completed') {
                const resolvedId = video.file_id || video.id;
                next.audioProgress = 100;
                next.sttProgress = 100;
                next.sceneProgress = 100;
                next.scenesReady = true;
                next.ocrProgress = 100;
                next.ocrReady = true;
                next.hlsProgress = 100;
                next.hlsUrl = next.hlsUrl || `/api/hls/${resolvedId}/playlist.m3u8`;
                next.missingFiles = [];
                next.status = 'ready';
              } else if (event.stage === 'failed') {
                next.status = 'error';
                next.errorMessage = event.detail || 'Processing failed';
              }
              return next;
            });
          });
          if (shouldRefreshUploads) {
            void fetchUploads();
          }
        } catch {
          // Ignore ping or non-json message
        }
      };

      eventSource.addEventListener('progress', (e: MessageEvent) => {
        handleProgressEvent(e.data);
      });

      eventSource.addEventListener('message', (e: MessageEvent) => {
        handleProgressEvent(e.data);
      });

      eventSource.onmessage = (e: MessageEvent) => {
        handleProgressEvent(e.data);
      };

      eventSource.onerror = () => {
        eventSource?.close();
        // Exponential reconnect
        reconnectTimeout = window.setTimeout(connectSSE, 3000);
      };
    }

    connectSSE();

    return () => {
      if (reconnectTimeout) clearTimeout(reconnectTimeout);
      eventSource?.close();
    };
  }, [sessionId]);

  // 3. Selection / Ingestion of files (always scoped to an active Session)
  const handleFilesSelected = (scannedFiles: ScannedFile[]) => {
    if (scannedFiles.length === 0 || !activeSessionId) return;

    const newUploadItems: UploadItem[] = [];
    const newVideoCards: UnifiedVideo[] = [];

    scannedFiles.forEach((scanned) => {
      const uploadId = `up-${Date.now()}-${Math.random().toString(36).substring(2, 8)}`;

      newUploadItems.push({
        id: uploadId,
        sessionId: activeSessionId,
        file: scanned.file,
        relativePath: scanned.relativePath,
        progress: 0,
        bytesUploaded: 0,
        totalBytes: scanned.file.size,
        status: 'queued',
      });

      newVideoCards.push({
        id: uploadId,
        filename: scanned.file.name,
        relativePath: scanned.relativePath,
        sizeBytes: scanned.file.size,
        thumbnailUrl: null,
        status: 'queued',
        uploadProgress: 0,
        audioProgress: 0,
        sttProgress: 0,
        ocrProgress: 0,
        hlsProgress: 0,
        isAudioIsolated: false,
      });

      // Eagerly generate client-side thumbnail preview while uploading
      generateClientThumbnail(scanned.file).then((preview) => {
        if (preview) {
          setVideos((current) =>
            current.map((v) =>
              v.id === uploadId && !v.thumbnailUrl ? { ...v, thumbnailUrl: preview } : v
            )
          );
        }
      });
    });

    setUploadQueue((prev) => [...prev, ...newUploadItems]);
    setVideos((prev) => [...prev, ...newVideoCards]);
  };

  // 4. Upload Queue Orchestrator
  useEffect(() => {
    const activeCount = uploadQueue.filter((item) => item.status === 'uploading').length;
    if (activeCount >= MAX_CONCURRENT_UPLOADS) return;

    const nextItem = uploadQueue.find((item) => item.status === 'queued');
    if (!nextItem) return;

    // Transition item in queue and in videos state
    setUploadQueue((prev) =>
      prev.map((item) => (item.id === nextItem.id ? { ...item, status: 'uploading' } : item))
    );
    setVideos((prev) =>
      prev.map((v) => (v.id === nextItem.id ? { ...v, status: 'uploading' } : v))
    );

    const abortFn = uploadFileWithProgress(
      nextItem,
      (update) => {
        setVideos((prev) =>
          prev.map((v) =>
            v.id === nextItem.id
              ? {
                  ...v,
                  uploadProgress: update.progress,
                  uploadSpeedBytesPerSec: update.speedBytesPerSec,
                }
              : v
          )
        );
      },
      (resData) => {
        abortControllersRef.current.delete(nextItem.id);
        const fileId = resData?.file?.file_id;
        const thumbUrl = resData?.file?.thumbnail_url || (fileId ? `/api/uploads/${fileId}/thumbnail` : null);
        const durationSec = resData?.file?.duration_seconds ?? null;
        const hlsUrl = resData?.file?.hls_url ?? null;

        setUploadQueue((prev) => prev.filter((item) => item.id !== nextItem.id));
        setVideos((prev) =>
          prev.map((v) =>
            v.id === nextItem.id
              ? {
                  ...v,
                  file_id: fileId,
                  thumbnailUrl: thumbUrl || v.thumbnailUrl,
                  hlsUrl: hlsUrl || v.hlsUrl,
                  durationSeconds: durationSec ?? v.durationSeconds,
                  status: 'processing',
                  uploadProgress: 100,
                  uploadSpeedBytesPerSec: undefined,
                }
              : v
          )
        );

        // Automatically dispatch sequential GPU processing pipeline upon upload completion
        if (fileId) {
          handleTriggerPipeline([fileId], nextItem.sessionId);
          void fetchLibrary();
        }
      },
      (errorMsg) => {
        abortControllersRef.current.delete(nextItem.id);
        setUploadQueue((prev) => prev.filter((item) => item.id !== nextItem.id));
        setVideos((prev) =>
          prev.map((v) =>
            v.id === nextItem.id
              ? { ...v, status: 'error', errorMessage: errorMsg }
              : v
          )
        );
      }
    );

    abortControllersRef.current.set(nextItem.id, abortFn);
  }, [uploadQueue]);

  // 5. Trigger GPU Processing Pipeline for selected videos
  const handleTriggerPipeline = async (videoIds: string[], targetSessionId?: string) => {
    if (videoIds.length === 0) return;

    // Transition targeted videos to processing
    setVideos((prev) =>
      prev.map((v) =>
        videoIds.includes(v.file_id || v.id)
          ? {
              ...v,
              status: 'processing',
              audioProgress: v.audioProgress === 100 ? 100 : 5,
            }
          : v
      )
    );

    try {
      await fetch('/api/sessions/process', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: targetSessionId || sessionId,
          video_ids: videoIds,
        }),
      });
    } catch (err) {
      console.error('Failed to dispatch processing pipeline', err);
    }
  };

  // 5b. Re-ingest only videos missing derived artifacts (skips existing files)
  const handleReingestMissing = useCallback(async () => {
    try {
      const res = await fetch('/api/uploads/reingest-missing', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: sessionId, scope_to_session: true }),
      });
      if (!res.ok) {
        throw new Error(`Failed to queue missing artifact re-ingestion (${res.status}).`);
      }
      const result: { queued_video_ids?: string[] } = await res.json();
      const queuedIds = new Set(result.queued_video_ids || []);
      if (queuedIds.size > 0) {
        setVideos((prev) =>
          prev.map((v) => {
            const vid = v.file_id || v.id;
            if (!queuedIds.has(vid)) return v;
            const missing = new Set(v.missingFiles || []);
            return {
              ...v,
              status: 'processing',
              errorMessage: undefined,
              scenesReady: missing.has('scenes') ? false : v.scenesReady,
              ocrReady: missing.has('ocr') ? false : v.ocrReady,
              sceneProgress: missing.has('scenes') ? 0 : v.sceneProgress ?? 100,
              ocrProgress: missing.has('ocr') ? 0 : v.ocrProgress,
              hlsProgress: missing.has('hls') ? 0 : v.hlsProgress,
            };
          })
        );
      }
      await fetchUploads();
    } catch (err) {
      console.error('Failed to re-ingest missing artifacts', err);
    }
  }, [fetchUploads, sessionId]);

  // 5c. Ingest a single YouTube video URL via backend yt-dlp pipeline
  const handleIngestYoutubeUrl = async (url: string) => {
    if (!activeSessionId) {
      throw new Error('Create a Folder and Session before importing videos.');
    }
    const res = await fetch('/api/uploads/youtube', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        url,
        session_id: activeSessionId,
      }),
    });

    const data = await res.json().catch(() => null);
    if (!res.ok) {
      throw new Error(data?.detail || `YouTube ingestion failed (${res.status}).`);
    }

    const payload = data as YouTubeIngestResponse;
    const f = payload.file;

    setVideos((prev) => {
      const existingIdx = prev.findIndex(
        (v) => v.file_id === f.file_id || v.id === f.file_id
      );
      const card: UnifiedVideo = {
        id: f.file_id,
        file_id: f.file_id,
        filename: f.filename,
        relativePath: f.relative_path,
        channelName: f.channel_name ?? null,
        sourceUrl: f.source_url ?? payload.canonical_url,
        sizeBytes: f.size_bytes,
        thumbnailUrl: f.size_bytes > 0 ? f.thumbnail_url || `/api/uploads/${f.file_id}/thumbnail` : null,
        hlsUrl: f.hls_url || null,
        durationSeconds: f.duration_seconds ?? null,
        status: 'processing',
        uploadProgress: f.size_bytes > 0 ? 100 : 2,
        uploadDetail: f.size_bytes > 0 ? undefined : `Queued YouTube (${payload.youtube_id})`,
        audioProgress: f.audio_extracted ? 100 : 0,
        sttProgress: f.transcript_ready ? 100 : 0,
        sceneProgress: f.scenes_ready ? 100 : 0,
        scenesReady: f.scenes_ready ?? false,
        sceneCount: f.scene_count ?? 0,
        ocrProgress: 0,
        hlsProgress: f.hls_url ? 100 : 0,
        isAudioIsolated: false,
      };

      if (existingIdx >= 0) {
        return prev.map((v, idx) => (idx === existingIdx ? { ...v, ...card } : v));
      }
      return [...prev, card];
    });
    void fetchLibrary();
  };

  // 6. Audio Isolation handlers
  const handleToggleAudio = (id: string) => {
    setVideos((prev) =>
      prev.map((v) => (v.id === id ? { ...v, isAudioIsolated: !v.isAudioIsolated } : v))
    );
  };

  const handleIsolateAudioGroup = (ids: string[]) => {
    const idSet = new Set(ids);
    setVideos((prev) =>
      prev.map((v) => ({
        ...v,
        isAudioIsolated: idSet.has(v.id),
      }))
    );
  };

  const handleMuteAllAudio = () => {
    setVideos((prev) =>
      prev.map((v) => ({
        ...v,
        isAudioIsolated: false,
      }))
    );
  };

  const handleConfirmDeleteVideo = useCallback(
    async (video: UnifiedVideo) => {
      setVideoToDelete(null);

      // Abort any in-flight client upload for this card
      const abortUpload = abortControllersRef.current.get(video.id);
      if (abortUpload) {
        abortUpload();
        abortControllersRef.current.delete(video.id);
      }

      setUploadQueue((prev) =>
        prev.filter((item) => item.id !== video.id && item.relativePath !== video.relativePath)
      );

      setVideos((prev) =>
        prev.filter((v) => v.id !== video.id && (!video.file_id || v.file_id !== video.file_id))
      );

      const targetFileId = video.file_id || (video.status !== 'uploading' && video.status !== 'queued' ? video.id : undefined);
      setInspectedVideo((curr) =>
        curr && (curr.id === video.id || (targetFileId && curr.id === targetFileId)) ? null : curr
      );

      if (!targetFileId) {
        return;
      }

      try {
        const res = await fetch(`/api/uploads/${encodeURIComponent(targetFileId)}`, {
          method: 'DELETE',
        });
        if (!res.ok && res.status !== 404) {
          throw new Error(`Failed to delete video (${res.status}).`);
        }
        await fetchSyncManifest();
        void fetchLibrary();
      } catch (err) {
        console.error('Failed to delete video:', err);
        await fetchUploads();
        await fetchSyncManifest();
        void fetchLibrary();
      }
    },
    [fetchLibrary, fetchSyncManifest, fetchUploads]
  );

  // 7. Hidden input file handlers
  const handleFileInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files) {
      const scanned = getFilesFromInput(e.target.files);
      handleFilesSelected(scanned);
      e.target.value = '';
    }
  };

  const handleDropDataTransfer = async (dataTransfer: DataTransfer) => {
    const scanned = await getFilesFromDataTransfer(dataTransfer);
    handleFilesSelected(scanned);
  };

  // 8. Master Timeline Playback Clock & Transport Handlers
  const currentTimeRef = useRef(currentTime);
  currentTimeRef.current = currentTime;
  const clockAnchorRef = useRef<{ wallMs: number; masterSec: number } | null>(null);
  const lastAudioSampleRef = useRef<{ vid: string; sec: number } | null>(null);
  const audioClockGettersRef = useRef<Map<string, () => number | null>>(new Map());
  const lastAudibleIdRef = useRef<string | null>(null);

  const handleRegisterAudioClock = useCallback(
    (videoId: string, getter: (() => number | null) | null) => {
      if (getter) {
        audioClockGettersRef.current.set(videoId, getter);
      } else {
        audioClockGettersRef.current.delete(videoId);
      }
    },
    []
  );

  // Auto-Solo / Proximity Mute: whenever multiple user-unmuted, currently active POVs
  // share high voice-band acoustic cross-correlation at masterTime, keep exactly one
  // audible (preferring the current sticky audible POV) and auto-mute duplicate voices.
  const proximityMutedIds = useMemo(() => {
    const muted = new Set<string>();
    if (!autoSoloEnabled || proximityIntervals.length === 0) return muted;

    const activeUnmutedById = new Map<string, UnifiedVideo>();
    for (const v of videos) {
      if (v.isAudioIsolated && Boolean(v.hlsUrl) && isVideoActiveAtMasterTime(v, currentTime)) {
        activeUnmutedById.set(v.file_id || v.id, v);
      }
    }
    if (activeUnmutedById.size < 2) return muted;

    const stickyId = lastAudibleIdRef.current;
    for (const interval of proximityIntervals) {
      if (currentTime < interval.global_start || currentTime >= interval.global_end) continue;
      const candidates = interval.video_ids
        .map((id) => activeUnmutedById.get(id))
        .filter((v): v is UnifiedVideo => Boolean(v));
      if (candidates.length < 2) continue;

      // Keep the current audible stream sticky to prevent mid-sentence voice flips;
      // otherwise pick the first candidate in grid order for deterministic stability.
      const sortedCandidates = videos.filter((v) =>
        candidates.some((c) => c.id === v.id)
      );
      const primary =
        (stickyId && sortedCandidates.find((v) => v.id === stickyId)) ||
        sortedCandidates[0];
      for (const candidate of sortedCandidates) {
        if (candidate.id !== primary.id) {
          muted.add(candidate.id);
        }
      }
    }
    return muted;
  }, [autoSoloEnabled, proximityIntervals, videos, currentTime]);

  // Pick an active, effectively unmuted playable video as the hardware audio clock master so
  // it plays natively at untouched 1.0x without CoreAudio seeks or WSOLA rate wobbles.
  const audioMasterId = useMemo(() => {
    const audiblePlayable = videos.filter(
      (v) => v.isAudioIsolated && !proximityMutedIds.has(v.id) && Boolean(v.hlsUrl)
    );
    if (audiblePlayable.length === 0) return null;
    const activeAudible = audiblePlayable.filter((v) =>
      isVideoActiveAtMasterTime(v, currentTime)
    );
    const pool = activeAudible.length > 0 ? activeAudible : audiblePlayable;
    const sticky = lastAudibleIdRef.current;
    const chosen = (sticky && pool.find((v) => v.id === sticky)) || pool[0];
    return chosen.id;
  }, [videos, proximityMutedIds, currentTime]);

  const audioMasterIdRef = useRef<string | null>(audioMasterId);
  audioMasterIdRef.current = audioMasterId;
  useEffect(() => {
    if (audioMasterId) {
      lastAudibleIdRef.current = audioMasterId;
    }
  }, [audioMasterId]);

  useEffect(() => {
    if (!isPlaying || masterDuration <= 0) {
      clockAnchorRef.current = null;
      lastAudioSampleRef.current = null;
      return;
    }

    clockAnchorRef.current = {
      wallMs: performance.now(),
      masterSec: currentTimeRef.current,
    };
    lastAudioSampleRef.current = null;

    const intervalId = window.setInterval(() => {
      const anchor = clockAnchorRef.current;
      if (!anchor) return;
      const nowMs = performance.now();
      const wallNext = anchor.masterSec + (nowMs - anchor.wallMs) / 1000;

      // Prefer the active Audio Master's hardware audio clock when it is actively advancing
      // (not stalled/buffering) and within 0.55s of the wall projection. Never jump backward.
      let next = wallNext;
      const masterVid = audioMasterIdRef.current;
      if (masterVid) {
        const getter = audioClockGettersRef.current.get(masterVid);
        const sampled = getter ? getter() : null;
        if (sampled !== null && Number.isFinite(sampled)) {
          const prevSample = lastAudioSampleRef.current;
          const isAudioAdvancing =
            prevSample !== null &&
            prevSample.vid === masterVid &&
            sampled > prevSample.sec + 0.005;
          lastAudioSampleRef.current = { vid: masterVid, sec: sampled };

          if (
            isAudioAdvancing &&
            sampled >= currentTimeRef.current - 0.08 &&
            Math.abs(sampled - wallNext) <= 0.55
          ) {
            next = Math.max(currentTimeRef.current, sampled);
            clockAnchorRef.current = { wallMs: nowMs, masterSec: sampled };
          }
        } else {
          lastAudioSampleRef.current = null;
        }
      } else {
        lastAudioSampleRef.current = null;
      }

      if (next >= masterDuration) {
        clockAnchorRef.current = null;
        lastAudioSampleRef.current = null;
        currentTimeRef.current = masterDuration;
        setCurrentTime(masterDuration);
        setIsPlaying(false);
      } else {
        currentTimeRef.current = next;
        setCurrentTime(next);
      }
    }, 50);

    return () => window.clearInterval(intervalId);
  }, [isPlaying, masterDuration]);

  const handleTogglePlayPause = useCallback(() => {
    if (masterDuration <= 0) {
      setIsPlaying((p) => !p);
      return;
    }
    setIsPlaying((prev) => {
      if (!prev && currentTimeRef.current >= masterDuration) {
        currentTimeRef.current = 0;
        clockAnchorRef.current = { wallMs: performance.now(), masterSec: 0 };
        lastAudioSampleRef.current = null;
        setCurrentTime(0);
        setSeekVersion((v) => v + 1);
      }
      return !prev;
    });
  }, [masterDuration]);

  const handleSeekBy = useCallback(
    (deltaSeconds: number) => {
      const upper = masterDuration > 0 ? masterDuration : Number.MAX_SAFE_INTEGER;
      const next = Math.max(0, Math.min(upper, currentTimeRef.current + deltaSeconds));
      currentTimeRef.current = next;
      clockAnchorRef.current = { wallMs: performance.now(), masterSec: next };
      lastAudioSampleRef.current = null;
      setCurrentTime(next);
      setSeekVersion((v) => v + 1);
    },
    [masterDuration]
  );

  const handleSeekTo = useCallback(
    (targetSeconds: number) => {
      const upper = masterDuration > 0 ? masterDuration : targetSeconds;
      const next = Math.max(0, Math.min(upper, targetSeconds));
      currentTimeRef.current = next;
      clockAnchorRef.current = { wallMs: performance.now(), masterSec: next };
      lastAudioSampleRef.current = null;
      setCurrentTime(next);
      setSeekVersion((v) => v + 1);
    },
    [masterDuration]
  );

  const hasVideos = videos.length > 0;

  // Keyboard transport shortcuts (Space: Play/Pause, ArrowLeft: -10s, ArrowRight: +30s)
  useEffect(() => {
    if (!hasVideos) return;

    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName?.toLowerCase();
      if (tag === 'input' || tag === 'textarea' || tag === 'button') return;

      if (e.code === 'Space') {
        e.preventDefault();
        handleTogglePlayPause();
      } else if (e.code === 'ArrowLeft') {
        e.preventDefault();
        handleSeekBy(-10);
      } else if (e.code === 'ArrowRight') {
        e.preventDefault();
        handleSeekBy(30);
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [hasVideos, handleTogglePlayPause, handleSeekBy]);

  // Library CRUD handlers
  const handleSaveLibraryForm = async (values: {
    title: string;
    description: string;
    folderId: string | null;
  }) => {
    if (!libraryFormTarget) return;
    if (libraryFormTarget.kind === 'folder') {
      const url =
        libraryFormTarget.mode === 'create'
          ? '/api/library/folders'
          : `/api/library/folders/${encodeURIComponent(libraryFormTarget.folder.id)}`;
      const res = await fetch(url, {
        method: libraryFormTarget.mode === 'create' ? 'POST' : 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          title: values.title,
          description: values.description || null,
        }),
      });
      if (!res.ok) {
        const body = await res.json().catch(() => null);
        throw new Error(body?.detail || 'Failed to save folder.');
      }
      if (libraryFormTarget.mode === 'create') {
        const createdFolder: LibraryFolder = await res.json();
        await fetchLibrary();
        navigateTo(`#/folders/${encodeURIComponent(createdFolder.id)}`);
        setPendingSessionFolderId(createdFolder.id);
        return;
      }
    } else if (libraryFormTarget.mode === 'create') {
      const res = await fetch('/api/library/sessions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          title: values.title,
          description: values.description || null,
          folder_id: values.folderId,
        }),
      });
      if (!res.ok) {
        const body = await res.json().catch(() => null);
        throw new Error(body?.detail || 'Failed to create session.');
      }
      const created: LibrarySession = await res.json();
      await fetchLibrary();
      navigateTo(`#/sessions/${encodeURIComponent(created.id)}`);
      return;
    } else {
      const res = await fetch(
        `/api/library/sessions/${encodeURIComponent(libraryFormTarget.session.id)}`,
        {
          method: 'PATCH',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            title: values.title,
            description: values.description || null,
            folder_id: values.folderId,
            clear_folder: values.folderId === null,
          }),
        }
      );
      if (!res.ok) {
        const body = await res.json().catch(() => null);
        throw new Error(body?.detail || 'Failed to update session.');
      }
    }
    await fetchLibrary();
  };

  const handleMoveSession = async (sess: LibrarySession, folderId: string | null) => {
    const res = await fetch(`/api/library/sessions/${encodeURIComponent(sess.id)}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        folder_id: folderId,
        clear_folder: folderId === null,
      }),
    });
    if (res.ok) {
      await fetchLibrary();
    }
  };

  const handleConfirmDeleteLibraryItem = async (
    target: DeleteLibraryTarget,
    options: { deleteSessions: boolean; deleteFiles: boolean }
  ) => {
    setDeleteLibraryTarget(null);
    if (target.kind === 'folder') {
      const params = new URLSearchParams({
        delete_sessions: String(options.deleteSessions),
        delete_files: String(options.deleteFiles),
      });
      await fetch(
        `/api/library/folders/${encodeURIComponent(target.folder.id)}?${params.toString()}`,
        { method: 'DELETE' }
      );
      if (route.view === 'folder' && route.folderId === target.folder.id) {
        navigateTo('#/');
      }
    } else {
      const params = new URLSearchParams({
        delete_files: String(options.deleteFiles),
      });
      await fetch(
        `/api/library/sessions/${encodeURIComponent(target.session.id)}?${params.toString()}`,
        { method: 'DELETE' }
      );
      if (route.view === 'session' && route.sessionId === target.session.id) {
        navigateTo('#/');
      }
    }
    await fetchLibrary();
  };

  const handleAttachExistingVideos = async (videoIds: string[]) => {
    if (!activeSessionId || videoIds.length === 0) return;
    const res = await fetch(
      `/api/library/sessions/${encodeURIComponent(activeSessionId)}/videos`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ video_ids: videoIds }),
      }
    );
    if (res.ok) {
      await fetchLibrary();
      await fetchUploads();
      await fetchSyncManifest();
    }
  };

  const activeSession = activeSessionId
    ? sessions.find((s) => s.id === activeSessionId) || null
    : null;
  const activeFolder =
    route.view === 'folder'
      ? folders.find((f) => f.id === route.folderId) || null
      : activeSession?.folder_id
      ? folders.find((f) => f.id === activeSession.folder_id) || null
      : null;
  const siblingSessions = activeFolder
    ? sessions.filter((s) => s.folder_id === activeFolder.id)
    : sessions;
  const isSessionViewportLocked = Boolean(activeSessionId && hasVideos);

  return (
    <div
      className={`${
        isSessionViewportLocked ? 'h-screen overflow-hidden' : 'min-h-screen'
      } bg-zinc-950 text-zinc-100 flex flex-col`}
    >
      {/* Top Navbar with Library Breadcrumb & Session Switcher */}
      <header className="border-b border-zinc-800/80 bg-zinc-900/60 backdrop-blur-md sticky top-0 z-50 shrink-0">
        <div className="w-full px-6 h-16 flex items-center justify-between gap-4">
          <div className="flex items-center gap-2.5 min-w-0">
            <button
              type="button"
              onClick={() => navigateTo('#/')}
              className="flex items-center gap-2.5 text-left group shrink-0"
            >
              <div className="w-9 h-9 rounded-xl bg-gradient-to-tr from-brand-600 to-brand-400 flex items-center justify-center shadow-lg shadow-brand-500/20 text-zinc-950 font-black">
                <Video className="w-5 h-5 text-zinc-950" />
              </div>
              <div>
                <span className="font-bold tracking-tight text-white text-base group-hover:text-brand-300 transition-colors">
                  SyncMP
                </span>
                <p className="text-2xs text-zinc-400 hidden sm:block">
                  Synchronized multi-perspective library
                </p>
              </div>
            </button>

            {(activeFolder || activeSession) && (
              <nav aria-label="Library breadcrumb" className="flex items-center gap-1.5 min-w-0 pl-1">
                {activeFolder && (
                  <>
                    <ChevronRight className="w-3.5 h-3.5 text-zinc-600 shrink-0" />
                    <button
                      type="button"
                      onClick={() => navigateTo(`#/folders/${encodeURIComponent(activeFolder.id)}`)}
                      className="text-xs text-zinc-300 hover:text-white px-2 py-1 rounded-md hover:bg-zinc-800/80 inline-flex items-center gap-1.5 truncate transition-colors"
                    >
                      <Folder className="w-3.5 h-3.5 text-brand-400 shrink-0" />
                      <span className="truncate">{activeFolder.title}</span>
                    </button>
                  </>
                )}
                {activeSession && (
                  <>
                    <ChevronRight className="w-3.5 h-3.5 text-zinc-600 shrink-0" />
                    <span className="text-xs font-medium text-zinc-100 px-2 py-1 inline-flex items-center gap-1.5 truncate">
                      <GalleryVerticalEnd className="w-3.5 h-3.5 text-brand-400 shrink-0" />
                      <span className="truncate">{activeSession.title}</span>
                    </span>
                  </>
                )}
              </nav>
            )}
          </div>

          <div className="flex items-center gap-3 shrink-0">
            {activeSessionId && siblingSessions.length > 1 && (
              <div className="flex items-center gap-2 shrink-0">
                <label htmlFor="session-quick-switcher" className="text-2xs text-zinc-400 hidden md:inline">
                  Jump to Session:
                </label>
                <select
                  id="session-quick-switcher"
                  value={activeSessionId}
                  onChange={(e) => navigateTo(`#/sessions/${encodeURIComponent(e.target.value)}`)}
                  className="text-xs bg-zinc-900 border border-zinc-700 rounded-lg px-2.5 py-1.5 text-zinc-100 focus:outline-none focus:border-brand-400"
                >
                  {siblingSessions.map((s) => (
                    <option key={s.id} value={s.id}>
                      {s.title} ({s.video_count})
                    </option>
                  ))}
                </select>
              </div>
            )}

            <button
              type="button"
              aria-label="Open settings"
              aria-current={route.view === 'settings' ? 'page' : undefined}
              title={route.view === 'settings' ? 'Close settings' : 'Hardware & Pipeline Settings'}
              onClick={() =>
                navigateTo(
                  route.view === 'settings' ? lastNonSettingsHashRef.current || '#/' : '#/settings'
                )
              }
              className={`p-2 rounded-lg border transition-colors ${
                route.view === 'settings'
                  ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40'
                  : 'bg-zinc-900/80 hover:bg-zinc-800 text-zinc-300 hover:text-white border-zinc-800'
              }`}
            >
              <Settings className="w-4 h-4" />
            </button>
          </div>
        </div>
      </header>

      {/* Hidden file & folder inputs for toolbar actions */}
      <input
        ref={fileInputRef}
        type="file"
        multiple
        accept="video/*"
        onChange={handleFileInputChange}
        className="hidden"
      />
      <input
        ref={folderInputRef}
        type="file"
        multiple
        // @ts-expect-error webkitdirectory is standard in browsers but not typed in default HTMLInput
        webkitdirectory=""
        directory=""
        onChange={handleFileInputChange}
        className="hidden"
      />

      {/* Master Media Controls Bar at Top of Active Session */}
      {isSessionViewportLocked && (
        <MasterControls
          isPlaying={isPlaying}
          currentTime={currentTime}
          duration={masterDuration}
          onTogglePlayPause={handleTogglePlayPause}
          onSeekBy={handleSeekBy}
          onSeekTo={handleSeekTo}
        />
      )}

      {/* Main Content Area */}
      <main
        className={`flex-1 min-h-0 ${
          isSessionViewportLocked ? 'w-11/12' : 'max-w-7xl w-full'
        } mx-auto px-4 py-4 flex flex-col`}
      >
        {route.view === 'settings' ? (
          <SettingsPage onBack={() => navigateTo(lastNonSettingsHashRef.current || '#/')} />
        ) : !activeSessionId ? (
          <LibraryHome
            folders={folders}
            sessions={sessions}
            unassignedVideosCount={unassignedVideosCount}
            selectedFolderId={route.view === 'folder' ? route.folderId : null}
            loading={libraryLoading}
            onOpenFolder={(fid) => navigateTo(fid ? `#/folders/${encodeURIComponent(fid)}` : '#/')}
            onOpenSession={(sid) => navigateTo(`#/sessions/${encodeURIComponent(sid)}`)}
            onCreateFolder={() => setLibraryFormTarget({ kind: 'folder', mode: 'create' })}
            onEditFolder={(folder) => setLibraryFormTarget({ kind: 'folder', mode: 'edit', folder })}
            onDeleteFolder={(folder) => setDeleteLibraryTarget({ kind: 'folder', folder })}
            onCreateSession={(defaultFolderId) =>
              setLibraryFormTarget({ kind: 'session', mode: 'create', defaultFolderId })
            }
            onEditSession={(session) =>
              setLibraryFormTarget({ kind: 'session', mode: 'edit', session })
            }
            onMoveSession={handleMoveSession}
            onDeleteSession={(session) => setDeleteLibraryTarget({ kind: 'session', session })}
          />
        ) : !hasVideos ? (
          /* Empty Session State: Same clean "no video" ingestion screen */
          <div className="my-auto space-y-6 max-w-3xl mx-auto w-full py-8">
            <div className="space-y-1 text-center">
              <h2 className="text-2xl font-bold tracking-tight text-zinc-100">
                Multi-Video Ingestion Engine
              </h2>
              <p className="text-sm text-zinc-400">
                Upload raw perspective captures, individual recordings, or drag and drop complete
                session folders. Files are streamed in 1MB chunks to disk.
              </p>
            </div>

            <DropZone onFilesSelected={handleFilesSelected} />

            <YouTubeUrlForm onSubmitUrl={handleIngestYoutubeUrl} />

            {(unassignedVideosCount > 0 ||
              sessions.some((s) => s.id !== activeSessionId && s.video_count > 0)) && (
              <div className="flex justify-center">
                <button
                  type="button"
                  onClick={() => setShowAttachVideos(true)}
                  className="px-4 py-2 rounded-xl bg-zinc-900 hover:bg-zinc-800 text-zinc-200 border border-zinc-700 text-xs font-semibold inline-flex items-center gap-2 transition-colors"
                >
                  <Library className="w-4 h-4 text-emerald-400" />
                  <span>Add Existing Videos from Library</span>
                </button>
              </div>
            )}
          </div>
        ) : (
          /* Active Session Multi-Track Scene Timeline + Video Grid */
          <div className="flex-1 min-h-0 flex flex-col">
            <SceneTimelineBar
              videos={videos}
              currentTime={currentTime}
              duration={masterDuration}
              onSeekTo={handleSeekTo}
            />
            <VideoGrid
              videos={videos}
              sessionTitle={activeSession?.title}
              masterTime={currentTime}
              isPlaying={isPlaying}
              seekVersion={seekVersion}
              audioMasterId={audioMasterId}
              autoSoloEnabled={autoSoloEnabled}
              onToggleAutoSolo={() => setAutoSoloEnabled((v) => !v)}
              proximityMutedIds={proximityMutedIds}
              proximityIntervalsCount={proximityIntervals.length}
              onRegisterAudioClock={handleRegisterAudioClock}
              onToggleAudio={handleToggleAudio}
              onIsolateAudioGroup={handleIsolateAudioGroup}
              onMuteAllAudio={handleMuteAllAudio}
              onTriggerPipeline={(ids) => handleTriggerPipeline(ids)}
              onReingestMissing={handleReingestMissing}
              onInspectOcr={(video) =>
                setInspectedVideo({ id: video.file_id || video.id, title: video.filename })
              }
              onDeleteVideo={(video) => setVideoToDelete(video)}
              onAddFilesClick={() => fileInputRef.current?.click()}
              onAddFolderClick={() => folderInputRef.current?.click()}
              onAddExistingClick={() => setShowAttachVideos(true)}
              onDropDataTransfer={handleDropDataTransfer}
              onIngestYoutubeUrl={handleIngestYoutubeUrl}
            />
          </div>
        )}
      </main>

      <OcrInspectorDialog
        fileId={inspectedVideo?.id || null}
        videoTitle={inspectedVideo?.title}
        onClose={() => setInspectedVideo(null)}
      />

      <DeleteVideoDialog
        video={videoToDelete}
        onConfirm={handleConfirmDeleteVideo}
        onCancel={() => setVideoToDelete(null)}
      />

      <LibraryFormDialog
        target={libraryFormTarget}
        folders={folders}
        onSubmit={handleSaveLibraryForm}
        onClose={() => setLibraryFormTarget(null)}
      />

      <DeleteLibraryItemDialog
        target={deleteLibraryTarget}
        onConfirm={handleConfirmDeleteLibraryItem}
        onCancel={() => setDeleteLibraryTarget(null)}
      />

      <AttachVideosDialog
        isOpen={showAttachVideos}
        session={activeSession}
        allSessions={sessions}
        onAttach={handleAttachExistingVideos}
        onClose={() => setShowAttachVideos(false)}
      />
    </div>
  );
}

export default App;
