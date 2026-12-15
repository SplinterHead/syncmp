import React, { useEffect, useMemo, useRef, useState } from 'react';
import Hls from 'hls.js';
import {
  Volume2,
  VolumeX,
  UploadCloud,
  FileAudio,
  Mic,
  Scissors,
  ScanText,
  Info,
  AlertCircle,
  Loader2,
  Trash2,
  Video as VideoIcon,
  Film,
} from 'lucide-react';
import { SyncedSceneSegment, UnifiedVideo } from '../types';
import { formatBytes, formatSpeed } from '../utils/uploader';

interface VideoCardProps {
  video: UnifiedVideo;
  isSelected: boolean;
  width?: number;
  height?: number;
  masterTime?: number;
  isPlaying?: boolean;
  seekVersion?: number;
  isAudioMaster?: boolean;
  isProximityMuted?: boolean;
  onRegisterClock?: (videoId: string, getter: (() => number | null) | null) => void;
  onToggleAudio: () => void;
  onToggleSelect: (e: React.MouseEvent) => void;
  onInspectOcr?: () => void;
  onDelete?: () => void;
}

interface ResolvedPlaybackTarget {
  useMultiSegment: boolean;
  activeSegment: SyncedSceneSegment | undefined;
  nextSegment: SyncedSceneSegment | undefined;
  localTargetTime: number;
  clampedLocalTime: number;
  isOutOfRange: boolean;
}

function resolvePlaybackTarget(
  alignedSegments: SyncedSceneSegment[],
  offsetSeconds: number,
  durationSeconds: number | null | undefined,
  masterTime: number
): ResolvedPlaybackTarget {
  const useMultiSegment = alignedSegments.length > 0;
  const hasKnownDuration = typeof durationSeconds === 'number' && durationSeconds > 0;

  if (!useMultiSegment) {
    const localTargetTime = masterTime - offsetSeconds;
    const isOutOfRange =
      localTargetTime < 0 || (hasKnownDuration && localTargetTime > (durationSeconds as number));
    const clampedLocalTime = Math.max(
      0,
      hasKnownDuration ? Math.min(durationSeconds as number, localTargetTime) : localTargetTime
    );
    return {
      useMultiSegment: false,
      activeSegment: undefined,
      nextSegment: undefined,
      localTargetTime,
      clampedLocalTime,
      isOutOfRange,
    };
  }

  const lastIdx = alignedSegments.length - 1;
  const activeSegment = alignedSegments.find(
    (s, idx) =>
      masterTime >= s.global_start &&
      (idx === lastIdx ? masterTime <= s.global_end : masterTime < s.global_end)
  );
  if (activeSegment) {
    const localTargetTime = activeSegment.src_start + (masterTime - activeSegment.global_start);
    const clampedLocalTime = Math.max(
      activeSegment.src_start,
      Math.min(activeSegment.src_end, localTargetTime)
    );
    return {
      useMultiSegment: true,
      activeSegment,
      nextSegment: undefined,
      localTargetTime,
      clampedLocalTime,
      isOutOfRange: false,
    };
  }

  const nextSegment = alignedSegments.find((s) => s.global_start > masterTime);
  const lastSegment = alignedSegments[lastIdx];
  const parkTime = nextSegment ? nextSegment.src_start : lastSegment ? lastSegment.src_end : 0;
  const localTargetTime = nextSegment
    ? -(nextSegment.global_start - masterTime)
    : (lastSegment?.src_end ?? 0) + 1;

  return {
    useMultiSegment: true,
    activeSegment: undefined,
    nextSegment,
    localTargetTime,
    clampedLocalTime: parkTime,
    isOutOfRange: true,
  };
}

export const VideoCard: React.FC<VideoCardProps> = ({
  video,
  isSelected,
  width,
  height,
  masterTime = 0,
  isPlaying = false,
  seekVersion = 0,
  isAudioMaster = false,
  isProximityMuted = false,
  onRegisterClock,
  onToggleAudio,
  onToggleSelect,
  onInspectOcr,
  onDelete,
}) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const hlsRef = useRef<Hls | null>(null);
  const hlsLoadPausedRef = useRef<boolean>(false);
  const lastSeekVersionRef = useRef<number>(seekVersion);
  const lastSegmentRef = useRef<SyncedSceneSegment | null>(null);
  const lastHardSeekMsRef = useRef<number>(0);
  const prevOverlaySeekRef = useRef<number>(seekVersion);
  const prevOverlayPlayingRef = useRef<boolean>(isPlaying);
  const [showOverlay, setShowOverlay] = useState(!isPlaying);

  const alignedSegments = useMemo(
    () =>
      (video.segments || [])
        .filter((s) => s.sync_status === 'synced' || s.sync_status === 'estimated')
        .slice()
        .sort((a, b) => a.global_start - b.global_start),
    [video.segments]
  );

  const {
    useMultiSegment,
    activeSegment,
    nextSegment,
    localTargetTime,
    clampedLocalTime,
    isOutOfRange,
  } = resolvePlaybackTarget(
    alignedSegments,
    video.offsetSeconds || 0,
    video.durationSeconds,
    masterTime
  );

  const hasKnownDuration = typeof video.durationSeconds === 'number' && video.durationSeconds > 0;
  const isInactive = isOutOfRange;
  const effectivelyUnmuted = video.isAudioIsolated && !isProximityMuted;

  // Snapshot latest playback targets for async HLS/media readiness & audio-clock sampling
  const latestPlaybackRef = useRef({
    clampedLocalTime,
    isPlaying,
    isInactive,
    effectivelyUnmuted,
    activeSegment,
    offsetSeconds: video.offsetSeconds || 0,
    useMultiSegment,
  });
  latestPlaybackRef.current = {
    clampedLocalTime,
    isPlaying,
    isInactive,
    effectivelyUnmuted,
    activeSegment,
    offsetSeconds: video.offsetSeconds || 0,
    useMultiSegment,
  };

  // Expose live hardware audio clock to App so the primary unmuted stream drives the master timeline
  useEffect(() => {
    if (!onRegisterClock) return;
    const vid = video.id;
    onRegisterClock(vid, () => {
      const el = videoRef.current;
      const snap = latestPlaybackRef.current;
      if (
        !el ||
        !snap.isPlaying ||
        snap.isInactive ||
        el.paused ||
        el.seeking ||
        el.readyState < 3
      ) {
        return null;
      }
      if (snap.useMultiSegment) {
        const seg = snap.activeSegment;
        if (!seg) return null;
        if (el.currentTime < seg.src_start - 0.1 || el.currentTime >= seg.src_end - 0.05) {
          return null;
        }
        return seg.global_start + (el.currentTime - seg.src_start);
      }
      return el.currentTime + snap.offsetSeconds;
    });
    return () => onRegisterClock(vid, null);
  }, [video.id, onRegisterClock]);

  // Decouple mute state so toggling audio or Auto-Solo never triggers spurious playback seeks
  useEffect(() => {
    const el = videoRef.current;
    if (!el) return;
    el.muted = !effectivelyUnmuted;
  }, [effectivelyUnmuted, video.hlsUrl]);

  // Attach HLS stream via hls.js and align initial frame on readiness
  useEffect(() => {
    const el = videoRef.current;
    if (!el || !video.hlsUrl) return;

    const applyReadyState = () => {
      const snap = latestPlaybackRef.current;
      el.muted = !snap.effectivelyUnmuted;
      el.playbackRate = 1.0;
      if (el.readyState >= 1 && Math.abs(snap.clampedLocalTime - el.currentTime) > 0.03) {
        el.currentTime = snap.clampedLocalTime;
      }
      if (snap.isPlaying && !snap.isInactive) {
        if (el.paused) el.play().catch(() => {});
      } else if (!el.paused) {
        el.pause();
      }
    };

    el.addEventListener('loadedmetadata', applyReadyState);
    el.addEventListener('canplay', applyReadyState);

    let hls: Hls | null = null;
    hlsLoadPausedRef.current = false;
    if (Hls.isSupported()) {
      hls = new Hls({
        enableWorker: true,
        lowLatencyMode: false,
        maxBufferLength: 14,
        maxMaxBufferLength: 24,
        backBufferLength: 10,
        maxBufferSize: 25 * 1000 * 1000,
        maxBufferHole: 0.5,
        nudgeMaxRetry: 5,
        fragLoadingTimeOut: 20000,
        fragLoadingMaxRetry: 6,
        fragLoadingRetryDelay: 500,
        manifestLoadingTimeOut: 15000,
        manifestLoadingMaxRetry: 4,
      });
      hlsRef.current = hls;
      hls.on(Hls.Events.MANIFEST_PARSED, applyReadyState);
      hls.on(Hls.Events.ERROR, (_evt, data) => {
        if (!data.fatal || !hls) return;
        if (data.type === Hls.ErrorTypes.NETWORK_ERROR) {
          hls.startLoad();
        } else if (data.type === Hls.ErrorTypes.MEDIA_ERROR) {
          hls.recoverMediaError();
        }
      });
      hls.loadSource(video.hlsUrl);
      hls.attachMedia(el);
    } else if (el.canPlayType('application/vnd.apple.mpegurl')) {
      el.src = video.hlsUrl;
    }

    return () => {
      el.removeEventListener('loadedmetadata', applyReadyState);
      el.removeEventListener('canplay', applyReadyState);
      hlsRef.current = null;
      hlsLoadPausedRef.current = false;
      hls?.destroy();
    };
  }, [video.hlsUrl]);

  // Pause HLS segment downloads for long-inactive perspectives so active streams get full NAS bandwidth
  useEffect(() => {
    const hls = hlsRef.current;
    const el = videoRef.current;
    if (!hls || !el) return;

    const secondsUntilNext = nextSegment ? nextSegment.global_start - masterTime : Infinity;
    const shouldPauseLoad =
      isPlaying && isInactive && el.readyState >= 2 && secondsUntilNext > 12;

    if (shouldPauseLoad && !hlsLoadPausedRef.current) {
      hls.stopLoad();
      hlsLoadPausedRef.current = true;
    } else if (!shouldPauseLoad && hlsLoadPausedRef.current) {
      hls.startLoad(clampedLocalTime);
      hlsLoadPausedRef.current = false;
    }
  }, [isPlaying, isInactive, nextSegment, masterTime, clampedLocalTime]);

  // Unified playback, pause/park, and monotonic (<= 1.0x) drift lock
  useEffect(() => {
    const el = videoRef.current;
    if (!el || !video.hlsUrl) return;

    const isExplicitSeek = seekVersion !== lastSeekVersionRef.current;
    lastSeekVersionRef.current = seekVersion;

    const prevSeg = lastSegmentRef.current;
    lastSegmentRef.current = activeSegment ?? null;

    const isContinuousCut =
      Boolean(prevSeg && activeSegment) &&
      Math.abs((activeSegment as SyncedSceneSegment).src_start - (prevSeg as SyncedSceneSegment).src_end) <= 0.15 &&
      Math.abs((activeSegment as SyncedSceneSegment).global_start - (prevSeg as SyncedSceneSegment).global_end) <= 0.25;
    const isDiscontinuousEntry =
      Boolean(activeSegment) &&
      prevSeg?.scene_id !== activeSegment?.scene_id &&
      !isContinuousCut;

    if (!isPlaying || isInactive) {
      if (!el.paused) el.pause();
      if (el.playbackRate !== 1.0) el.playbackRate = 1.0;
      if (el.readyState >= 1) {
        const parkTolerance = isExplicitSeek ? 0.03 : 0.1;
        if (Math.abs(clampedLocalTime - el.currentTime) > parkTolerance) {
          el.currentTime = clampedLocalTime;
        }
      }
      return;
    }

    if (el.paused) {
      el.play().catch(() => {});
    }
    if (el.readyState < 1) return;

    const diff = clampedLocalTime - el.currentTime; // < 0 means video is ahead of master clock
    const nowMs = performance.now();
    if (isExplicitSeek || isDiscontinuousEntry) {
      if (Math.abs(diff) > 0.04) {
        el.currentTime = clampedLocalTime;
        lastHardSeekMsRef.current = nowMs;
      }
      if (el.playbackRate !== 1.0) el.playbackRate = 1.0;
      return;
    }

    // Primary unmuted stream is the hardware Audio Master: never micro-seek or wobble
    // its playbackRate during normal playback so CoreAudio stays 100% glitch-free.
    // Threshold 0.50s is strictly below App.tsx's 0.55s lock cap so stall recovery has no dead zone.
    if (isAudioMaster) {
      if (el.playbackRate !== 1.0) el.playbackRate = 1.0;
      if (Math.abs(diff) > 0.5 && nowMs - lastHardSeekMsRef.current >= 1000) {
        el.currentTime = clampedLocalTime;
        lastHardSeekMsRef.current = nowMs;
      }
      return;
    }

    // Secondary unmuted stream (multi-audio group): avoid CoreAudio buffer thrashing & WSOLA warble
    if (effectivelyUnmuted) {
      if (Math.abs(diff) > 0.35) {
        if (nowMs - lastHardSeekMsRef.current >= 1500 || Math.abs(diff) > 1.25) {
          el.currentTime = clampedLocalTime;
          lastHardSeekMsRef.current = nowMs;
        }
        if (el.playbackRate !== 1.0) el.playbackRate = 1.0;
      } else if (diff < -0.1) {
        if (el.playbackRate !== 0.97) el.playbackRate = 0.97;
      } else if (diff >= -0.04 && el.playbackRate !== 1.0) {
        el.playbackRate = 1.0;
      }
      return;
    }

    // Muted video streams: tight visual lock to the audio master (strictly <= 1.0x)
    if (Math.abs(diff) > 0.5 || diff > 0.2) {
      if (nowMs - lastHardSeekMsRef.current >= 700 || Math.abs(diff) > 1.0) {
        el.currentTime = clampedLocalTime;
        lastHardSeekMsRef.current = nowMs;
      }
      if (el.playbackRate !== 1.0) el.playbackRate = 1.0;
    } else if (diff < -0.07) {
      if (el.playbackRate !== 0.95) el.playbackRate = 0.95;
    } else if (diff >= -0.025 && el.playbackRate !== 1.0) {
      el.playbackRate = 1.0;
    }
  }, [
    clampedLocalTime,
    seekVersion,
    video.hlsUrl,
    effectivelyUnmuted,
    isAudioMaster,
    isPlaying,
    isInactive,
    activeSegment,
  ]);

  const isUploading = video.status === 'uploading' || video.status === 'queued';
  const isPipelineActive =
    video.status === 'processing' ||
    (!video.hlsUrl &&
      video.status !== 'ready' &&
      video.uploadProgress === 100 &&
      (video.audioProgress < 100 ||
        video.sttProgress < 100 ||
        video.ocrProgress < 100 ||
        (video.hlsProgress > 0 && video.hlsProgress < 100)));

  // Fade top overlay out immediately when playing (0s delay, 0.5s fade); reveal only on pause or scrobble
  useEffect(() => {
    const playStateChanged = isPlaying !== prevOverlayPlayingRef.current;
    const seekChanged = seekVersion !== prevOverlaySeekRef.current;
    prevOverlayPlayingRef.current = isPlaying;
    prevOverlaySeekRef.current = seekVersion;

    if (!isPlaying) {
      setShowOverlay(true);
      return;
    }

    if (playStateChanged && isPlaying) {
      setShowOverlay(false);
      return;
    }

    if (seekChanged) {
      setShowOverlay(true);
      const timer = window.setTimeout(() => {
        setShowOverlay(false);
      }, 1500);
      return () => window.clearTimeout(timer);
    }
  }, [isPlaying, seekVersion]);

  const isMediaInactive = isInactive;
  const cardStyle: React.CSSProperties = {
    maxWidth: width && width > 100 ? `${width}px` : undefined,
    maxHeight: height && height > 60 ? `${height}px` : undefined,
    aspectRatio: '16 / 9',
    filter: isInactive && !isUploading && !isPipelineActive ? 'grayscale(100%)' : 'none',
    opacity: isInactive && !isUploading && !isPipelineActive ? 0.75 : 1,
  };

  const mediaInactiveStyle: React.CSSProperties | undefined =
    isMediaInactive && (isUploading || isPipelineActive)
      ? { filter: 'grayscale(100%)', opacity: 0.75 }
      : undefined;

  const isHeaderVisible = showOverlay || isUploading || isPipelineActive || video.status === 'error';

  return (
    <div
      role="article"
      aria-label={`Video: ${video.filename}`}
      onClick={onToggleSelect}
      style={cardStyle}
      data-video-id={video.id}
      data-inactive={isInactive ? 'true' : 'false'}
      className={`video-card relative group cursor-pointer select-none border aspect-video w-full flex flex-col justify-between ${
        isSelected
          ? video.isAudioIsolated && isProximityMuted
            ? 'ring-2 ring-amber-400/70 border-amber-400/70 shadow-xl shadow-amber-500/15'
            : 'ring-2 ring-brand-400 border-brand-400 shadow-xl shadow-brand-500/20'
          : 'border-zinc-800/90 hover:border-zinc-700 bg-zinc-950'
      }`}
    >
      {/* 1. HLS Video Player or Thumbnail Backdrop */}
      {video.hlsUrl ? (
        <video
          ref={videoRef}
          poster={video.thumbnailUrl || undefined}
          playsInline
          muted={!effectivelyUnmuted}
          style={mediaInactiveStyle}
          className={`video-card-layer absolute inset-0 w-full h-full object-cover transition-opacity duration-300 ${
            isInactive ? 'opacity-75' : 'opacity-100'
          }`}
        />
      ) : video.thumbnailUrl ? (
        <img
          src={video.thumbnailUrl}
          alt={video.filename}
          loading="lazy"
          style={mediaInactiveStyle}
          className="video-card-thumb video-card-layer absolute inset-0 w-full h-full object-cover"
        />
      ) : (
        <div
          style={mediaInactiveStyle}
          className="video-card-layer absolute inset-0 w-full h-full bg-gradient-to-br from-zinc-900 via-zinc-950 to-zinc-900 flex flex-col items-center justify-center gap-2"
        >
          <div className="w-12 h-12 rounded-xl bg-zinc-800/50 flex items-center justify-center border border-zinc-700/50 text-zinc-400">
            <VideoIcon className="w-6 h-6" />
          </div>
          <span className="text-2xs font-mono text-zinc-500">Thumbnail generating</span>
        </div>
      )}

      {/* 2. Top Controls & Header Bar (Fades away when playing; returns on pause/scrobble or active processing) */}
      <div
        className={`absolute top-0 inset-x-0 p-3 bg-gradient-to-b from-black/80 via-black/35 to-transparent z-30 flex items-center justify-between gap-2 transition-opacity duration-500 delay-0 ${
          isHeaderVisible ? 'opacity-100' : 'opacity-0 pointer-events-none'
        }`}
      >
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-1.5">
            <span
              className="text-xs font-semibold text-white truncate drop-shadow"
              title={video.filename}
            >
              {video.filename}
            </span>
          </div>
          {(() => {
            const isYouTubeSource = Boolean(
              video.channelName || video.sourceUrl || video.relativePath.startsWith('youtube/')
            );
            const subtitle = video.channelName
              ? `${video.channelName} on YouTube`
              : isYouTubeSource
              ? 'YouTube'
              : video.relativePath !== video.filename
              ? video.relativePath
              : null;
            return subtitle ? (
              <p className="text-2xs text-zinc-300 truncate font-mono" title={subtitle}>
                {subtitle}
              </p>
            ) : null;
          })()}
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          {/* Info / OCR Inspector Button */}
          {(video.ocrReady || video.ocrProgress === 100) && onInspectOcr && (
            <button
              type="button"
              aria-label="Inspect OCR and sync details"
              title="OCR & Sync Info"
              onClick={(e) => {
                e.stopPropagation();
                onInspectOcr();
              }}
              className="p-1.5 rounded-lg border transition-colors text-xs flex items-center justify-center shrink-0 bg-black/60 backdrop-blur-md text-zinc-300 border-zinc-700/60 hover:text-white hover:bg-black/80"
            >
              <Info className="w-3.5 h-3.5" />
            </button>
          )}

          {/* Auto-Solo Proximity Mute indicator */}
          {video.isAudioIsolated && isProximityMuted && (
            <span
              title="Auto-Solo muted this stream to prevent duplicate voices"
              className="px-1.5 py-1 rounded-lg border bg-amber-500/20 text-amber-300 border-amber-400/50 backdrop-blur-md text-2xs font-medium shrink-0"
            >
              Auto-muted
            </span>
          )}

          {/* Audio Isolation Button */}
          <button
            type="button"
            aria-label={
              video.isAudioIsolated
                ? isProximityMuted
                  ? 'Auto-muted by proximity — click to deselect audio'
                  : 'Mute audio'
                : 'Isolate audio'
            }
            title={
              video.isAudioIsolated && isProximityMuted
                ? 'Auto-muted (shared voice detected) — click to deselect'
                : video.isAudioIsolated
                ? 'Mute audio'
                : 'Isolate audio'
            }
            onClick={(e) => {
              e.stopPropagation();
              onToggleAudio();
            }}
            className={`p-1.5 rounded-lg border transition-colors text-xs flex items-center justify-center shrink-0 ${
              video.isAudioIsolated
                ? isProximityMuted
                  ? 'bg-amber-500/25 text-amber-300 border-amber-400/60 shadow-md shadow-amber-500/20'
                  : 'bg-brand-500 text-zinc-950 border-brand-400 font-bold shadow-md shadow-brand-500/30'
                : 'bg-black/60 backdrop-blur-md text-zinc-300 border-zinc-700/60 hover:text-white hover:bg-black/80'
            }`}
          >
            {effectivelyUnmuted ? (
              <Volume2 className="w-3.5 h-3.5" />
            ) : (
              <VolumeX
                className={`w-3.5 h-3.5 ${
                  video.isAudioIsolated && isProximityMuted ? 'text-amber-300' : 'text-zinc-400'
                }`}
              />
            )}
          </button>

          {/* Delete Video Button */}
          {onDelete && (
            <button
              type="button"
              aria-label="Delete video"
              title="Delete Video"
              onClick={(e) => {
                e.stopPropagation();
                onDelete();
              }}
              className="p-1.5 rounded-lg border transition-colors text-xs flex items-center justify-center shrink-0 bg-black/60 backdrop-blur-md text-zinc-300 border-zinc-700/60 hover:text-red-300 hover:bg-red-950/90 hover:border-red-500/50"
            >
              <Trash2 className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      </div>

      {/* 3. While processing: lighter translucent scrim so thumbnail stays visible behind stacked progress bars */}
      {(isUploading || isPipelineActive) && (
        <div className="video-card-processing-scrim absolute inset-0 z-20 p-3 pt-12 flex flex-col justify-end">
          <div className="space-y-2 bg-zinc-950/75 p-2.5 rounded-lg border border-zinc-800/80">
            {/* Stage 1: Upload */}
            <div className="space-y-1">
              <div className="flex items-center justify-between text-2xs">
                <div className="flex items-center gap-1.5 text-zinc-200">
                  <UploadCloud className="w-3 h-3 text-brand-400" />
                  <span className="font-medium">Ingestion</span>
                  {video.uploadSpeedBytesPerSec ? (
                    <span className="text-2xs text-brand-400/80 font-mono">
                      ({formatSpeed(video.uploadSpeedBytesPerSec)})
                    </span>
                  ) : null}
                </div>
                <span className="font-mono text-zinc-400 text-2xs">
                  {video.uploadProgress < 100
                    ? video.sizeBytes > 0
                      ? `${formatBytes((video.uploadProgress / 100) * video.sizeBytes)} / ${formatBytes(
                          video.sizeBytes
                        )}`
                      : `${video.uploadProgress}%`
                    : '100%'}
                </span>
              </div>
              <div
                role="progressbar"
                aria-valuenow={video.uploadProgress}
                aria-valuemin={0}
                aria-valuemax={100}
                className="h-1.5 rounded-full bg-zinc-800 overflow-hidden"
              >
                <div
                  className="h-full bg-brand-500 transition-all duration-200"
                  style={{ width: `${video.uploadProgress}%` }}
                />
              </div>
            </div>

            {/* Stage 2: Audio Extraction (FFmpeg 16kHz mono WAV) */}
            <div className="space-y-1">
              <div className="flex items-center justify-between text-2xs">
                <div className="flex items-center gap-1.5 text-zinc-200">
                  <FileAudio className="w-3 h-3 text-cyan-400" />
                  <span className="font-medium">Audio Extraction</span>
                  {video.audioProgress > 0 && video.audioProgress < 100 && (
                    <Loader2 className="w-2.5 h-2.5 text-cyan-400 animate-spin" />
                  )}
                </div>
                <span className="font-mono text-2xs text-zinc-400">
                  {video.audioProgress === 100
                    ? '16kHz WAV Ready'
                    : video.scenesReady || video.ocrReady || video.hlsUrl
                    ? 'Bypassed (OCR mode)'
                    : video.uploadProgress < 100
                    ? 'Pending upload'
                    : `${video.audioProgress}%`}
                </span>
              </div>
              <div
                role="progressbar"
                aria-valuenow={video.audioProgress}
                aria-valuemin={0}
                aria-valuemax={100}
                className="h-1.5 rounded-full bg-zinc-800 overflow-hidden"
              >
                <div
                  className="h-full bg-cyan-500 transition-all duration-300"
                  style={{
                    width: `${
                      video.audioProgress === 100 || video.scenesReady || video.ocrReady || video.hlsUrl
                        ? 100
                        : video.uploadProgress < 100
                        ? 0
                        : video.audioProgress
                    }%`,
                  }}
                />
              </div>
            </div>

            {/* Stage 3: Speech-to-Text (Whisper STT) */}
            <div className="space-y-1">
              <div className="flex items-center justify-between text-2xs">
                <div className="flex items-center gap-1.5 text-zinc-200">
                  <Mic className="w-3 h-3 text-violet-400" />
                  <span className="font-medium">Speech STT</span>
                  {video.sttProgress > 0 && video.sttProgress < 100 && (
                    <Loader2 className="w-2.5 h-2.5 text-violet-400 animate-spin" />
                  )}
                </div>
                <span className="font-mono text-2xs text-zinc-400">
                  {video.sttProgress === 100
                    ? 'Transcribed'
                    : video.scenesReady || video.ocrReady || video.hlsUrl
                    ? 'Bypassed (OCR mode)'
                    : video.audioProgress < 100
                    ? 'Queued'
                    : `${video.sttProgress}%`}
                </span>
              </div>
              <div
                role="progressbar"
                aria-valuenow={video.sttProgress}
                aria-valuemin={0}
                aria-valuemax={100}
                className="h-1.5 rounded-full bg-zinc-800 overflow-hidden"
              >
                <div
                  className="h-full bg-violet-500 transition-all duration-300"
                  style={{
                    width: `${
                      video.sttProgress === 100 || video.scenesReady || video.ocrReady || video.hlsUrl
                        ? 100
                        : video.audioProgress < 100
                        ? 0
                        : video.sttProgress
                    }%`,
                  }}
                />
              </div>
            </div>

            {/* Stage 4: Scene Cut Detection (PySceneDetect) */}
            <div className="space-y-1">
              <div className="flex items-center justify-between text-2xs">
                <div className="flex items-center gap-1.5 text-zinc-200">
                  <Scissors className="w-3 h-3 text-sky-400" />
                  <span className="font-medium">Scene Cuts</span>
                  {(video.sceneProgress ?? 0) > 0 && (video.sceneProgress ?? 0) < 100 && (
                    <Loader2 className="w-2.5 h-2.5 text-sky-400 animate-spin" />
                  )}
                </div>
                <span className="font-mono text-2xs text-zinc-400">
                  {video.sceneProgress === 100 || video.scenesReady
                    ? video.sceneCount && video.sceneCount > 0
                      ? `${video.sceneCount} cut${video.sceneCount === 1 ? '' : 's'}`
                      : 'Completed'
                    : video.uploadProgress < 100 && (video.sceneProgress ?? 0) === 0
                    ? 'Queued'
                    : `${video.sceneProgress ?? 0}%`}
                </span>
              </div>
              <div
                role="progressbar"
                aria-valuenow={video.sceneProgress ?? 0}
                aria-valuemin={0}
                aria-valuemax={100}
                className="h-1.5 rounded-full bg-zinc-800 overflow-hidden"
              >
                <div
                  className="h-full bg-sky-500 transition-all duration-300"
                  style={{
                    width: `${
                      video.sceneProgress === 100 || video.scenesReady
                        ? 100
                        : video.uploadProgress < 100 && (video.sceneProgress ?? 0) === 0
                        ? 0
                        : video.sceneProgress ?? 0
                    }%`,
                  }}
                />
              </div>
            </div>

            {/* Stage 5: Chat OCR / Sync */}
            <div className="space-y-1">
              <div className="flex items-center justify-between text-2xs">
                <div className="flex items-center gap-1.5 text-zinc-200">
                  <ScanText className="w-3 h-3 text-emerald-400" />
                  <span className="font-medium">OCR & Sync Matrix</span>
                </div>
                <span className="font-mono text-2xs text-zinc-400">
                  {video.ocrProgress === 100 || video.ocrReady
                    ? 'Synced'
                    : (video.sceneProgress ?? 0) < 100 && !video.scenesReady
                    ? 'Queued'
                    : `${video.ocrProgress}%`}
                </span>
              </div>
              <div
                role="progressbar"
                aria-valuenow={video.ocrProgress}
                aria-valuemin={0}
                aria-valuemax={100}
                className="h-1.5 rounded-full bg-zinc-800 overflow-hidden"
              >
                <div
                  className="h-full bg-emerald-500 transition-all duration-300"
                  style={{
                    width: `${
                      video.ocrProgress === 100 || video.ocrReady
                        ? 100
                        : (video.sceneProgress ?? 0) < 100 && !video.scenesReady
                        ? 0
                        : video.ocrProgress
                    }%`,
                  }}
                />
              </div>
            </div>

            {/* Stage 6: HLS Segmentation */}
            <div className="space-y-1">
              <div className="flex items-center justify-between text-2xs">
                <div className="flex items-center gap-1.5 text-zinc-200">
                  <Film className="w-3 h-3 text-amber-400" />
                  <span className="font-medium">HLS Segmentation</span>
                  {video.hlsProgress > 0 && video.hlsProgress < 100 && (
                    <Loader2 className="w-2.5 h-2.5 text-amber-400 animate-spin" />
                  )}
                </div>
                <span className="font-mono text-2xs text-zinc-400">
                  {video.hlsProgress === 100 || video.hlsUrl
                    ? 'HLS Ready'
                    : video.ocrProgress < 100 && !video.ocrReady
                    ? 'Queued'
                    : `${video.hlsProgress}%`}
                </span>
              </div>
              <div
                role="progressbar"
                aria-valuenow={video.hlsProgress}
                aria-valuemin={0}
                aria-valuemax={100}
                className="h-1.5 rounded-full bg-zinc-800 overflow-hidden"
              >
                <div
                  className="h-full bg-amber-500 transition-all duration-300"
                  style={{
                    width: `${
                      video.hlsProgress === 100 || video.hlsUrl
                        ? 100
                        : video.ocrProgress < 100 && !video.ocrReady
                        ? 0
                        : video.hlsProgress
                    }%`,
                  }}
                />
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Error Banner */}
      {video.status === 'error' && (
        <div className="video-card-layer absolute inset-0 z-20 bg-red-950/85 backdrop-blur-sm p-4 flex flex-col items-center justify-center text-center text-red-200">
          <AlertCircle className="w-8 h-8 text-red-400 mb-2" />
          <p className="text-xs font-semibold">Processing Failed</p>
          <p className="text-2xs text-red-300 mt-1 max-w-xs line-clamp-2">
            {video.errorMessage || 'An error occurred during ingestion.'}
          </p>
        </div>
      )}

      {/* Global Timeline Paused Grayed Out Overlay */}
      {isInactive && (
        <div className="video-card-layer absolute inset-0 z-10 bg-black/40 flex items-center justify-center pointer-events-none">
          <span className="text-xs font-semibold bg-black/85 px-3 py-1 rounded-full text-zinc-200 border border-zinc-600/70 shadow">
            {useMultiSegment && nextSegment
              ? `Inactive • Next cut in ${Math.max(1, Math.ceil(nextSegment.global_start - masterTime))}s`
              : localTargetTime < 0
              ? `Inactive • Starts in ${Math.abs(localTargetTime).toFixed(0)}s`
              : useMultiSegment || (hasKnownDuration && localTargetTime > (video.durationSeconds as number))
              ? 'Inactive • Waiting for others'
              : 'Inactive • Waiting for Timeline Sync'}
          </span>
        </div>
      )}

      {/* Missing Artifact Indicator Badge */}
      {!isUploading &&
        !isPipelineActive &&
        video.status !== 'error' &&
        video.missingFiles &&
        video.missingFiles.length > 0 && (
          <div className="absolute bottom-2.5 left-2.5 z-20 pointer-events-none">
            <span
              className="text-2xs font-mono bg-amber-950/90 text-amber-200 px-2 py-0.5 rounded-md border border-amber-500/40 shadow"
              title={`Missing local files: ${video.missingFiles.join(', ')}`}
            >
              Missing: {video.missingFiles.join(', ')}
            </span>
          </div>
        )}

      {/* Always-Visible Scene Counter Badge (tracks live cut boundaries during playback) */}
      {!isUploading &&
        !isPipelineActive &&
        video.status !== 'error' &&
        (() => {
          const totalScenes = video.segments?.length || video.sceneCount || 0;
          if (totalScenes <= 0) return null;
          const label = activeSegment
            ? `Scene ${activeSegment.index + 1}/${totalScenes}`
            : nextSegment
            ? `Next ${nextSegment.index + 1}/${totalScenes}`
            : `${totalScenes} ${totalScenes === 1 ? 'scene' : 'scenes'}`;
          return (
            <div className="absolute bottom-2.5 right-2.5 z-20 pointer-events-none">
              <span
                title={`${totalScenes} detected ${totalScenes === 1 ? 'scene' : 'scenes'}`}
                className="px-2 py-0.5 rounded-md border bg-black/75 backdrop-blur-sm text-zinc-200 border-zinc-700/60 text-2xs font-mono flex items-center gap-1 shadow"
              >
                <Scissors className="w-3 h-3 text-cyan-400" />
                <span>{label}</span>
              </span>
            </div>
          );
        })()}
    </div>
  );
};
