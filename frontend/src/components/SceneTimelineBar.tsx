import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ChevronDown, ChevronRight, Layers, LocateFixed, Volume2, ZoomIn, ZoomOut } from 'lucide-react';
import { SyncedSceneSegment, UnifiedVideo } from '../types';
import { formatTimestamp } from './MasterControls';

interface SceneTimelineBarProps {
  videos: UnifiedVideo[];
  currentTime: number;
  duration: number;
  onSeekTo: (timeSeconds: number) => void;
}

interface TrackPalette {
  name: string;
  dot: string;
  syncedEven: string;
  syncedOdd: string;
  estimatedEven: string;
  estimatedOdd: string;
  anchorAccent: string;
  border: string;
}

const TRACK_PALETTES: TrackPalette[] = [
  {
    name: 'emerald',
    dot: 'bg-emerald-400',
    syncedEven: '#10b981',
    syncedOdd: '#059669',
    estimatedEven: 'rgba(16, 185, 129, 0.34)',
    estimatedOdd: 'rgba(5, 150, 105, 0.28)',
    anchorAccent: '#a7f3d0',
    border: 'rgba(6, 78, 59, 0.85)',
  },
  {
    name: 'sky',
    dot: 'bg-sky-400',
    syncedEven: '#38bdf8',
    syncedOdd: '#0284c7',
    estimatedEven: 'rgba(56, 189, 248, 0.34)',
    estimatedOdd: 'rgba(2, 132, 199, 0.28)',
    anchorAccent: '#bae6fd',
    border: 'rgba(12, 74, 110, 0.85)',
  },
  {
    name: 'violet',
    dot: 'bg-violet-400',
    syncedEven: '#a78bfa',
    syncedOdd: '#7c3aed',
    estimatedEven: 'rgba(167, 139, 250, 0.34)',
    estimatedOdd: 'rgba(124, 58, 237, 0.28)',
    anchorAccent: '#ddd6fe',
    border: 'rgba(76, 29, 149, 0.85)',
  },
  {
    name: 'amber',
    dot: 'bg-amber-400',
    syncedEven: '#fbbf24',
    syncedOdd: '#d97706',
    estimatedEven: 'rgba(251, 191, 36, 0.34)',
    estimatedOdd: 'rgba(217, 119, 6, 0.28)',
    anchorAccent: '#fde68a',
    border: 'rgba(120, 53, 15, 0.85)',
  },
  {
    name: 'rose',
    dot: 'bg-rose-400',
    syncedEven: '#fb7185',
    syncedOdd: '#e11d48',
    estimatedEven: 'rgba(251, 113, 133, 0.34)',
    estimatedOdd: 'rgba(225, 29, 72, 0.28)',
    anchorAccent: '#fecdd3',
    border: 'rgba(136, 19, 55, 0.85)',
  },
  {
    name: 'teal',
    dot: 'bg-teal-400',
    syncedEven: '#2dd4bf',
    syncedOdd: '#0d9488',
    estimatedEven: 'rgba(45, 212, 191, 0.34)',
    estimatedOdd: 'rgba(13, 148, 136, 0.28)',
    anchorAccent: '#99f6e4',
    border: 'rgba(19, 78, 74, 0.85)',
  },
];

const ZOOM_LEVELS = [1, 2, 4, 8, 16] as const;
const RULER_HEIGHT = 22;
const ROW_HEIGHT = 22;
const ROW_GAP = 5;

interface HoverInspection {
  videoLabel: string;
  globalTime: number;
  segment: SyncedSceneSegment | null;
  gapStart?: number;
  gapEnd?: number;
  trackIndex: number;
}

function formatPreciseTime(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return '00:00.0';
  const mins = Math.floor(seconds / 60);
  const rem = seconds - mins * 60;
  return `${mins.toString().padStart(2, '0')}:${rem.toFixed(1).padStart(4, '0')}`;
}

function chooseTickStep(duration: number, pixelWidth: number): number {
  if (duration <= 0 || pixelWidth <= 0) return 60;
  const targetTicks = Math.max(4, Math.floor(pixelWidth / 95));
  const rawStep = duration / targetTicks;
  const candidates = [5, 10, 15, 30, 60, 120, 180, 300, 600, 900, 1800];
  for (const c of candidates) {
    if (c >= rawStep) return c;
  }
  return 1800;
}

function findSceneOrGap(
  segments: SyncedSceneSegment[],
  globalTime: number
): { segment: SyncedSceneSegment | null; gapStart?: number; gapEnd?: number } {
  if (!segments.length) return { segment: null };
  // Binary search by global_start
  let lo = 0;
  let hi = segments.length - 1;
  let candidateIdx = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (segments[mid].global_start <= globalTime) {
      candidateIdx = mid;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  if (candidateIdx >= 0) {
    const seg = segments[candidateIdx];
    if (globalTime >= seg.global_start && globalTime <= seg.global_end) {
      return { segment: seg };
    }
    const nextSeg = segments[candidateIdx + 1];
    if (nextSeg && globalTime > seg.global_end && globalTime < nextSeg.global_start) {
      return { segment: null, gapStart: seg.global_end, gapEnd: nextSeg.global_start };
    }
  } else if (segments[0] && globalTime < segments[0].global_start) {
    return { segment: null, gapStart: 0, gapEnd: segments[0].global_start };
  }
  return { segment: null };
}

export const SceneTimelineBar: React.FC<SceneTimelineBarProps> = ({
  videos,
  currentTime,
  duration,
  onSeekTo,
}) => {
  const [collapsed, setCollapsed] = useState(false);
  const [zoomIdx, setZoomIdx] = useState(0);
  const [viewportWidth, setViewportWidth] = useState(720);
  const [hoverInfo, setHoverInfo] = useState<HoverInspection | null>(null);
  const [isScrubbing, setIsScrubbing] = useState(false);

  const scrollContainerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  const zoom = ZOOM_LEVELS[zoomIdx];
  const safeDuration = useMemo(() => {
    if (duration > 0) return duration;
    let maxEnd = 0;
    for (const v of videos) {
      const segs = v.segments || [];
      if (segs.length > 0) {
        maxEnd = Math.max(maxEnd, segs[segs.length - 1].global_end);
      } else if (v.durationSeconds) {
        maxEnd = Math.max(maxEnd, (v.offsetSeconds || 0) + v.durationSeconds);
      }
    }
    return maxEnd;
  }, [duration, videos]);

  const totalScenesCount = useMemo(
    () => videos.reduce((sum, v) => sum + (v.segments?.length || 0), 0),
    [videos]
  );

  // Track responsive container width with ResizeObserver
  useEffect(() => {
    const el = scrollContainerRef.current;
    if (!el) return;
    const update = () => {
      const next = Math.max(320, Math.floor(el.clientWidth));
      setViewportWidth((prev) => (prev === next ? prev : next));
    };
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, [collapsed]);

  const canvasWidth = Math.max(viewportWidth, Math.round(viewportWidth * zoom));
  const canvasHeight =
    RULER_HEIGHT + videos.length * ROW_HEIGHT + Math.max(0, videos.length - 1) * ROW_GAP + 6;

  // Draw ruler + all perspective scene lanes onto HiDPI canvas (only redraws on structural/zoom/hover changes, NOT on 50ms playhead ticks)
  useEffect(() => {
    if (collapsed) return;
    const canvas = canvasRef.current;
    if (!canvas || safeDuration <= 0) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(canvasWidth * dpr);
    canvas.height = Math.round(canvasHeight * dpr);
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, canvasWidth, canvasHeight);

    // 1. Ruler background + time ticks
    ctx.fillStyle = 'rgba(24, 24, 27, 0.9)';
    ctx.fillRect(0, 0, canvasWidth, RULER_HEIGHT);

    const tickStep = chooseTickStep(safeDuration, canvasWidth);
    ctx.font = '10px ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace';
    ctx.textBaseline = 'middle';

    for (let t = 0; t <= safeDuration; t += tickStep) {
      const x = Math.round((t / safeDuration) * canvasWidth) + 0.5;
      // Subtle vertical gridline down through all tracks
      ctx.strokeStyle = 'rgba(63, 63, 70, 0.35)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, RULER_HEIGHT);
      ctx.lineTo(x, canvasHeight);
      ctx.stroke();

      // Ruler tick
      ctx.strokeStyle = 'rgba(161, 161, 170, 0.55)';
      ctx.beginPath();
      ctx.moveTo(x, RULER_HEIGHT - 6);
      ctx.lineTo(x, RULER_HEIGHT);
      ctx.stroke();

      ctx.fillStyle = '#a1a1aa';
      const label = formatTimestamp(t);
      const textX = Math.min(canvasWidth - 36, Math.max(3, x + 3));
      ctx.fillText(label, textX, 10);
    }

    // Bottom ruler separator
    ctx.strokeStyle = 'rgba(63, 63, 70, 0.75)';
    ctx.beginPath();
    ctx.moveTo(0, RULER_HEIGHT - 0.5);
    ctx.lineTo(canvasWidth, RULER_HEIGHT - 0.5);
    ctx.stroke();

    // 2. Perspective rows
    videos.forEach((video, rowIdx) => {
      const palette = TRACK_PALETTES[rowIdx % TRACK_PALETTES.length];
      const y = RULER_HEIGHT + 3 + rowIdx * (ROW_HEIGHT + ROW_GAP);

      // Empty lane background (represents jump-cut pause gaps)
      ctx.fillStyle = 'rgba(9, 9, 11, 0.85)';
      ctx.fillRect(0, y, canvasWidth, ROW_HEIGHT);
      ctx.strokeStyle = 'rgba(39, 39, 42, 0.9)';
      ctx.strokeRect(0.5, y + 0.5, canvasWidth - 1, ROW_HEIGHT - 1);

      const segs = video.segments || [];
      if (segs.length === 0 && video.durationSeconds && video.durationSeconds > 0) {
        // Fallback single bar before scene manifest completes
        const x0 = ((video.offsetSeconds || 0) / safeDuration) * canvasWidth;
        const w = Math.max(2, (video.durationSeconds / safeDuration) * canvasWidth);
        ctx.fillStyle = 'rgba(113, 113, 122, 0.35)';
        ctx.fillRect(x0, y + 2, w, ROW_HEIGHT - 4);
        return;
      }

      for (let i = 0; i < segs.length; i++) {
        const seg = segs[i];
        const x0 = (seg.global_start / safeDuration) * canvasWidth;
        const x1 = (seg.global_end / safeDuration) * canvasWidth;
        const rawW = x1 - x0;
        const drawW = Math.max(1.25, rawW - (rawW > 2.5 ? 0.8 : 0));
        const isEven = seg.index % 2 === 0;

        if (seg.sync_status === 'synced') {
          ctx.fillStyle = isEven ? palette.syncedEven : palette.syncedOdd;
        } else if (seg.sync_status === 'estimated') {
          ctx.fillStyle = isEven ? palette.estimatedEven : palette.estimatedOdd;
        } else {
          ctx.fillStyle = isEven ? 'rgba(113, 113, 122, 0.45)' : 'rgba(82, 82, 91, 0.45)';
        }

        ctx.fillRect(x0, y + 2, drawW, ROW_HEIGHT - 4);

        // Bright top micro-strip marks scenes with direct matched OCR/STT/acoustic anchors
        if (seg.matched_anchor_count > 0 && drawW >= 2) {
          ctx.fillStyle = palette.anchorAccent;
          ctx.fillRect(x0, y + 2, drawW, 2.5);
        }

        // Crisp cut-boundary divider when segments are wide enough
        if (rawW >= 4) {
          ctx.fillStyle = palette.border;
          ctx.fillRect(x0, y + 2, 1, ROW_HEIGHT - 4);
        }

        // Highlight currently hovered scene
        if (
          hoverInfo &&
          hoverInfo.trackIndex === rowIdx &&
          hoverInfo.segment &&
          hoverInfo.segment.scene_id === seg.scene_id
        ) {
          ctx.strokeStyle = '#ffffff';
          ctx.lineWidth = 1.5;
          ctx.strokeRect(x0 + 0.5, y + 1.5, Math.max(2, drawW - 1), ROW_HEIGHT - 3);
          ctx.lineWidth = 1;
        }
      }
    });

    ctx.restore();
  }, [collapsed, videos, safeDuration, canvasWidth, canvasHeight, hoverInfo]);

  const computeTimeFromPointer = useCallback(
    (clientX: number): number => {
      const canvas = canvasRef.current;
      if (!canvas || safeDuration <= 0) return 0;
      const rect = canvas.getBoundingClientRect();
      const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
      return ratio * safeDuration;
    },
    [safeDuration]
  );

  const updateHoverFromPointer = useCallback(
    (clientX: number, clientY: number) => {
      const canvas = canvasRef.current;
      if (!canvas || safeDuration <= 0) return;
      const rect = canvas.getBoundingClientRect();
      const x = Math.max(0, Math.min(rect.width, clientX - rect.left));
      const y = clientY - rect.top;
      const globalTime = (x / Math.max(1, rect.width)) * safeDuration;

      const rowIdx = Math.floor((y - (RULER_HEIGHT + 3)) / (ROW_HEIGHT + ROW_GAP));
      if (rowIdx >= 0 && rowIdx < videos.length) {
        const video = videos[rowIdx];
        const hit = findSceneOrGap(video.segments || [], globalTime);
        setHoverInfo({
          videoLabel: video.channelName || video.filename,
          globalTime,
          segment: hit.segment,
          gapStart: hit.gapStart,
          gapEnd: hit.gapEnd,
          trackIndex: rowIdx,
        });
      } else {
        setHoverInfo({
          videoLabel: 'Global Ruler',
          globalTime,
          segment: null,
          trackIndex: -1,
        });
      }
    },
    [safeDuration, videos]
  );

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (safeDuration <= 0) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    setIsScrubbing(true);
    const t = computeTimeFromPointer(e.clientX);
    onSeekTo(t);
    updateHoverFromPointer(e.clientX, e.clientY);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (isScrubbing) {
      onSeekTo(computeTimeFromPointer(e.clientX));
    }
    updateHoverFromPointer(e.clientX, e.clientY);
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (isScrubbing) {
      setIsScrubbing(false);
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
    }
  };

  const centerOnPlayhead = useCallback(
    (targetZoom: number) => {
      const container = scrollContainerRef.current;
      if (!container || safeDuration <= 0) return;
      const targetCanvasW = Math.max(container.clientWidth, Math.round(container.clientWidth * targetZoom));
      const playheadX = (Math.max(0, Math.min(currentTime, safeDuration)) / safeDuration) * targetCanvasW;
      container.scrollLeft = Math.max(0, playheadX - container.clientWidth / 2);
    },
    [currentTime, safeDuration]
  );

  const handleStepZoom = (delta: number) => {
    const nextIdx = Math.max(0, Math.min(ZOOM_LEVELS.length - 1, zoomIdx + delta));
    if (nextIdx === zoomIdx) return;
    setZoomIdx(nextIdx);
    requestAnimationFrame(() => centerOnPlayhead(ZOOM_LEVELS[nextIdx]));
  };

  const playheadPercent =
    safeDuration > 0 ? Math.max(0, Math.min(100, (currentTime / safeDuration) * 100)) : 0;

  if (videos.length === 0) return null;

  return (
    <section
      aria-label="Global perspective scene timeline"
      className="w-full shrink-0 mb-3 rounded-xl border border-zinc-800/90 bg-zinc-900/75 backdrop-blur-sm overflow-hidden"
    >
      {/* Header & Hover Inspector Bar */}
      <div className="px-3 py-1.5 border-b border-zinc-800/80 flex items-center justify-between gap-3 flex-wrap">
        <div className="flex items-center gap-2.5 min-w-0">
          <button
            type="button"
            onClick={() => setCollapsed((c) => !c)}
            aria-expanded={!collapsed}
            className="inline-flex items-center gap-1.5 text-xs font-semibold text-zinc-200 hover:text-white transition-colors shrink-0"
          >
            {collapsed ? (
              <ChevronRight className="w-3.5 h-3.5 text-zinc-400" />
            ) : (
              <ChevronDown className="w-3.5 h-3.5 text-zinc-400" />
            )}
            <Layers className="w-3.5 h-3.5 text-brand-400" />
            <span>Scene Timeline</span>
          </button>

          <span className="text-2xs font-mono text-zinc-500 shrink-0">
            {totalScenesCount} scenes · {videos.length} POVs
          </span>

          {/* Legend */}
          {!collapsed && (
            <div className="hidden lg:flex items-center gap-3 text-2xs text-zinc-400 pl-2 border-l border-zinc-800 shrink-0">
              <span className="inline-flex items-center gap-1">
                <span className="w-2.5 h-2 rounded-xs bg-emerald-400 inline-block" />
                Synced
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="w-2.5 h-2 rounded-xs bg-emerald-400/35 inline-block" />
                Estimated
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="w-2.5 h-2 rounded-xs bg-zinc-950 border border-zinc-700 inline-block" />
                Pause gap
              </span>
            </div>
          )}
        </div>

        {/* Inline Hover / Active Inspector Readout */}
        {!collapsed && (
          <div className="flex-1 min-w-0 flex items-center justify-end gap-3">
            <div
              aria-live="polite"
              className="min-w-0 text-2xs font-mono text-zinc-300 overflow-hidden whitespace-nowrap text-ellipsis"
            >
              {hoverInfo ? (
                hoverInfo.segment ? (
                  <span>
                    <span className="text-white font-semibold">{hoverInfo.videoLabel}</span>
                    {' · '}
                    <span className="text-brand-400">
                      {hoverInfo.segment.scene_id.split(':').pop()}
                    </span>
                    {' · '}
                    <span
                      className={
                        hoverInfo.segment.sync_status === 'synced'
                          ? 'text-emerald-400'
                          : 'text-amber-300'
                      }
                    >
                      {hoverInfo.segment.sync_status}
                    </span>
                    {' · src '}
                    {formatPreciseTime(hoverInfo.segment.src_start)}–
                    {formatPreciseTime(hoverInfo.segment.src_end)}
                    {' · glob '}
                    {formatPreciseTime(hoverInfo.segment.global_start)}–
                    {formatPreciseTime(hoverInfo.segment.global_end)}
                    {' · off '}
                    {hoverInfo.segment.offset_seconds >= 0 ? '+' : ''}
                    {hoverInfo.segment.offset_seconds.toFixed(2)}s
                    {hoverInfo.segment.matched_anchor_count > 0
                      ? ` · ${hoverInfo.segment.matched_anchor_count} anch`
                      : ''}
                  </span>
                ) : hoverInfo.gapStart !== undefined && hoverInfo.gapEnd !== undefined ? (
                  <span className="text-amber-300">
                    <span className="text-white font-semibold">{hoverInfo.videoLabel}</span>
                    {` · Pause gap ${(hoverInfo.gapEnd - hoverInfo.gapStart).toFixed(1)}s (${formatPreciseTime(hoverInfo.gapStart)}–${formatPreciseTime(hoverInfo.gapEnd)})`}
                  </span>
                ) : (
                  <span className="text-zinc-400">
                    {hoverInfo.videoLabel} · {formatPreciseTime(hoverInfo.globalTime)}
                  </span>
                )
              ) : (
                <span className="text-zinc-500">
                  Hover a scene to inspect · Click/drag timeline to seek
                </span>
              )}
            </div>

            {/* Zoom & Follow Playhead Controls */}
            <div className="flex items-center gap-1 shrink-0">
              {zoom > 1 && (
                <button
                  type="button"
                  onClick={() => centerOnPlayhead(zoom)}
                  aria-label="Center timeline on playhead"
                  className="px-1.5 py-0.5 rounded bg-zinc-800 hover:bg-zinc-700 text-zinc-300 border border-zinc-700 text-2xs inline-flex items-center gap-1 transition-colors"
                >
                  <LocateFixed className="w-3 h-3 text-brand-400" />
                  <span>Playhead</span>
                </button>
              )}
              <button
                type="button"
                disabled={zoomIdx === 0}
                onClick={() => handleStepZoom(-1)}
                aria-label="Zoom out scene timeline"
                className="p-1 rounded bg-zinc-800 hover:bg-zinc-700 disabled:opacity-35 text-zinc-300 border border-zinc-700 transition-colors"
              >
                <ZoomOut className="w-3 h-3" />
              </button>
              <span className="font-mono text-2xs text-zinc-300 w-7 text-center tabular-nums">
                {zoom}×
              </span>
              <button
                type="button"
                disabled={zoomIdx === ZOOM_LEVELS.length - 1}
                onClick={() => handleStepZoom(1)}
                aria-label="Zoom in scene timeline"
                className="p-1 rounded bg-zinc-800 hover:bg-zinc-700 disabled:opacity-35 text-zinc-300 border border-zinc-700 transition-colors"
              >
                <ZoomIn className="w-3 h-3" />
              </button>
            </div>
          </div>
        )}
      </div>

      {/* Multi-Track Body */}
      {!collapsed && (
        <div className="flex w-full select-none">
          {/* Sticky Perspective Labels Column */}
          <div className="w-36 sm:w-44 shrink-0 border-r border-zinc-800/90 bg-zinc-950/60">
            <div
              style={{ height: RULER_HEIGHT }}
              className="px-2.5 flex items-center text-2xs font-mono text-zinc-500 border-b border-zinc-800/80"
            >
              Perspective
            </div>
            <div className="pt-[3px] pb-[3px] flex flex-col" style={{ gap: ROW_GAP }}>
              {videos.map((video, idx) => {
                const palette = TRACK_PALETTES[idx % TRACK_PALETTES.length];
                const label = video.channelName || video.filename;
                return (
                  <div
                    key={video.id}
                    style={{ height: ROW_HEIGHT }}
                    className="px-2.5 flex items-center gap-1.5 min-w-0"
                  >
                    <span className={`w-2 h-2 rounded-full shrink-0 ${palette.dot}`} />
                    <span className="min-w-0 flex-1 text-2xs font-medium text-zinc-200 overflow-hidden whitespace-nowrap text-ellipsis">
                      {label}
                    </span>
                    {video.isAudioIsolated && (
                      <Volume2 className="w-3 h-3 text-brand-400 shrink-0" aria-label="Audio active" />
                    )}
                  </div>
                );
              })}
            </div>
          </div>

          {/* Scrollable / Zoomable Canvas Lane Container */}
          <div
            ref={scrollContainerRef}
            className="flex-1 min-w-0 overflow-x-auto relative bg-zinc-950/40"
          >
            <div
              className="relative"
              style={{ width: canvasWidth, height: canvasHeight }}
            >
              <canvas
                ref={canvasRef}
                role="slider"
                tabIndex={0}
                aria-label="Scene timeline scrubber"
                aria-valuemin={0}
                aria-valuemax={Math.round(safeDuration)}
                aria-valuenow={Math.round(currentTime)}
                aria-valuetext={`${formatTimestamp(currentTime)} of ${formatTimestamp(safeDuration)}`}
                onKeyDown={(e) => {
                  if (e.key === 'ArrowLeft') {
                    e.preventDefault();
                    onSeekTo(Math.max(0, currentTime - 5));
                  } else if (e.key === 'ArrowRight') {
                    e.preventDefault();
                    onSeekTo(Math.min(safeDuration, currentTime + 5));
                  }
                }}
                onPointerDown={handlePointerDown}
                onPointerMove={handlePointerMove}
                onPointerUp={handlePointerUp}
                onPointerCancel={handlePointerUp}
                onPointerLeave={() => {
                  if (!isScrubbing) setHoverInfo(null);
                }}
                style={{ width: canvasWidth, height: canvasHeight }}
                className="block cursor-crosshair focus-visible:outline focus-visible:outline-2 focus-visible:outline-brand-400 focus-visible:-outline-offset-2"
              />

              {/* Lightweight Playhead Overlay (moves cleanly without redrawing canvas) */}
              {safeDuration > 0 && (
                <div
                  aria-hidden="true"
                  className="pointer-events-none absolute top-0 bottom-0 w-px bg-rose-400 shadow-[0_0_8px_rgba(251,113,133,0.9)]"
                  style={{ left: `${playheadPercent}%` }}
                >
                  <div className="w-2 h-2 -ml-[3.5px] rounded-b-sm bg-rose-400" />
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </section>
  );
};
