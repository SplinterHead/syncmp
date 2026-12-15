import React, { useEffect, useId, useRef, useState, useCallback } from 'react';
import { VideoCard } from './VideoCard';
import { YouTubeUrlForm } from './YouTubeUrlForm';
import { UnifiedVideo } from '../types';
import { calculateOptimalGrid, rectsIntersect, Rect } from '../utils/dynamicGrid';
import { VolumeX, Sparkles, RefreshCw, Plus, FolderPlus, CheckSquare, Square, Link2, Loader2, Library, AudioLines } from 'lucide-react';

interface VideoGridProps {
  videos: UnifiedVideo[];
  sessionTitle?: string;
  masterTime?: number;
  isPlaying?: boolean;
  seekVersion?: number;
  audioMasterId?: string | null;
  autoSoloEnabled?: boolean;
  onToggleAutoSolo?: () => void;
  proximityMutedIds?: Set<string>;
  proximityIntervalsCount?: number;
  onRegisterAudioClock?: (videoId: string, getter: (() => number | null) | null) => void;
  onToggleAudio: (id: string) => void;
  onIsolateAudioGroup: (ids: string[]) => void;
  onMuteAllAudio: () => void;
  onTriggerPipeline: (videoIds: string[]) => void;
  onReingestMissing: () => void;
  onInspectOcr: (video: UnifiedVideo) => void;
  onDeleteVideo: (video: UnifiedVideo) => void;
  onAddFilesClick: () => void;
  onAddFolderClick: () => void;
  onAddExistingClick?: () => void;
  onDropDataTransfer: (dataTransfer: DataTransfer) => void;
  onIngestYoutubeUrl: (url: string) => Promise<void>;
}

export const VideoGrid: React.FC<VideoGridProps> = ({
  videos,
  sessionTitle,
  masterTime = 0,
  isPlaying = false,
  seekVersion = 0,
  audioMasterId = null,
  autoSoloEnabled = false,
  onToggleAutoSolo,
  proximityMutedIds,
  proximityIntervalsCount = 0,
  onRegisterAudioClock,
  onToggleAudio,
  onIsolateAudioGroup,
  onMuteAllAudio,
  onTriggerPipeline,
  onReingestMissing,
  onInspectOcr,
  onDeleteVideo,
  onAddFilesClick,
  onAddFolderClick,
  onAddExistingClick,
  onDropDataTransfer,
  onIngestYoutubeUrl,
}) => {
  const youtubePanelId = useId();
  const autoSoloSwitchId = useId();
  const [showYoutubePanel, setShowYoutubePanel] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);
  const [dimensions, setDimensions] = useState({ width: 0, height: 0 });
  const [selectedIds, setSelectedIds] = useState<Set<string>>(new Set());

  // Click-and-drag marquee selection state
  const [isDragging, setIsDragging] = useState(false);
  const [hasDragged, setHasDragged] = useState(false);
  const [dragStart, setDragStart] = useState<{ x: number; y: number } | null>(null);
  const [dragCurrent, setDragCurrent] = useState<{ x: number; y: number } | null>(null);
  const dragBaseSelectionRef = useRef<Set<string>>(new Set());
  const dragMovedRef = useRef(false);
  const pointerDownOnCardRef = useRef(false);

  const applySelection = useCallback(
    (next: Set<string>) => {
      setSelectedIds(next);
      onIsolateAudioGroup(Array.from(next));
    },
    [onIsolateAudioGroup]
  );

  // Prune stale IDs if the video collection shrinks
  useEffect(() => {
    const validIds = new Set(videos.map((v) => v.id));
    setSelectedIds((prev) => {
      const pruned = Array.from(prev).filter((id) => validIds.has(id));
      return pruned.length === prev.size ? prev : new Set(pruned);
    });
  }, [videos]);

  // Drag over state for file dropping
  const [isDragOverFiles, setIsDragOverFiles] = useState(false);

  // ResizeObserver for dynamic container dimension tracking
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const observer = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const { width, height } = entry.contentRect;
        setDimensions({ width, height });
      }
    });

    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  // Compute optimal grid layout (gap matches Tailwind gap-4 = 16px)
  const gridLayout = calculateOptimalGrid(
    dimensions.width || 800,
    dimensions.height || 600,
    videos.length,
    16 / 9,
    16
  );

  // Mouse handlers for Marquee Selection
  const handleMouseDown = (e: React.MouseEvent<HTMLDivElement>) => {
    // Only trigger marquee on left click and if not clicking a button
    if (e.button !== 0 || (e.target as HTMLElement).closest('button')) return;

    const container = containerRef.current;
    if (!container) return;

    const rect = container.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;

    dragMovedRef.current = false;
    pointerDownOnCardRef.current = Boolean((e.target as HTMLElement).closest('[data-video-id]'));
    dragBaseSelectionRef.current =
      e.shiftKey || e.metaKey || e.ctrlKey ? new Set(selectedIds) : new Set();

    setIsDragging(true);
    setHasDragged(false);
    setDragStart({ x, y });
    setDragCurrent({ x, y });
  };

  const handleMouseMove = useCallback(
    (e: MouseEvent) => {
      if (!isDragging || !dragStart || !containerRef.current) return;

      const rect = containerRef.current.getBoundingClientRect();
      const currentX = Math.max(0, Math.min(e.clientX - rect.left, rect.width));
      const currentY = Math.max(0, Math.min(e.clientY - rect.top, rect.height));

      if (!dragMovedRef.current) {
        if (Math.hypot(currentX - dragStart.x, currentY - dragStart.y) < 4) {
          return;
        }
        dragMovedRef.current = true;
        setHasDragged(true);
      }

      setDragCurrent({ x: currentX, y: currentY });

      // Compute marquee rectangle in viewport coordinates
      const marqueeLeft = Math.min(dragStart.x, currentX) + rect.left;
      const marqueeRight = Math.max(dragStart.x, currentX) + rect.left;
      const marqueeTop = Math.min(dragStart.y, currentY) + rect.top;
      const marqueeBottom = Math.max(dragStart.y, currentY) + rect.top;

      const marqueeRect: Rect = {
        left: marqueeLeft,
        top: marqueeTop,
        right: marqueeRight,
        bottom: marqueeBottom,
      };

      // Find cards intersecting the marquee box relative to the drag base selection
      const newlySelected = new Set(dragBaseSelectionRef.current);
      const cardElements = containerRef.current.querySelectorAll('[data-video-id]');

      cardElements.forEach((el) => {
        const videoId = el.getAttribute('data-video-id');
        if (!videoId) return;

        const elRect = el.getBoundingClientRect();
        const cardBox: Rect = {
          left: elRect.left,
          top: elRect.top,
          right: elRect.right,
          bottom: elRect.bottom,
        };

        if (rectsIntersect(marqueeRect, cardBox)) {
          newlySelected.add(videoId);
        }
      });

      applySelection(newlySelected);
    },
    [isDragging, dragStart, applySelection]
  );

  const handleMouseUp = useCallback(() => {
    if (!isDragging) return;

    const didDrag = dragMovedRef.current;
    const startedOnCard = pointerDownOnCardRef.current;

    setIsDragging(false);
    setHasDragged(false);
    setDragStart(null);
    setDragCurrent(null);

    if (!didDrag && !startedOnCard && dragBaseSelectionRef.current.size === 0) {
      applySelection(new Set());
    }

    if (didDrag) {
      window.setTimeout(() => {
        dragMovedRef.current = false;
      }, 0);
    }
  }, [isDragging, applySelection]);

  useEffect(() => {
    if (isDragging) {
      window.addEventListener('mousemove', handleMouseMove);
      window.addEventListener('mouseup', handleMouseUp);
      return () => {
        window.removeEventListener('mousemove', handleMouseMove);
        window.removeEventListener('mouseup', handleMouseUp);
      };
    }
  }, [isDragging, handleMouseMove, handleMouseUp]);

  const handleToggleCardSelect = (id: string, e: React.MouseEvent) => {
    e.stopPropagation();
    if (dragMovedRef.current) return;

    const next = new Set(selectedIds);
    if (next.has(id)) {
      if (!e.shiftKey && !e.metaKey && !e.ctrlKey && next.size > 1) {
        applySelection(new Set([id]));
        return;
      }
      next.delete(id);
    } else {
      if (!e.shiftKey && !e.metaKey && !e.ctrlKey) {
        next.clear();
      }
      next.add(id);
    }
    applySelection(next);
  };

  const handleToggleCardAudio = (id: string) => {
    const next = new Set(selectedIds);
    if (next.has(id)) {
      next.delete(id);
    } else {
      next.add(id);
    }
    setSelectedIds(next);
    onToggleAudio(id);
  };

  const handleSelectAll = () => {
    if (selectedIds.size === videos.length) {
      applySelection(new Set());
    } else {
      applySelection(new Set(videos.map((v) => v.id)));
    }
  };

  const handleMuteAll = () => {
    setSelectedIds(new Set());
    onMuteAllAudio();
  };

  // Drag and drop files onto grid
  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    if (!isDragOverFiles) setIsDragOverFiles(true);
  };

  const handleDragLeave = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragOverFiles(false);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragOverFiles(false);
    if (e.dataTransfer) {
      onDropDataTransfer(e.dataTransfer);
    }
  };

  // Compute Marquee styling
  const marqueeStyle =
    dragStart && dragCurrent
      ? {
          left: `${Math.min(dragStart.x, dragCurrent.x)}px`,
          top: `${Math.min(dragStart.y, dragCurrent.y)}px`,
          width: `${Math.abs(dragCurrent.x - dragStart.x)}px`,
          height: `${Math.abs(dragCurrent.y - dragStart.y)}px`,
        }
      : undefined;

  const anyUploading = videos.some((v) => v.status === 'uploading');
  const activeImportsCount = videos.filter(
    (v) => v.status === 'processing' || v.status === 'uploading' || v.status === 'queued'
  ).length;
  const missingVideos = videos.filter(
    (v) =>
      v.uploadProgress === 100 &&
      v.status !== 'processing' &&
      v.status !== 'queued' &&
      (v.missingFiles?.length ?? 0) > 0
  );
  const missingArtifactsCount = missingVideos.length;
  const unsegmentedVideos = videos.filter(
    (v) =>
      v.uploadProgress === 100 &&
      (!v.hlsUrl || !v.ocrReady || !v.scenesReady) &&
      v.status !== 'processing' &&
      v.status !== 'queued'
  );
  const readyToProcessCount = unsegmentedVideos.length;

  return (
    <div className="flex flex-col flex-1 min-h-0 w-full">
      {/* Grid Toolbar & Control Strip */}
      <div className="flex flex-wrap items-center justify-between gap-3 pb-3 shrink-0">
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-2">
            <span className="font-semibold text-sm text-zinc-100">
              {sessionTitle || 'Synchronized Multi-View'}
            </span>
            {activeImportsCount > 0 && (
              <span className="text-xs font-mono px-2 py-0.5 rounded-full bg-brand-500/15 text-brand-300 border border-brand-500/30 flex items-center gap-1.5">
                <Loader2 className="w-3 h-3 animate-spin" />
                <span>
                  {activeImportsCount} {activeImportsCount === 1 ? 'import running' : 'imports running'}
                </span>
              </span>
            )}
          </div>

          <div className="h-4 w-px bg-zinc-800" />

          {/* Selection Controls */}
          <button
            type="button"
            onClick={handleSelectAll}
            className="text-xs text-zinc-400 hover:text-zinc-200 flex items-center gap-1.5 transition-colors"
          >
            {selectedIds.size === videos.length ? (
              <CheckSquare className="w-3.5 h-3.5 text-brand-400" />
            ) : (
              <Square className="w-3.5 h-3.5" />
            )}
            <span>
              {selectedIds.size > 0 ? `${selectedIds.size} selected` : 'Select All'}
            </span>
          </button>
        </div>

        {/* Action Buttons */}
        <div className="flex items-center gap-2">
          {onToggleAutoSolo && (
            <label
              htmlFor={autoSoloSwitchId}
              title={
                proximityIntervalsCount > 0
                  ? `Auto-Solo: automatically mute duplicate voices across ${proximityIntervalsCount} detected proximity intervals`
                  : 'Auto-Solo: automatically mute duplicate voices when multiple unmuted streams share overlapping speech'
              }
              className={`px-2.5 py-1.5 rounded-lg border text-xs flex items-center gap-1.5 cursor-pointer select-none transition-all ${
                autoSoloEnabled
                  ? 'bg-brand-500/15 text-brand-300 border-brand-500/40'
                  : 'bg-zinc-900 hover:bg-zinc-800 text-zinc-400 hover:text-zinc-200 border-zinc-800'
              }`}
            >
              <AudioLines className="w-3.5 h-3.5 shrink-0" />
              <span className="hidden sm:inline font-medium">Auto-Solo</span>
              {autoSoloEnabled && (proximityMutedIds?.size ?? 0) > 0 && (
                <span className="px-1.5 py-0.2 rounded-full bg-amber-500/20 text-amber-300 border border-amber-500/40 text-2xs font-mono">
                  -{proximityMutedIds?.size}
                </span>
              )}
              <input
                id={autoSoloSwitchId}
                type="checkbox"
                role="switch"
                checked={autoSoloEnabled}
                onChange={onToggleAutoSolo}
                className="auto-solo-switch ml-0.5"
                {...({ switch: '' } as React.InputHTMLAttributes<HTMLInputElement>)}
              />
            </label>
          )}

          <button
            type="button"
            onClick={handleMuteAll}
            className="px-2.5 py-1.5 rounded-lg bg-zinc-900 hover:bg-zinc-800 text-zinc-400 hover:text-zinc-200 border border-zinc-800 text-xs flex items-center gap-1.5 transition-all"
          >
            <VolumeX className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">Mute All</span>
          </button>

          {/* Re-ingest Missing Artifacts OR Trigger GPU Pipeline */}
          {missingArtifactsCount > 0 && !anyUploading ? (
            <button
              type="button"
              onClick={onReingestMissing}
              title="Re-ingest missing OCR, scene, thumbnail, or HLS files (skips existing files)"
              className="px-3 py-1.5 rounded-lg bg-amber-500 hover:bg-amber-400 text-zinc-950 text-xs font-bold flex items-center gap-1.5 shadow-lg shadow-amber-500/20 transition-colors"
            >
              <RefreshCw className="w-3.5 h-3.5 text-zinc-950" />
              <span>Reingest Missing ({missingArtifactsCount})</span>
            </button>
          ) : (
            readyToProcessCount > 0 &&
            !anyUploading && (
              <button
                type="button"
                onClick={() => onTriggerPipeline(unsegmentedVideos.map((v) => v.file_id || v.id))}
                className="px-3 py-1.5 rounded-lg bg-gradient-to-r from-brand-500 to-brand-400 hover:from-brand-400 hover:to-brand-300 text-zinc-950 text-xs font-bold flex items-center gap-1.5 shadow-lg shadow-brand-500/20 transition-all"
              >
                <Sparkles className="w-3.5 h-3.5 text-zinc-950" />
                <span>Process Pipeline ({readyToProcessCount})</span>
              </button>
            )
          )}

          <div className="h-4 w-px bg-zinc-800 hidden sm:block" />

          {/* Add more videos buttons */}
          <button
            type="button"
            aria-expanded={showYoutubePanel}
            aria-controls={youtubePanelId}
            onClick={() => setShowYoutubePanel((open) => !open)}
            className={`px-2.5 py-1.5 rounded-lg border text-xs flex items-center gap-1.5 transition-all ${
              showYoutubePanel
                ? 'bg-brand-500/20 text-brand-300 border-brand-500/40'
                : 'bg-zinc-800 hover:bg-zinc-700 text-zinc-200 border-zinc-700'
            }`}
          >
            <Link2 className="w-3.5 h-3.5 text-brand-400" />
            <span>YouTube URL</span>
          </button>

          <button
            type="button"
            onClick={onAddFilesClick}
            className="px-2.5 py-1.5 rounded-lg bg-zinc-800 hover:bg-zinc-700 text-zinc-200 border border-zinc-700 text-xs flex items-center gap-1.5 transition-all"
          >
            <Plus className="w-3.5 h-3.5 text-brand-400" />
            <span>Add Files</span>
          </button>

          <button
            type="button"
            onClick={onAddFolderClick}
            className="px-2.5 py-1.5 rounded-lg bg-zinc-800 hover:bg-zinc-700 text-zinc-200 border border-zinc-700 text-xs flex items-center gap-1.5 transition-all"
          >
            <FolderPlus className="w-3.5 h-3.5 text-amber-400" />
            <span className="hidden sm:inline">Upload Folder</span>
          </button>

          {onAddExistingClick && (
            <button
              type="button"
              onClick={onAddExistingClick}
              className="px-2.5 py-1.5 rounded-lg bg-zinc-800 hover:bg-zinc-700 text-zinc-200 border border-zinc-700 text-xs flex items-center gap-1.5 transition-all"
            >
              <Library className="w-3.5 h-3.5 text-emerald-400" />
              <span className="hidden sm:inline">From Library</span>
            </button>
          )}
        </div>
      </div>

      {showYoutubePanel && (
        <div id={youtubePanelId} className="mb-3 shrink-0">
          <YouTubeUrlForm
            compact
            label="Import another YouTube video into this grid"
            onSubmitUrl={async (url) => {
              await onIngestYoutubeUrl(url);
              setShowYoutubePanel(false);
            }}
          />
        </div>
      )}

      {/* Main Dynamically Scaled Grid Viewport */}
      <div
        ref={containerRef}
        onMouseDown={handleMouseDown}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        className={`relative flex-1 min-h-0 w-full rounded-2xl bg-zinc-950/60 border border-zinc-800/80 p-4 overflow-auto flex items-center justify-center select-none transition-colors ${
          isDragOverFiles ? 'border-brand-400 ring-2 ring-brand-500/30 bg-zinc-900/80' : ''
        }`}
      >
        {/* Dynamic Grid Container */}
        <div
          className="grid gap-4 w-full my-auto justify-center items-center content-center"
          style={{
            gridTemplateColumns: `repeat(${gridLayout.columns}, minmax(0, 1fr))`,
            maxWidth: `${gridLayout.columns * gridLayout.itemWidth + (gridLayout.columns - 1) * 16}px`,
          }}
        >
          {videos.map((video) => (
            <VideoCard
              key={video.id}
              video={video}
              isSelected={selectedIds.has(video.id)}
              width={gridLayout.itemWidth}
              height={gridLayout.itemHeight}
              masterTime={masterTime}
              isPlaying={isPlaying}
              seekVersion={seekVersion}
              isAudioMaster={video.id === audioMasterId}
              isProximityMuted={proximityMutedIds?.has(video.id) ?? false}
              onRegisterClock={onRegisterAudioClock}
              onToggleAudio={() => handleToggleCardAudio(video.id)}
              onToggleSelect={(e) => handleToggleCardSelect(video.id, e)}
              onInspectOcr={() => onInspectOcr(video)}
              onDelete={() => onDeleteVideo(video)}
            />
          ))}
        </div>

        {/* Marquee Selection Box */}
        {isDragging && hasDragged && marqueeStyle && (
          <div
            style={marqueeStyle}
            className="marquee-selection-box absolute pointer-events-none border-2 border-brand-400 bg-brand-500/15 rounded-lg z-50 transition-none"
          />
        )}

        {/* Drag and Drop Overlay */}
        {isDragOverFiles && (
          <div className="absolute inset-0 z-50 bg-zinc-950/90 backdrop-blur-sm border-2 border-dashed border-brand-400 rounded-2xl flex flex-col items-center justify-center gap-2 pointer-events-none">
            <FolderPlus className="w-12 h-12 text-brand-400 animate-bounce" />
            <h3 className="text-lg font-bold text-white">Drop to Add Perspective Videos</h3>
            <p className="text-xs text-zinc-400">Folder structures will be preserved automatically</p>
          </div>
        )}
      </div>

      {/* Grid Status Hint / Marquee Instructions */}
      <div className="pt-2 flex items-center justify-between text-2xs text-zinc-500 shrink-0">
        <span>Click or drag-select streams to isolate their audio and mute all others</span>
      </div>
    </div>
  );
};
