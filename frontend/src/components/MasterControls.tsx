import React from 'react';
import { Play, Pause, RotateCcw, RotateCw } from 'lucide-react';

interface MasterControlsProps {
  isPlaying: boolean;
  currentTime: number;
  duration: number;
  disabled?: boolean;
  onTogglePlayPause: () => void;
  onSeekBy: (deltaSeconds: number) => void;
  onSeekTo: (timeSeconds: number) => void;
}

export function formatTimestamp(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return '00:00';
  const totalSec = Math.floor(seconds);
  const hrs = Math.floor(totalSec / 3600);
  const mins = Math.floor((totalSec % 3600) / 60);
  const secs = totalSec % 60;
  const pad = (n: number) => n.toString().padStart(2, '0');
  if (hrs > 0) {
    return `${hrs}:${pad(mins)}:${pad(secs)}`;
  }
  return `${pad(mins)}:${pad(secs)}`;
}

export const MasterControls: React.FC<MasterControlsProps> = ({
  isPlaying,
  currentTime,
  duration,
  disabled = false,
  onTogglePlayPause,
  onSeekBy,
  onSeekTo,
}) => {
  const safeDuration = duration > 0 ? duration : 0;
  const clampedTime = Math.max(0, Math.min(currentTime, safeDuration));
  const progressPercent = safeDuration > 0 ? (clampedTime / safeDuration) * 100 : 0;

  return (
    <section
      aria-label="Master media playback controls"
      className="w-full border-b border-zinc-800/80 bg-zinc-900/80 backdrop-blur-md sticky top-16 z-40"
    >
      <div className="master-controls-inner mx-auto px-4 py-2.5 flex flex-col items-center gap-1.5">
        <div className="flex items-center justify-center gap-3">
          {/* Rewind 10s */}
          <button
            type="button"
            disabled={disabled}
            onClick={() => onSeekBy(-10)}
            aria-label="Rewind 10 seconds"
            title="Rewind 10s"
            className="group flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-zinc-800/90 hover:bg-zinc-700 disabled:opacity-40 disabled:cursor-not-allowed text-zinc-200 border border-zinc-700/80 text-xs font-medium transition-colors"
          >
            <RotateCcw className="w-3.5 h-3.5 text-zinc-300 group-hover:text-white" />
            <span className="font-mono text-2xs">-10s</span>
          </button>

          {/* Play / Pause */}
          <button
            type="button"
            disabled={disabled}
            onClick={onTogglePlayPause}
            aria-label={isPlaying ? 'Pause master timeline' : 'Play master timeline'}
            title={isPlaying ? 'Pause' : 'Play'}
            className="flex items-center justify-center w-9 h-9 rounded-full bg-brand-500 hover:bg-brand-400 disabled:opacity-40 disabled:cursor-not-allowed text-zinc-950 shadow-lg shadow-brand-500/25 transition-colors"
          >
            {isPlaying ? (
              <Pause className="w-4 h-4 fill-current" />
            ) : (
              <Play className="w-4 h-4 fill-current translate-x-px" />
            )}
          </button>

          {/* Forward 30s */}
          <button
            type="button"
            disabled={disabled}
            onClick={() => onSeekBy(30)}
            aria-label="Forward 30 seconds"
            title="Forward 30s"
            className="group flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-zinc-800/90 hover:bg-zinc-700 disabled:opacity-40 disabled:cursor-not-allowed text-zinc-200 border border-zinc-700/80 text-xs font-medium transition-colors"
          >
            <span className="font-mono text-2xs">+30s</span>
            <RotateCw className="w-3.5 h-3.5 text-zinc-300 group-hover:text-white" />
          </button>
        </div>

        {/* Centered Scrobbler Bar (60% page width) */}
        <div className="w-full flex items-center gap-3">
          <span className="font-mono text-2xs text-zinc-200 tabular-nums w-14 text-right shrink-0">
            {formatTimestamp(clampedTime)}
          </span>

          <label htmlFor="master-timeline-scrobbler" className="sr-only">
            Master timeline scrobbler
          </label>
          <input
            id="master-timeline-scrobbler"
            type="range"
            min={0}
            max={safeDuration > 0 ? safeDuration : 100}
            step={0.1}
            value={safeDuration > 0 ? clampedTime : 0}
            disabled={disabled || safeDuration <= 0}
            aria-valuetext={`${formatTimestamp(clampedTime)} of ${formatTimestamp(safeDuration)}`}
            onChange={(e) => onSeekTo(parseFloat(e.target.value))}
            style={{ '--slider-progress': `${progressPercent}%` } as React.CSSProperties}
            className="master-scrobbler flex-1"
          />

          <span className="font-mono text-2xs text-zinc-400 tabular-nums w-14 shrink-0">
            {safeDuration > 0 ? formatTimestamp(safeDuration) : '--:--'}
          </span>
        </div>

        <p className="text-2xs font-mono text-zinc-500">
          Space: Play/Pause · ←/→: ±30s
        </p>
      </div>
    </section>
  );
};

