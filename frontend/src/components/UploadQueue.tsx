import React from 'react';
import { CheckCircle2, AlertCircle, X, Loader2, Clock, Trash2 } from 'lucide-react';
import { UploadItem } from '../types';
import { formatBytes, formatSpeed } from '../utils/uploader';

interface UploadQueueProps {
  items: UploadItem[];
  onCancelItem: (id: string) => void;
  onClearCompleted: () => void;
  onCancelAll: () => void;
}

export const UploadQueue: React.FC<UploadQueueProps> = ({
  items,
  onCancelItem,
  onClearCompleted,
  onCancelAll,
}) => {
  if (items.length === 0) return null;

  const totalBytes = items.reduce((sum, item) => sum + item.totalBytes, 0);
  const totalUploaded = items.reduce((sum, item) => sum + item.bytesUploaded, 0);
  const overallProgress = totalBytes > 0 ? Math.round((totalUploaded / totalBytes) * 100) : 0;
  const isUploadingAny = items.some((item) => item.status === 'uploading');
  const completedCount = items.filter((item) => item.status === 'completed').length;

  return (
    <div className="bg-zinc-900/70 border border-zinc-800 rounded-xl overflow-hidden shadow-xl">
      {/* Header & Global Stats */}
      <div className="p-4 border-b border-zinc-800/80 bg-zinc-900/90 flex flex-wrap items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <h4 className="font-semibold text-zinc-100">Upload Queue</h4>
            <span className="text-xs px-2 py-0.5 rounded-full bg-zinc-800 text-zinc-300 font-mono">
              {completedCount}/{items.length} completed
            </span>
          </div>
          <p className="text-xs text-zinc-400 mt-1">
            {formatBytes(totalUploaded)} of {formatBytes(totalBytes)} ({overallProgress}%)
          </p>
        </div>

        <div className="flex items-center gap-2">
          {completedCount > 0 && (
            <button
              onClick={onClearCompleted}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium text-zinc-300 bg-zinc-800/80 hover:bg-zinc-700/80 hover:text-white transition"
            >
              <Trash2 className="w-3.5 h-3.5" />
              Clear Completed
            </button>
          )}
          {isUploadingAny && (
            <button
              onClick={onCancelAll}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium text-red-300 bg-red-950/40 hover:bg-red-900/60 border border-red-800/40 transition"
            >
              <X className="w-3.5 h-3.5" />
              Cancel All
            </button>
          )}
        </div>
      </div>

      {/* Global Progress Bar */}
      <div className="w-full bg-zinc-800 h-1.5 overflow-hidden">
        <div
          className="bg-brand-500 h-full transition-all duration-300"
          style={{ width: `${overallProgress}%` }}
        />
      </div>

      {/* Item List */}
      <div className="divide-y divide-zinc-800/50 max-h-96 overflow-y-auto">
        {items.map((item) => {
          const isDone = item.status === 'completed';
          const isError = item.status === 'error';
          const isUploading = item.status === 'uploading';
          const isQueued = item.status === 'queued';

          return (
            <div key={item.id} className="p-3.5 hover:bg-zinc-800/30 transition flex items-center gap-3">
              {/* Status Icon */}
              <div className="flex-shrink-0">
                {isDone && <CheckCircle2 className="w-5 h-5 text-brand-500" />}
                {isError && <AlertCircle className="w-5 h-5 text-red-500" />}
                {isUploading && <Loader2 className="w-5 h-5 text-brand-400 animate-spin" />}
                {isQueued && <Clock className="w-5 h-5 text-zinc-500" />}
              </div>

              {/* Item Info & Progress */}
              <div className="flex-1 min-w-0">
                <div className="flex items-center justify-between gap-2 mb-1">
                  <span
                    className="text-sm font-medium text-zinc-200 truncate"
                    title={item.relativePath}
                  >
                    {item.relativePath}
                  </span>
                  <div className="flex items-center gap-2 flex-shrink-0 text-xs">
                    {isUploading && item.speedBytesPerSec ? (
                      <span className="text-zinc-400 font-mono">
                        {formatSpeed(item.speedBytesPerSec)}
                      </span>
                    ) : null}
                    <span className="text-zinc-400 font-mono">
                      {formatBytes(item.bytesUploaded)} / {formatBytes(item.totalBytes)}
                    </span>
                    <span className="font-semibold text-zinc-300 min-w-10 text-right font-mono">
                      {item.progress}%
                    </span>
                  </div>
                </div>

                {/* Progress bar */}
                <div className="w-full bg-zinc-800 rounded-full h-1.5 overflow-hidden">
                  <div
                    className={`h-full transition-all duration-200 ${
                      isDone
                        ? 'bg-brand-500'
                        : isError
                        ? 'bg-red-500'
                        : 'bg-brand-400'
                    }`}
                    style={{ width: `${item.progress}%` }}
                  />
                </div>

                {/* Error message */}
                {isError && item.errorMessage && (
                  <p className="text-xs text-red-400 mt-1 truncate">{item.errorMessage}</p>
                )}
              </div>

              {/* Action */}
              {(isUploading || isQueued) && (
                <button
                  onClick={() => onCancelItem(item.id)}
                  title="Cancel upload"
                  className="p-1 rounded-md text-zinc-500 hover:text-zinc-200 hover:bg-zinc-800 transition"
                >
                  <X className="w-4 h-4" />
                </button>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
};

