import React from 'react';
import { Film, HardDrive, RefreshCw, Folder } from 'lucide-react';
import { UploadedFileInfo } from '../types';
import { formatBytes } from '../utils/uploader';

interface ExistingUploadsProps {
  files: UploadedFileInfo[];
  totalBytes: number;
  isLoading: boolean;
  onRefresh: () => void;
}

export const ExistingUploads: React.FC<ExistingUploadsProps> = ({
  files,
  totalBytes,
  isLoading,
  onRefresh,
}) => {
  return (
    <div className="bg-zinc-900/60 border border-zinc-800 rounded-xl overflow-hidden shadow-xl">
      <div className="p-4 border-b border-zinc-800 bg-zinc-900/90 flex items-center justify-between">
        <div className="flex items-center gap-2">
          <HardDrive className="w-5 h-5 text-brand-400" />
          <h4 className="font-semibold text-zinc-100">Ingested Videos</h4>
          <span className="text-xs px-2 py-0.5 rounded-full bg-zinc-800 text-zinc-300 font-mono">
            {files.length} {files.length === 1 ? 'file' : 'files'} • {formatBytes(totalBytes)}
          </span>
        </div>

        <button
          onClick={onRefresh}
          disabled={isLoading}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium text-zinc-300 bg-zinc-800 hover:bg-zinc-700 hover:text-white transition disabled:opacity-50"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${isLoading ? 'animate-spin' : ''}`} />
          Refresh
        </button>
      </div>

      {files.length === 0 ? (
        <div className="p-8 text-center text-zinc-500">
          <Film className="w-10 h-10 mx-auto mb-2 opacity-30" />
          <p className="text-sm">No videos uploaded yet.</p>
          <p className="text-xs text-zinc-600 mt-1">
            Drop your multi-perspective Minecraft video files or folders above to begin.
          </p>
        </div>
      ) : (
        <div className="divide-y divide-zinc-800/40 max-h-80 overflow-y-auto">
          {files.map((file) => {
            const hasDirectory = file.relative_path.includes('/');
            return (
              <div
                key={file.file_id}
                className="p-3.5 hover:bg-zinc-800/30 transition flex items-center justify-between gap-3 text-sm"
              >
                <div className="flex items-center gap-3 min-w-0">
                  <div className="p-2 rounded-lg bg-zinc-800 text-brand-400 flex-shrink-0">
                    {hasDirectory ? (
                      <Folder className="w-4 h-4 text-amber-400" />
                    ) : (
                      <Film className="w-4 h-4" />
                    )}
                  </div>
                  <div className="min-w-0">
                    <p className="font-medium text-zinc-200 truncate">{file.filename}</p>
                    {hasDirectory && (
                      <p className="text-xs text-zinc-400 truncate">{file.relative_path}</p>
                    )}
                  </div>
                </div>

                <div className="text-right flex-shrink-0 font-mono text-xs text-zinc-400">
                  {formatBytes(file.size_bytes)}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};

