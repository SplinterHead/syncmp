import React, { useRef, useState } from 'react';
import { UploadCloud, FolderUp, Film, Layers } from 'lucide-react';
import { getFilesFromDataTransfer, getFilesFromInput, ScannedFile } from '../utils/fileTree';

interface DropZoneProps {
  onFilesSelected: (files: ScannedFile[]) => void;
  disabled?: boolean;
}

export const DropZone: React.FC<DropZoneProps> = ({ onFilesSelected, disabled }) => {
  const [isDragOver, setIsDragOver] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const folderInputRef = useRef<HTMLInputElement>(null);

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    if (!disabled) setIsDragOver(true);
  };

  const handleDragLeave = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragOver(false);
  };

  const handleDrop = async (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragOver(false);
    if (disabled) return;

    if (e.dataTransfer) {
      const scanned = await getFilesFromDataTransfer(e.dataTransfer);
      if (scanned.length > 0) {
        onFilesSelected(scanned);
      }
    }
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      const scanned = getFilesFromInput(e.target.files);
      if (scanned.length > 0) {
        onFilesSelected(scanned);
      }
      e.target.value = '';
    }
  };

  return (
    <div
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
      className={`relative border-2 border-dashed rounded-xl p-8 transition-colors duration-200 text-center ${
        isDragOver
          ? 'border-brand-500 bg-brand-500/10'
          : 'border-zinc-800 bg-zinc-900/50 hover:border-zinc-700 hover:bg-zinc-900/80'
      } ${disabled ? 'opacity-50 cursor-not-allowed' : 'cursor-pointer'}`}
    >
      <input
        type="file"
        ref={fileInputRef}
        onChange={handleFileChange}
        multiple
        accept=".mp4,.mov,.mkv,.webm,.avi"
        className="hidden"
        disabled={disabled}
      />
      <input
        type="file"
        ref={folderInputRef}
        onChange={handleFileChange}
        // @ts-expect-error webkitdirectory is standard across Chromium, WebKit, Gecko
        webkitdirectory=""
        directory=""
        multiple
        className="hidden"
        disabled={disabled}
      />

      <div className="flex flex-col items-center justify-center space-y-4">
        <div className="w-16 h-16 rounded-2xl bg-zinc-800/80 border border-zinc-700/50 flex items-center justify-center text-brand-500 shadow-lg shadow-black/50">
          {isDragOver ? (
            <Layers className="w-8 h-8 animate-pulse text-brand-400" />
          ) : (
            <UploadCloud className="w-8 h-8" />
          )}
        </div>

        <div className="space-y-1">
          <h3 className="text-lg font-medium text-zinc-100">
            Drag & Drop video files or an entire folder
          </h3>
          <p className="text-sm text-zinc-400">
            Upload multi-cam recordings or POV directories directly into the processing pipeline
          </p>
        </div>

        <div className="flex flex-wrap items-center justify-center gap-3 pt-2">
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              fileInputRef.current?.click();
            }}
            disabled={disabled}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-zinc-800 hover:bg-zinc-700 text-zinc-100 text-sm font-medium transition border border-zinc-700/80 hover:border-zinc-600 focus:outline-none focus:ring-2 focus:ring-brand-500/50"
          >
            <Film className="w-4 h-4 text-brand-400" />
            Select Files
          </button>

          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              folderInputRef.current?.click();
            }}
            disabled={disabled}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-zinc-800 hover:bg-zinc-700 text-zinc-100 text-sm font-medium transition border border-zinc-700/80 hover:border-zinc-600 focus:outline-none focus:ring-2 focus:ring-brand-500/50"
          >
            <FolderUp className="w-4 h-4 text-brand-400" />
            Select Folder
          </button>
        </div>

        <div className="text-xs text-zinc-500 pt-2 flex items-center gap-2">
          <span>Supported: MP4, MOV, MKV, WEBM, AVI</span>
          <span>•</span>
          <span>Preserves folder hierarchies</span>
        </div>
      </div>
    </div>
  );
};

