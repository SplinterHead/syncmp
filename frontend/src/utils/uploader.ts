import { UploadItem } from '../types';

export interface UploadProgressUpdate {
  bytesUploaded: number;
  totalBytes: number;
  progress: number;
  speedBytesPerSec: number;
}

export function uploadFileWithProgress(
  item: UploadItem,
  onProgress: (update: UploadProgressUpdate) => void,
  onSuccess: (data?: any) => void,
  onError: (errorMessage: string) => void
): () => void {
  const xhr = new XMLHttpRequest();
  const formData = new FormData();
  formData.append('file', item.file);
  if (item.relativePath && item.relativePath !== item.file.name) {
    formData.append('relative_path', item.relativePath);
  }
  if (item.sessionId) {
    formData.append('session_id', item.sessionId);
  }

  let lastTime = performance.now();
  let lastLoaded = 0;

  xhr.upload.addEventListener('progress', (event) => {
    if (event.lengthComputable) {
      const currentTime = performance.now();
      const timeDeltaSec = (currentTime - lastTime) / 1000;
      let speedBytesPerSec = 0;

      if (timeDeltaSec >= 0.25) {
        speedBytesPerSec = (event.loaded - lastLoaded) / timeDeltaSec;
        lastLoaded = event.loaded;
        lastTime = currentTime;
      }

      const progress = Math.min(100, Math.round((event.loaded / event.total) * 100));
      onProgress({
        bytesUploaded: event.loaded,
        totalBytes: event.total,
        progress,
        speedBytesPerSec,
      });
    }
  });

  xhr.addEventListener('load', () => {
    if (xhr.status >= 200 && xhr.status < 300) {
      let data;
      try {
        data = JSON.parse(xhr.responseText);
      } catch {}
      onSuccess(data);
    } else {
      let detail = `Server responded with ${xhr.status}`;
      try {
        const body = JSON.parse(xhr.responseText);
        if (body.detail) detail = body.detail;
      } catch {
        // Fall back to default
      }
      onError(detail);
    }
  });

  xhr.addEventListener('error', () => {
    onError('Network error occurred during upload.');
  });

  xhr.addEventListener('abort', () => {
    onError('Upload was cancelled.');
  });

  xhr.open('POST', '/api/uploads');
  xhr.send(formData);

  return () => {
    xhr.abort();
  };
}

export function formatBytes(bytes: number, decimals = 1): string {
  if (bytes === 0) return '0 B';
  const k = 1024;
  const dm = decimals < 0 ? 0 : decimals;
  const sizes = ['B', 'KB', 'MB', 'GB', 'TB'];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return `${parseFloat((bytes / Math.pow(k, i)).toFixed(dm))} ${sizes[i]}`;
}

export function formatSpeed(bytesPerSec: number): string {
  if (!bytesPerSec || bytesPerSec <= 0) return '';
  return `${formatBytes(bytesPerSec)}/s`;
}

