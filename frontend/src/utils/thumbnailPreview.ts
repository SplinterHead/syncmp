/**
 * Fast client-side video thumbnail generator for instantaneous UI feedback
 * before server-side FFmpeg pipeline finishes.
 */
export function generateClientThumbnail(file: File): Promise<string | null> {
  return new Promise((resolve) => {
    try {
      const video = document.createElement('video');
      video.preload = 'metadata';
      video.muted = true;
      video.playsInline = true;

      const objectUrl = URL.createObjectURL(file);
      video.src = objectUrl;

      let hasResolved = false;

      const cleanup = () => {
        if (!hasResolved) {
          hasResolved = true;
          URL.revokeObjectURL(objectUrl);
        }
      };

      // Timeout safety: resolve null if video cannot be decoded quickly
      const timer = setTimeout(() => {
        cleanup();
        resolve(null);
      }, 2000);

      video.onloadedmetadata = () => {
        video.currentTime = Math.min(0.5, video.duration > 0 ? video.duration / 4 : 0);
      };

      video.onseeked = () => {
        clearTimeout(timer);
        try {
          const canvas = document.createElement('canvas');
          canvas.width = 480;
          canvas.height = 270;
          const ctx = canvas.getContext('2d');
          if (ctx) {
            ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
            const dataUrl = canvas.toDataURL('image/jpeg', 0.75);
            cleanup();
            resolve(dataUrl);
            return;
          }
        } catch {
          // Fall through
        }
        cleanup();
        resolve(null);
      };

      video.onerror = () => {
        clearTimeout(timer);
        cleanup();
        resolve(null);
      };
    } catch {
      resolve(null);
    }
  });
}

