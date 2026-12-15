import React, { useEffect, useId, useRef } from 'react';
import { Trash2 } from 'lucide-react';
import { UnifiedVideo } from '../types';

interface DeleteVideoDialogProps {
  video: UnifiedVideo | null;
  onConfirm: (video: UnifiedVideo) => void;
  onCancel: () => void;
}

export const DeleteVideoDialog: React.FC<DeleteVideoDialogProps> = ({
  video,
  onConfirm,
  onCancel,
}) => {
  const titleId = useId();
  const dialogRef = useRef<HTMLDialogElement>(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (video) {
      if (!dialog.open) {
        dialog.returnValue = '';
        dialog.showModal();
      }
    } else if (dialog.open) {
      dialog.returnValue = '';
      dialog.close();
    }
  }, [video]);

  // Light-dismiss fallback for browsers without native `closedby="any"` support (Safari)
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog || 'closedBy' in HTMLDialogElement.prototype) return;

    const isOutside = (e: PointerEvent) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };

    let pressedOutside = false;
    const onPointerDown = (e: PointerEvent) => {
      pressedOutside = isOutside(e);
    };
    const onPointerUp = (e: PointerEvent) => {
      if (pressedOutside && isOutside(e)) {
        dialog.returnValue = '';
        dialog.close();
      }
      pressedOutside = false;
    };

    dialog.addEventListener('pointerdown', onPointerDown);
    dialog.addEventListener('pointerup', onPointerUp);
    return () => {
      dialog.removeEventListener('pointerdown', onPointerDown);
      dialog.removeEventListener('pointerup', onPointerUp);
    };
  }, []);

  const handleClose = () => {
    const dialog = dialogRef.current;
    const action = dialog?.returnValue ?? '';
    if (dialog) {
      dialog.returnValue = '';
    }
    if (action === 'delete' && video) {
      onConfirm(video);
    } else {
      onCancel();
    }
  };

  return (
    <dialog
      ref={dialogRef}
      closedby="any"
      aria-labelledby={titleId}
      onClose={handleClose}
      className="confirm-dialog m-auto rounded-2xl border border-zinc-800 bg-zinc-950 text-zinc-100 p-0 shadow-2xl overflow-hidden open:flex open:flex-col"
    >
      <div className="p-5 space-y-4">
        <div className="flex items-start gap-3">
          <div className="p-2.5 rounded-xl bg-red-500/10 border border-red-500/30 text-red-400 shrink-0">
            <Trash2 aria-hidden="true" className="w-5 h-5" />
          </div>
          <div className="min-w-0 space-y-1.5">
            <h2 id={titleId} className="text-base font-bold text-white">
              Delete Video?
            </h2>
            {video && (
              <p className="text-xs font-mono text-zinc-300 truncate" title={video.filename}>
                {video.filename}
              </p>
            )}
            <p className="text-xs text-zinc-400 leading-relaxed">
              This stops any active download or processing and permanently deletes the video,
              JSON records, thumbnail, and HLS stream files.
            </p>
          </div>
        </div>

        <form method="dialog" className="flex items-center justify-end gap-2 pt-1">
          <button
            type="submit"
            value="cancel"
            autoFocus
            className="px-3.5 py-2 rounded-lg bg-zinc-800 hover:bg-zinc-700 text-zinc-200 border border-zinc-700 text-xs font-medium transition-colors"
          >
            Cancel
          </button>
          <button
            type="submit"
            value="delete"
            className="px-3.5 py-2 rounded-lg bg-red-600 hover:bg-red-500 text-white border border-red-500 text-xs font-semibold transition-colors"
          >
            Delete Video
          </button>
        </form>
      </div>
    </dialog>
  );
};
