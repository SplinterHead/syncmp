import React, { useEffect, useId, useRef, useState } from 'react';
import { X, ScanText, GitCompare, Loader2, AlertCircle } from 'lucide-react';
import { VideoOCRInspectionResponse } from '../types';
import { formatTimestamp } from './MasterControls';

interface OcrInspectorDialogProps {
  fileId: string | null;
  videoTitle?: string;
  onClose: () => void;
}

export const OcrInspectorDialog: React.FC<OcrInspectorDialogProps> = ({
  fileId,
  videoTitle,
  onClose,
}) => {
  const titleId = useId();
  const dialogRef = useRef<HTMLDialogElement>(null);
  const [data, setData] = useState<VideoOCRInspectionResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Open/close native <dialog> via showModal() / close()
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (fileId && !dialog.open) {
      dialog.showModal();
    } else if (!fileId && dialog.open) {
      dialog.close();
    }
  }, [fileId]);

  // Progressive fallback for light-dismiss when dialog closedby="any" is unsupported
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog || 'closedBy' in HTMLDialogElement.prototype) return;

    let pressedOutside = false;
    const isOutside = (e: PointerEvent) => {
      const r = dialog.getBoundingClientRect();
      return (
        e.clientX < r.left ||
        e.clientX > r.right ||
        e.clientY < r.top ||
        e.clientY > r.bottom
      );
    };

    const onDown = (e: PointerEvent) => {
      pressedOutside = isOutside(e);
    };
    const onUp = (e: PointerEvent) => {
      if (pressedOutside && isOutside(e)) {
        dialog.close();
      }
      pressedOutside = false;
    };

    dialog.addEventListener('pointerdown', onDown);
    dialog.addEventListener('pointerup', onUp);
    return () => {
      dialog.removeEventListener('pointerdown', onDown);
      dialog.removeEventListener('pointerup', onUp);
    };
  }, []);

  // Fetch OCR inspection payload whenever fileId opens
  useEffect(() => {
    if (!fileId) {
      setData(null);
      setError(null);
      return;
    }

    let cancelled = false;
    setLoading(true);
    setError(null);

    fetch(`/api/sync/ocr/${encodeURIComponent(fileId)}`)
      .then(async (res) => {
        const body = await res.json().catch(() => null);
        if (!res.ok) {
          throw new Error(body?.detail || `Failed to load OCR records (${res.status}).`);
        }
        return body as VideoOCRInspectionResponse;
      })
      .then((payload) => {
        if (!cancelled) setData(payload);
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Unable to fetch OCR records.');
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [fileId]);

  return (
    <dialog
      ref={dialogRef}
      closedby="any"
      aria-labelledby={titleId}
      onClose={() => {
        if (dialogRef.current) {
          dialogRef.current.returnValue = '';
        }
        onClose();
      }}
      className="ocr-inspector-dialog m-auto rounded-2xl border border-zinc-800 bg-zinc-950 text-zinc-100 p-0 shadow-2xl overflow-hidden open:flex open:flex-col"
    >
      {/* Header */}
      <div className="flex items-center justify-between gap-3 px-5 py-4 border-b border-zinc-800 bg-zinc-900/70 shrink-0">
        <div className="min-w-0 flex items-center gap-2.5">
          <ScanText aria-hidden="true" className="w-5 h-5 text-emerald-400 shrink-0" />
          <div className="min-w-0">
            <h2 id={titleId} className="text-sm font-bold text-white truncate">
              OCR Records &amp; Sync Anchors
            </h2>
            {videoTitle && (
              <p className="text-xs text-zinc-400 truncate font-mono">{videoTitle}</p>
            )}
          </div>
        </div>

        <button
          type="button"
          autoFocus
          aria-label="Close OCR inspector"
          onClick={() => dialogRef.current?.close()}
          className="p-1.5 rounded-lg bg-zinc-800 hover:bg-zinc-700 text-zinc-300 hover:text-white border border-zinc-700 transition-colors"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      {/* Scrollable Body */}
      <div className="p-5 overflow-y-auto space-y-5 flex-1">
        {loading && (
          <div className="flex items-center justify-center py-12 gap-2 text-sm text-zinc-400">
            <Loader2 className="w-4 h-4 animate-spin text-brand-400" />
            <span>Loading extracted OCR records...</span>
          </div>
        )}

        {error && (
          <div className="rounded-xl border border-red-900/60 bg-red-950/40 p-4 text-xs text-red-300 flex items-center gap-2">
            <AlertCircle aria-hidden="true" className="w-4 h-4 text-red-400 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {data && (
          <>
            {/* Summary Metrics */}
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
              <div className="rounded-lg bg-zinc-900 border border-zinc-800 p-2.5">
                <div className="text-2xs uppercase tracking-wider text-zinc-500">Sync Offset</div>
                <div className="text-sm font-mono font-bold text-brand-400">
                  {data.sync_entry
                    ? data.sync_entry.sync_status === 'synced'
                      ? `+${data.sync_entry.offset_seconds.toFixed(1)}s`
                      : data.sync_entry.sync_status
                    : 'pending'}
                </div>
              </div>
              <div className="rounded-lg bg-zinc-900 border border-zinc-800 p-2.5">
                <div className="text-2xs uppercase tracking-wider text-zinc-500">Confidence</div>
                <div className="text-sm font-mono font-bold text-zinc-100">
                  {data.sync_entry ? `${Math.round(data.sync_entry.confidence * 100)}%` : '0%'}
                </div>
              </div>
              <div className="rounded-lg bg-zinc-900 border border-zinc-800 p-2.5">
                <div className="text-2xs uppercase tracking-wider text-zinc-500">Frames OCR&apos;d</div>
                <div className="text-sm font-mono font-bold text-zinc-100">
                  {data.ocr.frames_ocr_processed} / {data.ocr.frames_sampled}
                </div>
              </div>
              <div className="rounded-lg bg-zinc-900 border border-zinc-800 p-2.5">
                <div className="text-2xs uppercase tracking-wider text-zinc-500">Extracted Lines</div>
                <div className="text-sm font-mono font-bold text-emerald-400">
                  {data.ocr.total_events}
                </div>
              </div>
            </div>

            {/* Scene Cuts Breakdown */}
            {data.sync_entry?.segments && data.sync_entry.segments.length > 0 && (
              <section className="space-y-2">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
                  Scene Segments ({data.sync_entry.segments.length})
                </h3>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5 max-h-36 overflow-y-auto pr-1">
                  {data.sync_entry.segments.map((seg) => (
                    <div
                      key={seg.scene_id}
                      className="rounded-lg bg-zinc-900/70 border border-zinc-800 px-3 py-2 text-2xs font-mono flex items-center justify-between gap-2"
                    >
                      <span className="text-zinc-300">
                        Cut #{seg.index + 1}: {formatTimestamp(seg.src_start)}–
                        {formatTimestamp(seg.src_end)}
                      </span>
                      <span
                        className={
                          seg.sync_status === 'synced'
                            ? 'text-emerald-400'
                            : seg.sync_status === 'estimated'
                            ? 'text-sky-400'
                            : 'text-zinc-500'
                        }
                      >
                        {seg.sync_status === 'unmatched'
                          ? 'unmatched'
                          : `T ${formatTimestamp(seg.global_start)}–${formatTimestamp(seg.global_end)}`}
                      </span>
                    </div>
                  ))}
                </div>
              </section>
            )}

            {/* Cross-Video Anchors */}
            <section className="space-y-2">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-400 flex items-center gap-1.5">
                <GitCompare className="w-3.5 h-3.5 text-brand-400" />
                Matched Cross-Video Anchors ({data.anchors.length})
              </h3>
              {data.anchors.length === 0 ? (
                <p className="text-xs text-zinc-500 bg-zinc-900/50 border border-zinc-800/70 rounded-lg p-3">
                  No matched cross-stream OCR anchors yet. Process at least 2 videos.
                </p>
              ) : (
                <div className="space-y-1.5 max-h-44 overflow-y-auto pr-1">
                  {data.anchors.map((a, idx) => (
                    <div
                      key={`${a.time_a_seconds}-${a.time_b_seconds}-${idx}`}
                      className="rounded-lg bg-zinc-900/80 border border-zinc-800 px-3 py-2 text-xs space-y-1"
                    >
                      <div className="flex items-center justify-between gap-2 font-mono text-2xs text-zinc-400">
                        <span>
                          A @ {formatTimestamp(a.time_a_seconds)} ↔ B @ {formatTimestamp(a.time_b_seconds)}
                        </span>
                        <span className="text-brand-400">
                          Δ {a.offset_ab_seconds >= 0 ? '+' : ''}
                          {a.offset_ab_seconds.toFixed(1)}s ({Math.round(a.similarity * 100)}%)
                        </span>
                      </div>
                      <p className="text-zinc-200 break-words">{a.text_a}</p>
                    </div>
                  ))}
                </div>
              )}
            </section>

            {/* Raw OCR Events */}
            <section className="space-y-2">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
                Extracted Chat / Event Records ({data.ocr.events.length})
              </h3>
              {data.ocr.events.length === 0 ? (
                <p className="text-xs text-zinc-500 bg-zinc-900/50 border border-zinc-800/70 rounded-lg p-3">
                  EasyOCR detected 0 readable lines in the bottom-left crop region.
                </p>
              ) : (
                <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 divide-y divide-zinc-800/70 max-h-72 overflow-y-auto">
                  {data.ocr.events.map((ev, idx) => (
                    <div
                      key={`${ev.timestamp_seconds}-${idx}`}
                      className="px-3 py-2 text-xs flex items-start gap-3"
                    >
                      <span className="font-mono text-2xs text-zinc-400 shrink-0 pt-0.5">
                        {formatTimestamp(ev.timestamp_seconds)}
                      </span>
                      {ev.scene_id && (
                        <span className="font-mono text-2xs px-1.5 py-0.5 rounded bg-sky-500/15 text-sky-300 border border-sky-500/30 shrink-0">
                          {ev.scene_id.split(':').pop()}
                        </span>
                      )}
                      <span className="flex-1 text-zinc-200 break-words">{ev.text}</span>
                      <div className="flex items-center gap-1.5 shrink-0">
                        {ev.is_anchor_candidate && (
                          <span className="text-2xs px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 font-medium">
                            Anchor
                          </span>
                        )}
                        <span className="font-mono text-2xs text-zinc-500">
                          {Math.round(ev.confidence * 100)}%
                        </span>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </section>
          </>
        )}
      </div>
    </dialog>
  );
};

