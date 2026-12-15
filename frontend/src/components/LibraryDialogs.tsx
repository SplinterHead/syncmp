import React, { useEffect, useId, useRef, useState } from 'react';
import { FolderPlus, Film, Trash2, Check, Library, X } from 'lucide-react';
import { LibraryFolder, LibrarySession, UploadedFileInfo } from '../types';

function useModalDialog(
  isOpen: boolean,
  dialogRef: React.RefObject<HTMLDialogElement | null>
) {
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (isOpen) {
      if (!dialog.open) {
        dialog.returnValue = '';
        dialog.showModal();
      }
    } else if (dialog.open) {
      dialog.returnValue = '';
      dialog.close();
    }
  }, [isOpen, dialogRef]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog || 'closedBy' in HTMLDialogElement.prototype) return;

    const isOutside = (e: PointerEvent) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };

    let pressedOutside = false;
    const onDown = (e: PointerEvent) => {
      pressedOutside = isOutside(e);
    };
    const onUp = (e: PointerEvent) => {
      if (pressedOutside && isOutside(e)) {
        dialog.returnValue = '';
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
  }, [dialogRef]);
}

export type LibraryFormTarget =
  | { kind: 'folder'; mode: 'create' }
  | { kind: 'folder'; mode: 'edit'; folder: LibraryFolder }
  | { kind: 'session'; mode: 'create'; defaultFolderId?: string | null }
  | { kind: 'session'; mode: 'edit'; session: LibrarySession };

interface LibraryFormDialogProps {
  target: LibraryFormTarget | null;
  folders: LibraryFolder[];
  onSubmit: (values: {
    title: string;
    description: string;
    folderId: string | null;
  }) => Promise<void>;
  onClose: () => void;
}

export const LibraryFormDialog: React.FC<LibraryFormDialogProps> = ({
  target,
  folders,
  onSubmit,
  onClose,
}) => {
  const titleId = useId();
  const nameInputId = useId();
  const descInputId = useId();
  const folderSelectId = useId();
  const dialogRef = useRef<HTMLDialogElement>(null);

  const [title, setTitle] = useState('');
  const [description, setDescription] = useState('');
  const [folderId, setFolderId] = useState<string>('');
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState('');

  useModalDialog(Boolean(target), dialogRef);

  useEffect(() => {
    if (!target) return;
    setError('');
    setSubmitting(false);
    if (target.kind === 'folder') {
      setTitle(target.mode === 'edit' ? target.folder.title : '');
      setDescription(target.mode === 'edit' ? target.folder.description || '' : '');
      setFolderId('');
    } else if (target.mode === 'edit') {
      setTitle(target.session.title);
      setDescription(target.session.description || '');
      setFolderId(target.session.folder_id || '');
    } else {
      setTitle('');
      setDescription('');
      setFolderId(target.defaultFolderId || '');
    }
  }, [target]);

  const heading = !target
    ? ''
    : target.kind === 'folder'
    ? target.mode === 'create'
      ? 'Create Folder'
      : 'Rename Folder'
    : target.mode === 'create'
    ? 'Create Session'
    : 'Edit Session';

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = title.trim();
    if (!cleaned) {
      setError('Please enter a name.');
      return;
    }
    setSubmitting(true);
    setError('');
    try {
      await onSubmit({
        title: cleaned,
        description: description.trim(),
        folderId: folderId || null,
      });
      if (dialogRef.current) {
        dialogRef.current.returnValue = 'saved';
        dialogRef.current.close();
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to save.');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <dialog
      ref={dialogRef}
      closedby="any"
      aria-labelledby={titleId}
      onClose={() => {
        if (dialogRef.current) dialogRef.current.returnValue = '';
        onClose();
      }}
      className="confirm-dialog m-auto rounded-2xl border border-zinc-800 bg-zinc-950 text-zinc-100 p-0 shadow-2xl overflow-hidden open:flex open:flex-col"
    >
      <form onSubmit={handleSubmit} className="p-5 space-y-4">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2.5">
            {target?.kind === 'folder' ? (
              <FolderPlus aria-hidden="true" className="w-5 h-5 text-brand-400" />
            ) : (
              <Film aria-hidden="true" className="w-5 h-5 text-brand-400" />
            )}
            <h2 id={titleId} className="text-base font-bold text-white">
              {heading}
            </h2>
          </div>
          <button
            type="button"
            aria-label="Close modal"
            onClick={() => dialogRef.current?.close()}
            className="p-1.5 rounded-lg bg-zinc-900 hover:bg-zinc-800 text-zinc-400 hover:text-white border border-zinc-800 transition-colors"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {target?.mode === 'create' && (
          <p className="text-xs text-zinc-400 leading-relaxed">
            {target.kind === 'folder'
              ? 'Folders group related Sessions together (like a series or event).'
              : 'A Session holds all camera angles or POVs for one episode/recording on a single synchronized timeline.'}
          </p>
        )}

        <div className="space-y-3">
          <div>
            <label htmlFor={nameInputId} className="block text-xs font-medium text-zinc-300 mb-1">
              Name
            </label>
            <input
              id={nameInputId}
              type="text"
              autoFocus
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              placeholder={
                target?.kind === 'folder'
                  ? 'e.g. 3rd Life, Tournament Finals'
                  : 'e.g. Episode 1, Round 2'
              }
              className="w-full px-3 py-2 rounded-lg bg-zinc-900 border border-zinc-700 text-sm text-white placeholder:text-zinc-500 focus:outline-none focus:border-brand-400"
            />
          </div>

          {target?.kind === 'session' && (
            <div>
              <label htmlFor={folderSelectId} className="block text-xs font-medium text-zinc-300 mb-1">
                Folder (optional)
              </label>
              <select
                id={folderSelectId}
                value={folderId}
                onChange={(e) => setFolderId(e.target.value)}
                className="w-full px-3 py-2 rounded-lg bg-zinc-900 border border-zinc-700 text-sm text-white focus:outline-none focus:border-brand-400"
              >
                <option value="">Standalone (No Folder)</option>
                {folders.map((fld) => (
                  <option key={fld.id} value={fld.id}>
                    {fld.title}
                  </option>
                ))}
              </select>
            </div>
          )}

          <div>
            <label htmlFor={descInputId} className="block text-xs font-medium text-zinc-300 mb-1">
              Notes (optional)
            </label>
            <input
              id={descInputId}
              type="text"
              value={description}
              onChange={(e) => setDescription(e.target.value)}
              placeholder="Optional description or context"
              className="w-full px-3 py-2 rounded-lg bg-zinc-900 border border-zinc-700 text-sm text-white placeholder:text-zinc-500 focus:outline-none focus:border-brand-400"
            />
          </div>

          {error && <p className="text-xs text-red-400">{error}</p>}
        </div>

        <div className="flex items-center justify-end gap-2 pt-1">
          <button
            type="button"
            onClick={() => dialogRef.current?.close()}
            className="px-3.5 py-2 rounded-lg bg-zinc-800 hover:bg-zinc-700 text-zinc-200 border border-zinc-700 text-xs font-medium transition-colors"
          >
            Cancel
          </button>
          <button
            type="submit"
            disabled={submitting}
            className="px-3.5 py-2 rounded-lg bg-brand-500 hover:bg-brand-400 disabled:opacity-60 text-zinc-950 border border-brand-400 text-xs font-bold transition-colors"
          >
            {submitting ? 'Saving...' : 'Save'}
          </button>
        </div>
      </form>
    </dialog>
  );
};

export type DeleteLibraryTarget =
  | { kind: 'folder'; folder: LibraryFolder }
  | { kind: 'session'; session: LibrarySession };

interface DeleteLibraryItemDialogProps {
  target: DeleteLibraryTarget | null;
  onConfirm: (
    target: DeleteLibraryTarget,
    options: { deleteSessions: boolean; deleteFiles: boolean }
  ) => void;
  onCancel: () => void;
}

export const DeleteLibraryItemDialog: React.FC<DeleteLibraryItemDialogProps> = ({
  target,
  onConfirm,
  onCancel,
}) => {
  const titleId = useId();
  const dialogRef = useRef<HTMLDialogElement>(null);
  const [deleteSessions, setDeleteSessions] = useState(false);
  const [deleteFiles, setDeleteFiles] = useState(false);

  useModalDialog(Boolean(target), dialogRef);

  useEffect(() => {
    if (target) {
      setDeleteSessions(false);
      setDeleteFiles(false);
    }
  }, [target]);

  const handleClose = () => {
    const dialog = dialogRef.current;
    const action = dialog?.returnValue ?? '';
    if (dialog) dialog.returnValue = '';
    if (action === 'delete' && target) {
      onConfirm(target, {
        deleteSessions: target.kind === 'folder' ? deleteSessions || deleteFiles : false,
        deleteFiles,
      });
    } else {
      onCancel();
    }
  };

  const isFolder = target?.kind === 'folder';
  const itemTitle = target
    ? target.kind === 'folder'
      ? target.folder.title
      : target.session.title
    : '';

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
              {isFolder ? 'Delete Folder?' : 'Delete Session?'}
            </h2>
            <p className="text-xs font-mono text-zinc-300 truncate" title={itemTitle}>
              {itemTitle}
            </p>
            <p className="text-xs text-zinc-400 leading-relaxed">
              {isFolder
                ? 'By default, deleting a folder only removes the folder and keeps its sessions as standalone items.'
                : 'By default, deleting a session removes the session entry and its sync manifest while keeping media files intact.'}
            </p>
          </div>
        </div>

        <div className="space-y-2 rounded-xl bg-zinc-900/70 border border-zinc-800 p-3">
          {isFolder && (
            <label className="flex items-start gap-2.5 cursor-pointer text-xs text-zinc-300">
              <input
                type="checkbox"
                checked={deleteSessions || deleteFiles}
                onChange={(e) => {
                  setDeleteSessions(e.target.checked);
                  if (!e.target.checked) setDeleteFiles(false);
                }}
                className="mt-0.5 rounded border-zinc-700 bg-zinc-950 accent-red-500"
              />
              <span>Also delete all sessions inside this folder</span>
            </label>
          )}

          <label className="flex items-start gap-2.5 cursor-pointer text-xs text-zinc-300">
            <input
              type="checkbox"
              checked={deleteFiles}
              onChange={(e) => {
                setDeleteFiles(e.target.checked);
                if (e.target.checked && isFolder) setDeleteSessions(true);
              }}
              className="mt-0.5 rounded border-zinc-700 bg-zinc-950 accent-red-500"
            />
            <span>
              Also permanently delete underlying video, JSON, thumbnail, and HLS files from disk
            </span>
          </label>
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
            {isFolder ? 'Delete Folder' : 'Delete Session'}
          </button>
        </form>
      </div>
    </dialog>
  );
};

interface AttachVideosDialogProps {
  isOpen: boolean;
  session: LibrarySession | null;
  allSessions: LibrarySession[];
  onAttach: (videoIds: string[]) => Promise<void>;
  onClose: () => void;
}

export const AttachVideosDialog: React.FC<AttachVideosDialogProps> = ({
  isOpen,
  session,
  allSessions,
  onAttach,
  onClose,
}) => {
  const titleId = useId();
  const dialogRef = useRef<HTMLDialogElement>(null);
  const [libraryFiles, setLibraryFiles] = useState<UploadedFileInfo[]>([]);
  const [selectedIds, setSelectedIds] = useState<Set<string>>(new Set());
  const [filterText, setFilterText] = useState('');
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);

  useModalDialog(isOpen, dialogRef);

  useEffect(() => {
    if (!isOpen) return;
    setSelectedIds(new Set());
    setFilterText('');
    setLoading(true);
    fetch('/api/uploads')
      .then((res) => (res.ok ? res.json() : Promise.reject(new Error('Failed to load videos'))))
      .then((data) => setLibraryFiles(data.files || []))
      .catch(() => setLibraryFiles([]))
      .finally(() => setLoading(false));
  }, [isOpen]);

  const ownerByVideoId = new Map<string, LibrarySession>();
  for (const s of allSessions) {
    for (const vid of s.video_ids) {
      ownerByVideoId.set(vid, s);
    }
  }

  const currentMemberIds = new Set(session?.video_ids || []);
  const candidateFiles = libraryFiles.filter((f) => {
    if (currentMemberIds.has(f.file_id)) return false;
    if (!filterText.trim()) return true;
    const q = filterText.toLowerCase();
    return f.filename.toLowerCase().includes(q) || f.relative_path.toLowerCase().includes(q);
  });

  const toggleId = (id: string) => {
    setSelectedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const handleConfirm = async () => {
    if (selectedIds.size === 0) return;
    setSaving(true);
    try {
      await onAttach(Array.from(selectedIds));
      dialogRef.current?.close();
    } finally {
      setSaving(false);
    }
  };

  return (
    <dialog
      ref={dialogRef}
      closedby="any"
      aria-labelledby={titleId}
      onClose={() => {
        if (dialogRef.current) dialogRef.current.returnValue = '';
        onClose();
      }}
      className="library-modal-dialog m-auto rounded-2xl border border-zinc-800 bg-zinc-950 text-zinc-100 p-0 shadow-2xl overflow-hidden open:flex open:flex-col"
    >
      <div className="px-5 py-4 border-b border-zinc-800 bg-zinc-900/70 flex items-center justify-between gap-3 shrink-0">
        <div className="flex items-center gap-2 min-w-0">
          <Library aria-hidden="true" className="w-5 h-5 text-brand-400 shrink-0" />
          <div className="min-w-0">
            <h2 id={titleId} className="text-sm font-bold text-white truncate">
              Add Existing Videos to Session
            </h2>
            {session && (
              <p className="text-xs text-zinc-400 truncate">
                Target: {session.title} (videos belong to one session at a time)
              </p>
            )}
          </div>
        </div>
        <button
          type="button"
          autoFocus
          aria-label="Close video picker"
          onClick={() => dialogRef.current?.close()}
          className="p-1.5 rounded-lg bg-zinc-800 hover:bg-zinc-700 text-zinc-300 border border-zinc-700"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      <div className="p-4 space-y-3 flex-1 overflow-y-auto">
        <input
          type="search"
          value={filterText}
          onChange={(e) => setFilterText(e.target.value)}
          placeholder="Filter uploaded videos..."
          className="w-full px-3 py-2 rounded-lg bg-zinc-900 border border-zinc-800 text-xs text-white placeholder:text-zinc-500 focus:outline-none focus:border-brand-400"
        />

        {loading ? (
          <p className="text-xs text-zinc-400 py-6 text-center">Scanning uploaded library...</p>
        ) : candidateFiles.length === 0 ? (
          <p className="text-xs text-zinc-500 py-6 text-center">
            No other uploaded videos available to add.
          </p>
        ) : (
          <div className="space-y-1.5">
            {candidateFiles.map((file) => {
              const owner = ownerByVideoId.get(file.file_id);
              const checked = selectedIds.has(file.file_id);
              return (
                <button
                  key={file.file_id}
                  type="button"
                  onClick={() => toggleId(file.file_id)}
                  className={`w-full text-left px-3 py-2 rounded-xl border flex items-center gap-3 transition-colors ${
                    checked
                      ? 'bg-brand-500/15 border-brand-500/60 text-white'
                      : 'bg-zinc-900/60 border-zinc-800 text-zinc-300 hover:border-zinc-700'
                  }`}
                >
                  <span
                    className={`w-4 h-4 rounded border flex items-center justify-center shrink-0 ${
                      checked
                        ? 'bg-brand-500 border-brand-400 text-zinc-950'
                        : 'border-zinc-600 bg-zinc-950'
                    }`}
                  >
                    {checked && <Check className="w-3 h-3" />}
                  </span>
                  {file.thumbnail_url && (
                    <img
                      src={file.thumbnail_url}
                      alt=""
                      className="w-12 h-7 object-cover rounded bg-zinc-950 shrink-0"
                    />
                  )}
                  <div className="min-w-0 flex-1">
                    <div className="text-xs font-medium truncate">{file.filename}</div>
                    <div className="text-2xs font-mono text-zinc-500 truncate">
                      {owner ? `Currently in: ${owner.title} (will move here)` : 'Unassigned'}
                    </div>
                  </div>
                </button>
              );
            })}
          </div>
        )}
      </div>

      <div className="px-5 py-3 border-t border-zinc-800 bg-zinc-900/50 flex items-center justify-between gap-2 shrink-0">
        <span className="text-xs text-zinc-400">{selectedIds.size} selected</span>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => dialogRef.current?.close()}
            className="px-3.5 py-2 rounded-lg bg-zinc-800 hover:bg-zinc-700 text-zinc-200 border border-zinc-700 text-xs font-medium"
          >
            Cancel
          </button>
          <button
            type="button"
            disabled={selectedIds.size === 0 || saving}
            onClick={handleConfirm}
            className="px-3.5 py-2 rounded-lg bg-brand-500 hover:bg-brand-400 disabled:opacity-50 text-zinc-950 text-xs font-bold"
          >
            {saving ? 'Adding...' : 'Add to Session'}
          </button>
        </div>
      </div>
    </dialog>
  );
};
