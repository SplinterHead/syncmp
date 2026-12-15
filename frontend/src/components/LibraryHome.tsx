import React from 'react';
import {
  Folder,
  FolderPlus,
  Film,
  Plus,
  Pencil,
  Trash2,
  ArrowLeft,
  Loader2,
  CheckCircle2,
  AlertTriangle,
  Play,
} from 'lucide-react';
import { LibraryFolder, LibrarySession } from '../types';

interface LibraryHomeProps {
  folders: LibraryFolder[];
  sessions: LibrarySession[];
  unassignedVideosCount: number;
  selectedFolderId: string | null;
  loading: boolean;
  onOpenFolder: (folderId: string | null) => void;
  onOpenSession: (sessionId: string) => void;
  onCreateFolder: () => void;
  onEditFolder: (folder: LibraryFolder) => void;
  onDeleteFolder: (folder: LibraryFolder) => void;
  onCreateSession: (defaultFolderId?: string | null) => void;
  onEditSession: (session: LibrarySession) => void;
  onMoveSession: (session: LibrarySession, folderId: string | null) => void;
  onDeleteSession: (session: LibrarySession) => void;
}

const SessionCard: React.FC<{
  session: LibrarySession;
  folders: LibraryFolder[];
  onOpen: () => void;
  onEdit: () => void;
  onMove: (folderId: string | null) => void;
  onDelete: () => void;
}> = ({ session, folders, onOpen, onEdit, onMove, onDelete }) => {
  const thumbs = session.preview_thumbnails;

  return (
    <div className="group rounded-2xl border border-zinc-800/90 bg-zinc-900/50 hover:border-zinc-700 hover:bg-zinc-900/80 transition-colors overflow-hidden flex flex-col">
      {/* Preview Mosaic / Clickable Cover */}
      <button
        type="button"
        onClick={onOpen}
        className="relative aspect-video w-full bg-zinc-950 overflow-hidden text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-brand-400"
      >
        {thumbs.length === 0 ? (
          <div className="w-full h-full flex flex-col items-center justify-center gap-2 text-zinc-600">
            <Film className="w-8 h-8" />
            <span className="text-2xs font-mono">Empty session</span>
          </div>
        ) : thumbs.length === 1 ? (
          <img
            src={thumbs[0]}
            alt={session.title}
            loading="lazy"
            className="w-full h-full object-cover"
          />
        ) : (
          <div className="w-full h-full grid grid-cols-2 grid-rows-2 gap-0.5 bg-zinc-950">
            {Array.from({ length: 4 }).map((_, idx) =>
              thumbs[idx] ? (
                <img
                  key={`${session.id}-t-${idx}`}
                  src={thumbs[idx]}
                  alt=""
                  loading="lazy"
                  className="w-full h-full object-cover"
                />
              ) : (
                <div key={`${session.id}-e-${idx}`} className="bg-zinc-900/70" />
              )
            )}
          </div>
        )}

        <div className="absolute inset-0 bg-gradient-to-t from-black/75 via-black/15 to-transparent opacity-80 group-hover:opacity-95 transition-opacity" />

        <div className="absolute bottom-2.5 left-3 right-3 flex items-center justify-between gap-2">
          <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-brand-500 text-zinc-950 text-2xs font-bold shadow">
            <Play className="w-3 h-3 fill-current" />
            <span>Open Session</span>
          </span>
          <span className="text-2xs font-mono px-2 py-0.5 rounded-full bg-black/75 text-zinc-200 border border-zinc-700/80">
            {session.video_count} {session.video_count === 1 ? 'video' : 'videos'}
          </span>
        </div>
      </button>

      {/* Card Footer */}
      <div className="p-3.5 space-y-2.5 flex-1 flex flex-col justify-between">
        <div>
          <div className="flex items-start justify-between gap-2">
            <button
              type="button"
              onClick={onOpen}
              className="text-sm font-bold text-white hover:text-brand-300 text-left truncate transition-colors"
              title={session.title}
            >
              {session.title}
            </button>
            <div className="flex items-center gap-1 shrink-0">
              <button
                type="button"
                aria-label={`Rename ${session.title}`}
                title="Edit Session"
                onClick={onEdit}
                className="p-1.5 rounded-lg bg-zinc-800/80 hover:bg-zinc-700 text-zinc-400 hover:text-white border border-zinc-700/60 transition-colors"
              >
                <Pencil className="w-3 h-3" />
              </button>
              <button
                type="button"
                aria-label={`Delete ${session.title}`}
                title="Delete Session"
                onClick={onDelete}
                className="p-1.5 rounded-lg bg-zinc-800/80 hover:bg-red-950/90 text-zinc-400 hover:text-red-300 border border-zinc-700/60 hover:border-red-500/40 transition-colors"
              >
                <Trash2 className="w-3 h-3" />
              </button>
            </div>
          </div>

          {session.description && (
            <p className="text-xs text-zinc-400 mt-1 line-clamp-1" title={session.description}>
              {session.description}
            </p>
          )}
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 pt-1 border-t border-zinc-800/70">
          <div className="flex items-center gap-1.5 text-2xs font-mono">
            {session.processing_count > 0 ? (
              <span className="inline-flex items-center gap-1 text-brand-300">
                <Loader2 className="w-3 h-3 animate-spin" />
                {session.processing_count} processing
              </span>
            ) : session.missing_files_count > 0 ? (
              <span className="inline-flex items-center gap-1 text-amber-300">
                <AlertTriangle className="w-3 h-3" />
                {session.missing_files_count} missing files
              </span>
            ) : session.video_count > 0 ? (
              <span className="inline-flex items-center gap-1 text-emerald-400">
                <CheckCircle2 className="w-3 h-3" />
                {session.synced_count}/{session.video_count} synced
              </span>
            ) : (
              <span className="text-zinc-500">Ready for videos</span>
            )}
          </div>

          {folders.length > 0 && (
            <select
              aria-label={`Move ${session.title} to folder`}
              value={session.folder_id || ''}
              onChange={(e) => onMove(e.target.value || null)}
              className="text-2xs bg-zinc-950 border border-zinc-800 rounded-md px-2 py-1 text-zinc-300 focus:outline-none focus:border-brand-400"
            >
              <option value="">No Folder</option>
              {folders.map((fld) => (
                <option key={fld.id} value={fld.id}>
                  Folder: {fld.title}
                </option>
              ))}
            </select>
          )}
        </div>
      </div>
    </div>
  );
};

export const LibraryHome: React.FC<LibraryHomeProps> = ({
  folders,
  sessions,
  unassignedVideosCount,
  selectedFolderId,
  loading,
  onOpenFolder,
  onOpenSession,
  onCreateFolder,
  onEditFolder,
  onDeleteFolder,
  onCreateSession,
  onEditSession,
  onMoveSession,
  onDeleteSession,
}) => {
  const activeFolder = selectedFolderId
    ? folders.find((f) => f.id === selectedFolderId) || null
    : null;

  const standaloneSessions = sessions.filter((s) => !s.folder_id);
  const folderSessions = activeFolder
    ? sessions.filter((s) => s.folder_id === activeFolder.id)
    : [];

  const isEmpty = folders.length === 0 && sessions.length === 0;

  return (
    <div className="max-w-7xl w-full mx-auto py-6 space-y-8">
      {/* Page Header */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="space-y-1">
          {activeFolder ? (
            <div className="flex items-center gap-2.5">
              <button
                type="button"
                onClick={() => onOpenFolder(null)}
                className="inline-flex items-center gap-1.5 text-xs text-zinc-400 hover:text-white px-2.5 py-1.5 rounded-lg bg-zinc-900 border border-zinc-800 transition-colors"
              >
                <ArrowLeft className="w-3.5 h-3.5" />
                <span>All Library</span>
              </button>
              <h1 className="text-2xl font-bold tracking-tight text-white flex items-center gap-2">
                <Folder className="w-6 h-6 text-brand-400" />
                <span>{activeFolder.title}</span>
              </h1>
            </div>
          ) : (
            <h1 className="text-2xl font-bold tracking-tight text-white">Folders</h1>
          )}
          <p className="text-sm text-zinc-400">
            {activeFolder
              ? activeFolder.description ||
                `${folderSessions.length} session${folderSessions.length === 1 ? '' : 's'} in this folder`
              : 'Group related Sessions in Folders, or jump straight into any Session.'}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {activeFolder ? (
            <>
              <button
                type="button"
                onClick={() => onEditFolder(activeFolder)}
                className="px-3 py-2 rounded-xl bg-zinc-900 hover:bg-zinc-800 text-zinc-200 border border-zinc-800 text-xs font-medium inline-flex items-center gap-1.5 transition-colors"
              >
                <Pencil className="w-3.5 h-3.5" />
                <span>Rename Folder</span>
              </button>
              <button
                type="button"
                onClick={() => onDeleteFolder(activeFolder)}
                className="px-3 py-2 rounded-xl bg-zinc-900 hover:bg-red-950/90 text-zinc-300 hover:text-red-300 border border-zinc-800 hover:border-red-500/40 text-xs font-medium inline-flex items-center gap-1.5 transition-colors"
              >
                <Trash2 className="w-3.5 h-3.5" />
                <span>Delete Folder</span>
              </button>
              <button
                type="button"
                onClick={() => onCreateSession(activeFolder.id)}
                className="px-4 py-2 rounded-xl bg-brand-500 hover:bg-brand-400 text-zinc-950 text-xs font-bold inline-flex items-center gap-1.5 shadow-lg shadow-brand-500/20 transition-colors"
              >
                <Plus className="w-4 h-4" />
                <span>New Session</span>
              </button>
            </>
          ) : (
            <>
              <button
                type="button"
                onClick={onCreateFolder}
                className={`px-3.5 py-2 rounded-xl text-xs font-semibold inline-flex items-center gap-1.5 transition-colors ${
                  folders.length === 0
                    ? 'bg-brand-500 hover:bg-brand-400 text-zinc-950 font-bold shadow-lg shadow-brand-500/20'
                    : 'bg-zinc-900 hover:bg-zinc-800 text-zinc-100 border border-zinc-700'
                }`}
              >
                <FolderPlus className={`w-4 h-4 ${folders.length === 0 ? 'text-zinc-950' : 'text-brand-400'}`} />
                <span>New Folder</span>
              </button>
              {folders.length > 0 && (
                <button
                  type="button"
                  onClick={() => onCreateSession(null)}
                  className="px-4 py-2 rounded-xl bg-brand-500 hover:bg-brand-400 text-zinc-950 text-xs font-bold inline-flex items-center gap-1.5 shadow-lg shadow-brand-500/20 transition-colors"
                >
                  <Plus className="w-4 h-4" />
                  <span>New Session</span>
                </button>
              )}
            </>
          )}
        </div>
      </div>

      {loading && isEmpty ? (
        <div className="py-16 flex items-center justify-center gap-2 text-sm text-zinc-400">
          <Loader2 className="w-4 h-4 animate-spin text-brand-400" />
          <span>Loading library...</span>
        </div>
      ) : activeFolder ? (
        /* Folder Detail View */
        folderSessions.length === 0 ? (
          <div className="rounded-2xl border border-dashed border-zinc-800 bg-zinc-900/30 p-12 text-center space-y-3">
            <Film className="w-10 h-10 text-zinc-600 mx-auto" />
            <h2 className="text-base font-semibold text-zinc-200">No Sessions in this Folder</h2>
            <p className="text-xs text-zinc-400 max-w-md mx-auto">
              Create your first Session in &ldquo;{activeFolder.title}&rdquo; (for example Episode 1,
              Match 1, or Camera Set A) and upload or assign videos into it.
            </p>
            <button
              type="button"
              onClick={() => onCreateSession(activeFolder.id)}
              className="px-4 py-2 rounded-xl bg-brand-500 hover:bg-brand-400 text-zinc-950 text-xs font-bold inline-flex items-center gap-1.5"
            >
              <Plus className="w-4 h-4" />
              <span>Create First Session</span>
            </button>
          </div>
        ) : (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
            {folderSessions.map((sess) => (
              <SessionCard
                key={sess.id}
                session={sess}
                folders={folders}
                onOpen={() => onOpenSession(sess.id)}
                onEdit={() => onEditSession(sess)}
                onMove={(fid) => onMoveSession(sess, fid)}
                onDelete={() => onDeleteSession(sess)}
              />
            ))}
          </div>
        )
      ) : isEmpty ? (
        /* Empty Fresh Project: Intro screen explaining Folders & Sessions + 1->2->3 workflow */
        <div className="rounded-2xl border border-dashed border-zinc-800 bg-zinc-900/30 p-8 sm:p-10 space-y-6">
          <div className="text-center space-y-2.5 max-w-xl mx-auto">
            <div className="inline-flex items-center gap-2 text-2xs font-mono text-zinc-400 bg-zinc-950/80 border border-zinc-800 px-3 py-1 rounded-full">
              <span className="text-brand-400 font-semibold">1. Create Folder</span>
              <span>→</span>
              <span>2. Create Session</span>
              <span>→</span>
              <span>3. Upload Videos</span>
            </div>
            <h2 className="text-xl font-bold text-white pt-1">Welcome to SyncMP</h2>
            <p className="text-xs text-zinc-400 leading-relaxed">
              Every multi-perspective recording lives inside a{' '}
              <strong className="text-zinc-200">Session</strong>, organized inside a{' '}
              <strong className="text-zinc-200">Folder</strong> so videos stay grouped from the start.
            </p>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 max-w-2xl mx-auto text-left">
            <div className="rounded-xl border border-zinc-800/90 bg-zinc-950/60 p-4 space-y-1.5">
              <div className="flex items-center gap-2 text-sm font-semibold text-white">
                <Folder className="w-4 h-4 text-brand-400 shrink-0" />
                <span>Folders</span>
              </div>
              <p className="text-xs text-zinc-400 leading-relaxed">
                Top-level containers for a series, tournament, or project (for example{' '}
                <span className="text-zinc-200 font-mono">3rd Life</span> or{' '}
                <span className="text-zinc-200 font-mono">Studio Shoot</span>). A Folder holds one
                or more Sessions.
              </p>
            </div>

            <div className="rounded-xl border border-zinc-800/90 bg-zinc-950/60 p-4 space-y-1.5">
              <div className="flex items-center gap-2 text-sm font-semibold text-white">
                <Film className="w-4 h-4 text-brand-400 shrink-0" />
                <span>Sessions</span>
              </div>
              <p className="text-xs text-zinc-400 leading-relaxed">
                A single synchronized workspace for one episode, match, or recording (for example{' '}
                <span className="text-zinc-200 font-mono">Episode 1</span>). All perspective videos
                you upload into a Session align onto one shared timeline.
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-center gap-2.5 pt-1">
            <button
              type="button"
              onClick={onCreateFolder}
              className="px-4 py-2.5 rounded-xl bg-brand-500 hover:bg-brand-400 text-zinc-950 text-xs font-bold inline-flex items-center gap-1.5 shadow-lg shadow-brand-500/20 transition-colors"
            >
              <FolderPlus className="w-4 h-4 text-zinc-950" />
              <span>Create First Folder</span>
            </button>
          </div>
        </div>
      ) : (
        /* Library Home with Folder Sections + Standalone Sessions */
        <div className="space-y-8">
          {folders.map((fld) => {
            const children = sessions.filter((s) => s.folder_id === fld.id);
            return (
              <section
                key={fld.id}
                className="rounded-2xl border border-zinc-800/80 bg-zinc-900/30 p-5 space-y-4"
              >
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="min-w-0">
                    <div className="flex items-center gap-2.5">
                      <button
                        type="button"
                        onClick={() => onOpenFolder(fld.id)}
                        className="text-base font-bold text-white hover:text-brand-300 inline-flex items-center gap-2 transition-colors"
                      >
                        <Folder className="w-4 h-4 text-brand-400 shrink-0" />
                        <span className="truncate">{fld.title}</span>
                      </button>
                      <span className="text-2xs font-mono px-2 py-0.5 rounded-full bg-zinc-800 text-zinc-300 border border-zinc-700">
                        {fld.session_count} {fld.session_count === 1 ? 'session' : 'sessions'} ·{' '}
                        {fld.video_count} {fld.video_count === 1 ? 'video' : 'videos'}
                      </span>
                    </div>
                    {fld.description && (
                      <p className="text-xs text-zinc-400 mt-1">{fld.description}</p>
                    )}
                  </div>

                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => onCreateSession(fld.id)}
                      className="px-2.5 py-1.5 rounded-lg bg-brand-500/15 hover:bg-brand-500/25 text-brand-300 border border-brand-500/30 text-xs font-semibold inline-flex items-center gap-1 transition-colors"
                    >
                      <Plus className="w-3.5 h-3.5" />
                      <span>Add Session</span>
                    </button>
                    <button
                      type="button"
                      aria-label={`Edit folder ${fld.title}`}
                      onClick={() => onEditFolder(fld)}
                      className="p-1.5 rounded-lg bg-zinc-900 hover:bg-zinc-800 text-zinc-400 hover:text-white border border-zinc-800 transition-colors"
                    >
                      <Pencil className="w-3.5 h-3.5" />
                    </button>
                    <button
                      type="button"
                      aria-label={`Delete folder ${fld.title}`}
                      onClick={() => onDeleteFolder(fld)}
                      className="p-1.5 rounded-lg bg-zinc-900 hover:bg-red-950/90 text-zinc-400 hover:text-red-300 border border-zinc-800 hover:border-red-500/40 transition-colors"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>

                {children.length === 0 ? (
                  <div className="rounded-xl border border-dashed border-zinc-800 bg-zinc-950/40 py-6 px-4 text-center space-y-2.5">
                    <p className="text-xs text-zinc-400">No sessions in this folder yet.</p>
                    <button
                      type="button"
                      onClick={() => onCreateSession(fld.id)}
                      className="px-3.5 py-2 rounded-xl bg-brand-500 hover:bg-brand-400 text-zinc-950 text-xs font-bold inline-flex items-center gap-1.5 transition-colors"
                    >
                      <Plus className="w-3.5 h-3.5" />
                      <span>Create First Session</span>
                    </button>
                  </div>
                ) : (
                  <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
                    {children.map((sess) => (
                      <SessionCard
                        key={sess.id}
                        session={sess}
                        folders={folders}
                        onOpen={() => onOpenSession(sess.id)}
                        onEdit={() => onEditSession(sess)}
                        onMove={(fid) => onMoveSession(sess, fid)}
                        onDelete={() => onDeleteSession(sess)}
                      />
                    ))}
                  </div>
                )}
              </section>
            );
          })}

          {standaloneSessions.length > 0 && (
            <section className="space-y-4">
              <div className="flex items-center justify-between">
                <h2 className="text-sm font-semibold uppercase tracking-wider text-zinc-400">
                  {folders.length > 0 ? 'Standalone Sessions' : 'Sessions'}
                </h2>
                {unassignedVideosCount > 0 && (
                  <span className="text-2xs font-mono text-zinc-500">
                    {unassignedVideosCount} unassigned video
                    {unassignedVideosCount === 1 ? '' : 's'} on disk
                  </span>
                )}
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
                {standaloneSessions.map((sess) => (
                  <SessionCard
                    key={sess.id}
                    session={sess}
                    folders={folders}
                    onOpen={() => onOpenSession(sess.id)}
                    onEdit={() => onEditSession(sess)}
                    onMove={(fid) => onMoveSession(sess, fid)}
                    onDelete={() => onDeleteSession(sess)}
                  />
                ))}
              </div>
            </section>
          )}
        </div>
      )}
    </div>
  );
};
