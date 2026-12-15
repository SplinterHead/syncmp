import fcntl
import logging
import os
import shutil
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from backend.app.config import settings
from backend.app.models import LibraryFolder, LibrarySession, LibraryState

logger = logging.getLogger(__name__)
_LIBRARY_THREAD_LOCK = threading.Lock()


def library_file_path() -> Path:
    return settings.processing_dir / "library.json"


def session_sync_dir(session_id: str) -> Path:
    return settings.processing_dir / "sessions" / session_id


@contextmanager
def _library_lock() -> Iterator[None]:
    lock_path = settings.processing_dir / ".library.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with _LIBRARY_THREAD_LOCK:
        with open(lock_path, "w", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _read_state_unlocked() -> LibraryState:
    path = library_file_path()
    if not path.is_file() or path.stat().st_size == 0:
        return LibraryState()
    try:
        return LibraryState.model_validate_json(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Failed to parse library.json, returning empty state: %s", exc)
        return LibraryState()


def _write_state_unlocked(state: LibraryState) -> None:
    path = library_file_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".library.{os.getpid()}.tmp"
    tmp_path.write_text(state.model_dump_json(indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def _detach_videos_from_other_sessions(
    state: LibraryState,
    video_ids: list[str],
    keep_session_id: str,
) -> set[str]:
    """Enforce single-session ownership: strip video_ids from any other session."""
    if not video_ids:
        return set()
    target_set = set(video_ids)
    affected: set[str] = set()
    now = datetime.now(timezone.utc)
    for sess in state.sessions:
        if sess.id == keep_session_id:
            continue
        remaining = [vid for vid in sess.video_ids if vid not in target_set]
        if len(remaining) != len(sess.video_ids):
            sess.video_ids = remaining
            sess.updated_at = now
            affected.add(sess.id)
    return affected


def load_library() -> LibraryState:
    with _library_lock():
        return _read_state_unlocked()


def get_folder(folder_id: str) -> LibraryFolder | None:
    state = load_library()
    return next((f for f in state.folders if f.id == folder_id), None)


def get_session(session_id: str) -> LibrarySession | None:
    state = load_library()
    return next((s for s in state.sessions if s.id == session_id), None)


def find_session_for_video(file_id: str) -> LibrarySession | None:
    if not file_id:
        return None
    state = load_library()
    return next((s for s in state.sessions if file_id in s.video_ids), None)


def create_folder(title: str, description: str | None = None) -> LibraryFolder:
    cleaned = title.strip()
    if not cleaned:
        raise ValueError("Folder title cannot be empty.")

    with _library_lock():
        state = _read_state_unlocked()
        next_order = max((f.sort_order for f in state.folders), default=-1) + 1
        now = datetime.now(timezone.utc)
        folder = LibraryFolder(
            id=f"fld_{uuid.uuid4().hex[:10]}",
            title=cleaned,
            description=description.strip() if description and description.strip() else None,
            sort_order=next_order,
            created_at=now,
            updated_at=now,
        )
        state.folders.append(folder)
        _write_state_unlocked(state)
        return folder


def update_folder(
    folder_id: str,
    *,
    title: str | None = None,
    description: str | None = None,
    sort_order: int | None = None,
) -> LibraryFolder | None:
    with _library_lock():
        state = _read_state_unlocked()
        folder = next((f for f in state.folders if f.id == folder_id), None)
        if folder is None:
            return None
        if title is not None:
            cleaned = title.strip()
            if not cleaned:
                raise ValueError("Folder title cannot be empty.")
            folder.title = cleaned
        if description is not None:
            folder.description = description.strip() or None
        if sort_order is not None:
            folder.sort_order = sort_order
        folder.updated_at = datetime.now(timezone.utc)
        _write_state_unlocked(state)
        return folder


def create_session(
    title: str,
    *,
    description: str | None = None,
    folder_id: str | None = None,
    video_ids: list[str] | None = None,
) -> tuple[LibrarySession, set[str]]:
    """Create a session and enforce single-session video ownership.

    Returns (created_session, prior_session_ids_whose_membership_changed).
    """
    cleaned = title.strip()
    if not cleaned:
        raise ValueError("Session title cannot be empty.")

    dedup_videos = list(dict.fromkeys(v for v in (video_ids or []) if v))

    with _library_lock():
        state = _read_state_unlocked()
        if folder_id is not None and not any(f.id == folder_id for f in state.folders):
            raise KeyError(f"Folder '{folder_id}' not found.")
        next_order = max((s.sort_order for s in state.sessions), default=-1) + 1
        now = datetime.now(timezone.utc)
        session = LibrarySession(
            id=f"ses_{uuid.uuid4().hex[:10]}",
            title=cleaned,
            description=description.strip() if description and description.strip() else None,
            folder_id=folder_id,
            sort_order=next_order,
            video_ids=dedup_videos,
            created_at=now,
            updated_at=now,
        )
        affected = _detach_videos_from_other_sessions(state, dedup_videos, keep_session_id=session.id)
        state.sessions.append(session)
        _write_state_unlocked(state)
        return session, affected


def update_session(
    session_id: str,
    *,
    title: str | None = None,
    description: str | None = None,
    folder_id: str | None = None,
    clear_folder: bool = False,
    sort_order: int | None = None,
    video_ids: list[str] | None = None,
) -> tuple[LibrarySession | None, set[str]]:
    with _library_lock():
        state = _read_state_unlocked()
        session = next((s for s in state.sessions if s.id == session_id), None)
        if session is None:
            return None, set()

        if title is not None:
            cleaned = title.strip()
            if not cleaned:
                raise ValueError("Session title cannot be empty.")
            session.title = cleaned
        if description is not None:
            session.description = description.strip() or None
        if clear_folder:
            session.folder_id = None
        elif folder_id is not None:
            if not any(f.id == folder_id for f in state.folders):
                raise KeyError(f"Folder '{folder_id}' not found.")
            session.folder_id = folder_id
        if sort_order is not None:
            session.sort_order = sort_order

        affected: set[str] = set()
        if video_ids is not None:
            dedup = list(dict.fromkeys(v for v in video_ids if v))
            if dedup != session.video_ids:
                affected = _detach_videos_from_other_sessions(state, dedup, keep_session_id=session.id)
                affected.add(session.id)
                session.video_ids = dedup

        session.updated_at = datetime.now(timezone.utc)
        _write_state_unlocked(state)
        return session, affected


def attach_videos_to_session(
    session_id: str,
    video_ids: list[str],
) -> tuple[LibrarySession | None, set[str]]:
    """Attach video_ids to session_id, moving them out of any prior session."""
    clean_ids = [v for v in dict.fromkeys(video_ids) if v]
    with _library_lock():
        state = _read_state_unlocked()
        session = next((s for s in state.sessions if s.id == session_id), None)
        if session is None:
            return None, set()
        if not clean_ids:
            return session, set()

        affected = _detach_videos_from_other_sessions(state, clean_ids, keep_session_id=session.id)
        added = False
        for vid in clean_ids:
            if vid not in session.video_ids:
                session.video_ids.append(vid)
                added = True
        if added:
            session.updated_at = datetime.now(timezone.utc)
            affected.add(session.id)
        if added or affected:
            _write_state_unlocked(state)
        return session, affected


def detach_video_from_session(session_id: str, file_id: str) -> LibrarySession | None:
    with _library_lock():
        state = _read_state_unlocked()
        session = next((s for s in state.sessions if s.id == session_id), None)
        if session is None:
            return None
        if file_id in session.video_ids:
            session.video_ids = [vid for vid in session.video_ids if vid != file_id]
            session.updated_at = datetime.now(timezone.utc)
            _write_state_unlocked(state)
        return session


def remove_video_from_all_sessions(file_id: str) -> set[str]:
    """Detach a deleted file_id from all sessions and return modified session IDs."""
    if not file_id:
        return set()
    with _library_lock():
        state = _read_state_unlocked()
        modified: set[str] = set()
        now = datetime.now(timezone.utc)
        for sess in state.sessions:
            if file_id in sess.video_ids:
                sess.video_ids = [vid for vid in sess.video_ids if vid != file_id]
                sess.updated_at = now
                modified.add(sess.id)
        if modified:
            _write_state_unlocked(state)
        return modified


def delete_session_record(session_id: str) -> list[str] | None:
    """Delete session metadata and scoped sync directory.

    Returns the session's video_ids if found, or None if session_id does not exist.
    """
    with _library_lock():
        state = _read_state_unlocked()
        idx = next((i for i, s in enumerate(state.sessions) if s.id == session_id), None)
        if idx is None:
            return None
        removed = state.sessions.pop(idx)
        _write_state_unlocked(state)

    sync_dir = session_sync_dir(session_id)
    if sync_dir.exists():
        shutil.rmtree(sync_dir, ignore_errors=True)
    return list(removed.video_ids)


def delete_folder_record(
    folder_id: str,
    *,
    delete_sessions: bool = False,
) -> tuple[bool, list[str], list[str]]:
    """Delete a folder, optionally also removing child sessions or ungrouping them.

    Returns (found, deleted_session_ids, orphaned_video_ids).
    """
    with _library_lock():
        state = _read_state_unlocked()
        idx = next((i for i, f in enumerate(state.folders) if f.id == folder_id), None)
        if idx is None:
            return False, [], []
        state.folders.pop(idx)

        now = datetime.now(timezone.utc)
        deleted_session_ids: list[str] = []
        collected_video_ids: list[str] = []
        remaining_sessions: list[LibrarySession] = []

        for sess in state.sessions:
            if sess.folder_id == folder_id:
                if delete_sessions:
                    deleted_session_ids.append(sess.id)
                    collected_video_ids.extend(sess.video_ids)
                else:
                    sess.folder_id = None
                    sess.updated_at = now
                    remaining_sessions.append(sess)
            else:
                remaining_sessions.append(sess)

        state.sessions = remaining_sessions
        _write_state_unlocked(state)

    for sid in deleted_session_ids:
        sync_dir = session_sync_dir(sid)
        if sync_dir.exists():
            shutil.rmtree(sync_dir, ignore_errors=True)

    return True, deleted_session_ids, list(dict.fromkeys(collected_video_ids))
