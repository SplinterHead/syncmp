import logging
import re
import shutil
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from pydantic import BaseModel

logger = logging.getLogger(__name__)

_YOUTUBE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
    "www.youtu.be",
}


class DownloadCancelledError(RuntimeError):
    """Raised when an active YouTube download is aborted by a deletion request."""


class _YtDlpLogger:
    """Route yt-dlp diagnostics to Python logging without progress bar noise."""

    @staticmethod
    def _is_progress_line(msg: str) -> bool:
        return msg.startswith("[download]") and "%" in msg

    def debug(self, msg: str) -> None:
        if msg and not self._is_progress_line(msg):
            logger.debug("[yt-dlp] %s", msg)

    def info(self, msg: str) -> None:
        if msg and not self._is_progress_line(msg):
            logger.info("[yt-dlp] %s", msg)

    def warning(self, msg: str) -> None:
        if msg:
            logger.warning("[yt-dlp] %s", msg)

    def error(self, msg: str) -> None:
        if msg:
            logger.error("[yt-dlp] %s", msg)


def _retry_sleep_http(attempt: int) -> float:
    return min(10.0, float(2 ** max(0, attempt - 1)))


def _retry_sleep_extractor(attempt: int) -> float:
    return min(5.0, float(max(1, attempt)))


def _base_ydl_opts() -> dict:
    """Common yt-dlp options enabling EJS challenge solving, logging, and retries."""
    opts: dict = {
        "noplaylist": True,
        "quiet": True,
        "no_warnings": False,
        "logger": _YtDlpLogger(),
        "retries": 10,
        "fragment_retries": 10,
        "extractor_retries": 3,
        "file_access_retries": 3,
        "retry_sleep_functions": {
            "http": _retry_sleep_http,
            "fragment": _retry_sleep_http,
            "extractor": _retry_sleep_extractor,
        },
    }
    deno_path = shutil.which("deno")
    if deno_path:
        opts["js_runtimes"] = {"deno": {"path": deno_path}}
    else:
        logger.warning(
            "deno not found on PATH; YouTube JS challenge solving (yt-dlp-ejs) may fail with HTTP 403."
        )
    return opts


class YouTubeDownloadResult(BaseModel):
    youtube_id: str
    canonical_url: str
    title: str
    uploader: str | None = None
    duration_seconds: float | None = None
    output_path: str
    file_size_bytes: int


def extract_youtube_video_id(raw_url: str) -> str:
    """Validate a single YouTube video URL and return its 11-character video ID."""
    trimmed = raw_url.strip()
    if not trimmed:
        raise ValueError("YouTube URL cannot be empty.")

    parsed = urlparse(trimmed)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("Enter a valid http(s) YouTube URL.")

    host = (parsed.hostname or "").lower()
    if host not in _YOUTUBE_HOSTS:
        raise ValueError(f"Unsupported host '{host}'. Provide a youtube.com or youtu.be URL.")

    candidate_id: str | None = None
    path_parts = [p for p in parsed.path.split("/") if p]

    if host in {"youtu.be", "www.youtu.be"}:
        if path_parts:
            candidate_id = path_parts[0]
    else:
        if path_parts and path_parts[0] == "playlist":
            raise ValueError(
                "Playlist URLs are not supported yet; provide a single YouTube video URL."
            )
        if path_parts and path_parts[0] in {"shorts", "live", "embed", "v"} and len(path_parts) >= 2:
            candidate_id = path_parts[1]
        elif parsed.path in {"/watch", "/watch/"} or not path_parts:
            query_v = parse_qs(parsed.query).get("v", [])
            if query_v:
                candidate_id = query_v[0]

    if not candidate_id or not _YOUTUBE_ID_RE.match(candidate_id):
        raise ValueError(
            "Could not extract a valid 11-character YouTube video ID from the URL."
        )

    return candidate_id


def canonical_youtube_url(youtube_id: str) -> str:
    return f"https://www.youtube.com/watch?v={youtube_id}"


def deterministic_youtube_paths(youtube_id: str, upload_dir: Path) -> tuple[str, Path, str]:
    """Return (relative_posix_path, absolute_target_path, deterministic_file_id)."""
    rel_posix = f"youtube/{youtube_id}.mp4"
    target_path = upload_dir / rel_posix
    file_id = str(uuid.uuid5(uuid.NAMESPACE_URL, rel_posix))
    return rel_posix, target_path, file_id


def _extract_title_and_channel(
    info: dict | None,
    fallback_title: str | None = None,
) -> tuple[str | None, str | None, float | None]:
    if not isinstance(info, dict):
        return fallback_title, None, None
    raw_title = info.get("title")
    title = str(raw_title).strip() if raw_title else fallback_title
    raw_channel = info.get("channel") or info.get("uploader")
    channel = str(raw_channel).strip() if raw_channel else None
    duration_raw = info.get("duration")
    duration = float(duration_raw) if isinstance(duration_raw, (int, float)) and duration_raw > 0 else None
    return title, channel, duration


def fetch_youtube_metadata(url: str) -> tuple[str | None, str | None, float | None]:
    """Fetch lightweight YouTube metadata (title, channel name, duration) without downloading."""
    import yt_dlp

    yt_id = extract_youtube_video_id(url)
    watch_url = canonical_youtube_url(yt_id)
    ydl_opts = {**_base_ydl_opts(), "skip_download": True}
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(watch_url, download=False)
    return _extract_title_and_channel(info, fallback_title=yt_id)


def download_youtube_video(
    url: str,
    target_path: Path,
    max_height: int = 720,
    on_progress: Callable[[int, str], None] | None = None,
    on_metadata: Callable[[str, str | None, float | None], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> YouTubeDownloadResult:
    """Download a single YouTube video (preferring <=max_height H.264 + AAC) cleanly via yt-dlp."""
    import yt_dlp  # Lazy import so module remains lightweight for non-download paths

    yt_id = extract_youtube_video_id(url)
    watch_url = canonical_youtube_url(yt_id)

    target_path.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = target_path.parent / f".{yt_id}.staging"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    # Prefer H.264 + AAC <= max_height so FFmpeg HLS segmentation uses stream-copy (-c:v copy)
    format_selector = (
        f"bestvideo[vcodec^=avc1][ext=mp4][height<={max_height}]"
        f"+bestaudio[acodec^=mp4a][ext=m4a]/"
        f"best[vcodec^=avc1][ext=mp4][height<={max_height}]/"
        f"bestvideo[height<={max_height}]+bestaudio/"
        f"best[height<={max_height}]/best"
    )

    last_pct = 0
    last_emit = 0.0
    metadata_emitted = False

    def _progress_hook(info: dict) -> None:
        nonlocal last_pct, last_emit, metadata_emitted
        if should_cancel and should_cancel():
            raise DownloadCancelledError("Video was deleted while downloading.")
        if not metadata_emitted and on_metadata:
            info_dict = info.get("info_dict")
            hook_title, hook_channel, hook_duration = _extract_title_and_channel(info_dict)
            if hook_title or hook_channel:
                metadata_emitted = True
                on_metadata(hook_title or yt_id, hook_channel, hook_duration)
        if not on_progress:
            return
        state = info.get("status")
        if state == "downloading":
            total = info.get("total_bytes") or info.get("total_bytes_estimate") or 0
            downloaded = info.get("downloaded_bytes") or 0
            if total > 0:
                pct = min(95, max(5, int((downloaded / total) * 95)))
            else:
                pct = min(90, max(10, last_pct + 2))
            now = time.monotonic()
            if pct - last_pct >= 2 or now - last_emit >= 1.2:
                last_pct = pct
                last_emit = now
                speed = info.get("speed")
                speed_txt = f" ({speed / (1024 * 1024):.1f} MB/s)" if speed else ""
                on_progress(pct, f"Downloading YouTube stream{speed_txt}")
        elif state == "finished":
            on_progress(96, "Muxing downloaded video & audio tracks")

    if on_progress:
        on_progress(2, f"Fetching stream metadata for {yt_id}")

    ydl_opts = {
        **_base_ydl_opts(),
        "format": format_selector,
        "merge_output_format": "mp4",
        "outtmpl": str(staging_dir / f"{yt_id}.%(ext)s"),
        "progress_hooks": [_progress_hook],
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(watch_url, download=True)

        downloaded_files = sorted(
            [p for p in staging_dir.iterdir() if p.is_file() and p.stat().st_size > 0]
        )
        if not downloaded_files:
            raise RuntimeError("yt-dlp completed without producing an output video file.")

        if should_cancel and should_cancel():
            raise DownloadCancelledError("Video was deleted while downloading.")

        preferred_mp4 = next((p for p in downloaded_files if p.suffix.lower() == ".mp4"), downloaded_files[0])
        shutil.move(str(preferred_mp4), str(target_path))
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)

    title, channel, duration = _extract_title_and_channel(info, fallback_title=yt_id)
    resolved_title = title or yt_id
    if not metadata_emitted and on_metadata:
        metadata_emitted = True
        on_metadata(resolved_title, channel, duration)

    if on_progress:
        on_progress(100, f"Downloaded '{resolved_title}'")

    return YouTubeDownloadResult(
        youtube_id=yt_id,
        canonical_url=watch_url,
        title=resolved_title,
        uploader=channel,
        duration_seconds=duration,
        output_path=str(target_path),
        file_size_bytes=target_path.stat().st_size,
    )

