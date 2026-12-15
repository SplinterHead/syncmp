import os
import re
from pathlib import Path

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import FileResponse

from backend.app.config import settings

router = APIRouter(prefix="/api/hls", tags=["hls"])

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_SAFE_ASSET_RE = re.compile(r"^[A-Za-z0-9_.-]+$")

_MEDIA_TYPES = {
    ".m3u8": "application/vnd.apple.mpegurl",
    ".ts": "video/mp2t",
    ".m4s": "video/iso.segment",
    ".mp4": "video/mp4",
}


class NASFileResponse(FileResponse):
    """FileResponse tuned for NAS-backed media with 512 KB read chunks to cut network IOPS."""

    chunk_size = 512 * 1024


def _resolve_hls_asset(file_id: str, asset_name: str) -> tuple[Path, str, os.stat_result]:
    """Validate and resolve a path inside settings.hls_dir / file_id."""
    if not _SAFE_ID_RE.match(file_id) or not _SAFE_ASSET_RE.match(asset_name):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid HLS stream identifier or asset name.",
        )

    suffix = Path(asset_name).suffix.lower()
    media_type = _MEDIA_TYPES.get(suffix)
    if not media_type:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported HLS asset extension '{suffix}'.",
        )

    base_dir = (settings.hls_dir / file_id).resolve()
    target = (base_dir / asset_name).resolve()
    if target.parent != base_dir:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"HLS asset '{file_id}/{asset_name}' not found.",
        )
    try:
        st = target.stat()
    except OSError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"HLS asset '{file_id}/{asset_name}' not found.",
        ) from exc
    if not os.path.isfile(target):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"HLS asset '{file_id}/{asset_name}' not found.",
        )

    return target, media_type, st


@router.get("/{file_id}/{asset_name}")
async def get_hls_asset(file_id: str, asset_name: str) -> FileResponse:
    """Serve VOD HLS playlists (.m3u8), fMP4 fragments (.m4s, .mp4), and transport streams (.ts)."""
    target, media_type, st = _resolve_hls_asset(file_id, asset_name)
    cache_control = (
        "public, max-age=3600"
        if target.suffix.lower() == ".m3u8"
        else "public, max-age=86400, immutable"
    )
    return NASFileResponse(
        target,
        media_type=media_type,
        stat_result=st,
        headers={
            "Cache-Control": cache_control,
            "Accept-Ranges": "bytes",
        },
    )

