import logging
import time
from pathlib import Path
from typing import Any

from celery import chain
from celery.exceptions import Ignore

from backend.app.config import settings
from backend.app.models import ProcessingStage
from backend.app.services.audio import extract_normalized_wav
from backend.app.services.hls import is_hls_playlist_ready, segment_video_to_hls
from backend.app.services.ocr import extract_chat_ocr_events
from backend.app.services.runtime_settings import get_effective_settings
from backend.app.services.scene_detect import detect_video_scenes, load_scenes_result
from backend.app.services.stt import transcribe_audio_whisper
from backend.app.services.sync import add_video_to_global_timeline, compute_ocr_sync_manifest
from backend.app.services.events import is_job_cancelled, update_active_job_metadata
from backend.app.services.library import find_session_for_video
from backend.app.services.thumbnail import (
    extract_video_thumbnail,
    find_uploaded_file_by_id,
    probe_video_duration,
    read_video_meta,
    update_video_meta,
)
from backend.app.services.youtube import DownloadCancelledError, download_youtube_video, fetch_youtube_metadata
from backend.celery_app import celery_app
from backend.tasks.base import GPUSequentialTask, purge_gpu_memory

logger = logging.getLogger(__name__)


def _abort_if_cancelled(video_id: str) -> None:
    """Stop executing the Celery chain cleanly when a video has been deleted."""
    if is_job_cancelled(video_id):
        logger.info("Aborting task for cancelled/deleted video_id=%s", video_id)
        raise Ignore()


def _resolve_video_path(video_data: dict[str, Any]) -> Path:
    """Locate input video file from video_data payload."""
    if "video_path" in video_data and Path(video_data["video_path"]).exists():
        return Path(video_data["video_path"])

    # Attempt lookup via deterministic video_id (UUIDv5)
    video_id = video_data.get("video_id") or ""
    if video_id:
        found_by_id = find_uploaded_file_by_id(video_id)
        if found_by_id and found_by_id.exists():
            return found_by_id

    rel_path = video_data.get("relative_path") or video_data.get("filename") or ""
    candidate = settings.upload_dir / rel_path
    if candidate.exists():
        return candidate

    # Search by filename in upload directory
    filename = video_data.get("filename") or video_id
    for path in settings.upload_dir.rglob("*"):
        if path.is_file() and (path.name == filename or path.stem == filename):
            return path

    raise FileNotFoundError(f"Could not locate video file for payload: {video_data}")


def _find_existing_artifact(video_id: str, filename: str) -> Path | None:
    """Locate a non-empty cached pipeline artifact across sessions for idempotency."""
    if not settings.processing_dir.exists():
        return None
    for candidate in settings.processing_dir.rglob(f"{video_id}/{filename}"):
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    return None


@celery_app.task(base=GPUSequentialTask, bind=True, name="tasks.extract_audio")
def extract_audio_task(self, video_data: dict[str, Any]) -> dict[str, Any]:
    session_id = video_data.get("session_id", "default")
    video_id = video_data.get("video_id", "unknown")
    _abort_if_cancelled(video_id)

    self.emit_progress(
        session_id=session_id,
        video_id=video_id,
        stage=ProcessingStage.AUDIO_EXTRACT,
        progress=5,
        detail="Locating video container and probing audio stream",
    )

    try:
        video_path = _resolve_video_path(video_data)
        out_wav = settings.processing_dir / session_id / video_id / "audio_16k.wav"

        existing_wav = (
            None if video_data.get("force_reprocess") else _find_existing_artifact(video_id, "audio_16k.wav")
        )
        if existing_wav is not None:
            duration_hint = probe_video_duration(video_path, video_id) or 0.0
            self.emit_progress(
                session_id=session_id,
                video_id=video_id,
                stage=ProcessingStage.AUDIO_EXTRACT,
                progress=100,
                detail="Reusing existing 16kHz mono WAV",
            )
            video_data["video_path"] = str(video_path)
            video_data["wav_path"] = str(existing_wav)
            video_data["duration_seconds"] = duration_hint
            video_data["audio_extracted"] = True
            return video_data

        existing_transcript = (
            None if video_data.get("force_reprocess") else _find_existing_artifact(video_id, "transcript.json")
        )
        if existing_transcript is not None:
            duration_hint = probe_video_duration(video_path, video_id) or 0.0
            self.emit_progress(
                session_id=session_id,
                video_id=video_id,
                stage=ProcessingStage.AUDIO_EXTRACT,
                progress=100,
                detail="Skipping WAV extraction (reusing existing Whisper transcript)",
            )
            video_data["video_path"] = str(video_path)
            video_data["duration_seconds"] = duration_hint
            video_data["audio_extracted"] = True
            return video_data

        if video_data.get("skip_stt"):
            duration_hint = probe_video_duration(video_path, video_id) or 0.0
            self.emit_progress(
                session_id=session_id,
                video_id=video_id,
                stage=ProcessingStage.AUDIO_EXTRACT,
                progress=100,
                detail="Skipped audio extraction (OCR-only sync mode)",
            )
            video_data["video_path"] = str(video_path)
            video_data["duration_seconds"] = duration_hint
            video_data["audio_extracted"] = False
            return video_data

        self.emit_progress(
            session_id=session_id,
            video_id=video_id,
            stage=ProcessingStage.AUDIO_EXTRACT,
            progress=25,
            detail=f"Extracting 16kHz mono PCM stream from '{video_path.name}' via FFmpeg",
        )

        extraction_result = extract_normalized_wav(video_path, out_wav)

        self.emit_progress(
            session_id=session_id,
            video_id=video_id,
            stage=ProcessingStage.AUDIO_EXTRACT,
            progress=100,
            detail=f"Extracted {round(extraction_result.duration_seconds, 1)}s audio ({round(extraction_result.file_size_bytes / (1024*1024), 2)} MB WAV)",
        )

        video_data["video_path"] = str(video_path)
        video_data["wav_path"] = str(out_wav)
        video_data["duration_seconds"] = extraction_result.duration_seconds
        video_data["audio_extracted"] = True
        return video_data

    except Ignore:
        raise
    except Exception as exc:
        _abort_if_cancelled(video_id)
        self.emit_progress(
            session_id=session_id,
            video_id=video_id,
            stage=ProcessingStage.FAILED,
            progress=0,
            detail=f"Audio extraction failed: {str(exc)}",
        )
        raise


@celery_app.task(base=GPUSequentialTask, bind=True, name="tasks.transcribe_speech")
def transcribe_speech_task(self, video_data: dict[str, Any]) -> dict[str, Any]:
    session_id = video_data.get("session_id", "default")
    video_id = video_data.get("video_id", "unknown")
    _abort_if_cancelled(video_id)

    if video_data.get("skip_stt"):
        self.emit_progress(
            session_id=session_id,
            video_id=video_id,
            stage=ProcessingStage.STT,
            progress=100,
            detail="Skipped Whisper STT (OCR-only sync mode)",
        )
        video_data["stt_completed"] = False
        return video_data

    out_json = settings.processing_dir / session_id / video_id / "transcript.json"
    duration_hint = video_data.get("duration_seconds")

    existing_json = (
        None if video_data.get("force_reprocess") else _find_existing_artifact(video_id, "transcript.json")
    )
    if existing_json is not None:
        self.emit_progress(
            session_id=session_id,
            video_id=video_id,
            stage=ProcessingStage.STT,
            progress=100,
            detail="Reusing existing Whisper transcript",
        )
        video_data["transcript_path"] = str(existing_json)
        video_data["stt_completed"] = True
        return video_data

    wav_path_str = video_data.get("wav_path")
    if not wav_path_str or not Path(wav_path_str).exists():
        raise FileNotFoundError(f"Required WAV file not found: {wav_path_str}")

    wav_path = Path(wav_path_str)

    def on_stt_progress(pct: int, msg: str) -> None:
        self.emit_progress(
            session_id=session_id,
            video_id=video_id,
            stage=ProcessingStage.STT,
            progress=pct,
            detail=msg,
        )

    try:
        eff = get_effective_settings()
        result = transcribe_audio_whisper(
            wav_path=wav_path,
            output_json_path=out_json,
            model_size=video_data.get("stt_model_size") or eff.stt_model_size,
            language=eff.stt_language,
            beam_size=eff.stt_beam_size,
            total_duration_hint=duration_hint,
            gpu_enabled=video_data.get("gpu_enabled", eff.gpu_enabled),
            gpu_device_index=video_data.get("gpu_device_index", eff.gpu_device_index),
            on_progress=on_stt_progress,
        )

        video_data["transcript_path"] = str(out_json)
        video_data["transcript_segments_count"] = result.total_segments
        video_data["detected_language"] = result.language
        video_data["stt_completed"] = True
        return video_data

    except Ignore:
        raise
    except Exception as exc:
        _abort_if_cancelled(video_id)
        self.emit_progress(
            session_id=session_id,
            video_id=video_id,
            stage=ProcessingStage.FAILED,
            progress=0,
            detail=f"Speech-to-text failed: {str(exc)}",
        )
        raise


@celery_app.task(base=GPUSequentialTask, bind=True, name="tasks.detect_scenes")
def detect_scenes_task(self, video_data: dict[str, Any]) -> dict[str, Any]:
    session_id = video_data.get("session_id", "default")
    video_id = video_data.get("video_id", "unknown")
    _abort_if_cancelled(video_id)

    def on_scene_progress(pct: int, msg: str) -> None:
        self.emit_progress(
            session_id=session_id,
            video_id=video_id,
            stage=ProcessingStage.SCENE_DETECT,
            progress=pct,
            detail=msg,
        )

    try:
        video_path = _resolve_video_path(video_data)
        thumb_path = settings.thumbnails_dir / f"{video_id}.jpg"
        if not thumb_path.is_file() or thumb_path.stat().st_size == 0:
            try:
                extract_video_thumbnail(video_path, thumb_path)
            except Exception as exc:
                logger.debug("Skipped thumbnail backfill for %s: %s", video_id, exc)

        existing_scenes = (
            None
            if video_data.get("force_reprocess")
            else _find_existing_artifact(video_id, "scenes.json")
        )
        if existing_scenes is not None:
            loaded = load_scenes_result(video_id)
            count = loaded.total_scenes if loaded else 1
            update_active_job_metadata(video_id, scene_count=count, scenes_ready=True)
            on_scene_progress(100, f"Detected {count} scene segments")
            video_data["scenes_json_path"] = str(existing_scenes)
            video_data["scene_count"] = count
            video_data["scenes_completed"] = True
            return video_data

        eff = get_effective_settings()
        out_json = settings.processing_dir / session_id / video_id / "scenes.json"
        scene_result = detect_video_scenes(
            video_path=video_path,
            output_json_path=out_json,
            video_id=video_id,
            detector=eff.scene_detector,
            transnet_threshold=eff.scene_transnet_threshold,
            min_length_seconds=eff.scene_min_length_seconds,
            adaptive_threshold=eff.scene_adaptive_threshold,
            frame_skip=eff.scene_frame_skip,
            downscale_factor=eff.scene_downscale_factor,
            gpu_enabled=video_data.get("gpu_enabled", eff.gpu_enabled),
            gpu_device_index=video_data.get("gpu_device_index", eff.gpu_device_index),
            on_progress=on_scene_progress,
        )

        update_active_job_metadata(video_id, scene_count=scene_result.total_scenes, scenes_ready=True)
        on_scene_progress(100, f"Detected {scene_result.total_scenes} scene segments")
        video_data["video_path"] = str(video_path)
        video_data["scenes_json_path"] = scene_result.output_json_path
        video_data["scene_count"] = scene_result.total_scenes
        video_data["scenes_completed"] = True
        return video_data

    except Ignore:
        raise
    except Exception as exc:
        _abort_if_cancelled(video_id)
        self.emit_progress(
            session_id=session_id,
            video_id=video_id,
            stage=ProcessingStage.FAILED,
            progress=0,
            detail=f"Scene detection failed: {str(exc)}",
        )
        raise


@celery_app.task(base=GPUSequentialTask, bind=True, name="tasks.extract_ocr_chat")
def extract_ocr_chat_task(self, video_data: dict[str, Any]) -> dict[str, Any]:
    session_id = video_data.get("session_id", "default")
    video_id = video_data.get("video_id", "unknown")
    _abort_if_cancelled(video_id)

    def on_ocr_progress(pct: int, msg: str) -> None:
        self.emit_progress(
            session_id=session_id,
            video_id=video_id,
            stage=ProcessingStage.OCR,
            progress=pct,
            detail=msg,
        )

    try:
        video_path = _resolve_video_path(video_data)
        existing_ocr = (
            None
            if video_data.get("force_reprocess")
            else _find_existing_artifact(video_id, "ocr_events.json")
        )
        if existing_ocr is not None:
            on_ocr_progress(100, "Reusing existing OCR chat records")
            try:
                add_video_to_global_timeline(video_id)
            except Exception as exc:
                logger.warning("Global timeline incremental update failed for %s: %s", video_id, exc)
            video_data["ocr_json_path"] = str(existing_ocr)
            video_data["ocr_completed"] = True
            return video_data

        eff = get_effective_settings()
        out_json = settings.processing_dir / session_id / video_id / "ocr_events.json"
        ocr_result = extract_chat_ocr_events(
            video_path=video_path,
            output_json_path=out_json,
            video_id=video_id,
            sample_fps=eff.ocr_sample_fps,
            ocr_engine=eff.ocr_engine,
            color_gate_enabled=eff.ocr_color_gate_enabled,
            dynamic_region_snap=eff.ocr_dynamic_region_snap,
            multiline_merge=eff.ocr_multiline_merge,
            cooldown_seconds=eff.ocr_cooldown_seconds,
            upscale_factor=eff.ocr_upscale_factor,
            gpu_enabled=video_data.get("gpu_enabled", eff.gpu_enabled),
            gpu_device_index=video_data.get("gpu_device_index", eff.gpu_device_index),
            on_progress=on_ocr_progress,
        )

        purge_gpu_memory()
        _abort_if_cancelled(video_id)
        try:
            owner_sess = find_session_for_video(video_id)
            timeline = add_video_to_global_timeline(
                video_id,
                library_session_id=owner_sess.id if owner_sess else None,
            )
            video_data["global_timeline_entries"] = timeline.total_matching_entries
        except Exception as exc:
            logger.warning("Global timeline incremental update failed for %s: %s", video_id, exc)
        video_data["video_path"] = str(video_path)
        video_data["ocr_json_path"] = ocr_result.output_json_path
        video_data["ocr_events_count"] = ocr_result.total_events
        video_data["ocr_completed"] = True
        return video_data

    except Ignore:
        raise
    except Exception as exc:
        _abort_if_cancelled(video_id)
        self.emit_progress(
            session_id=session_id,
            video_id=video_id,
            stage=ProcessingStage.FAILED,
            progress=0,
            detail=f"OCR extraction failed: {str(exc)}",
        )
        raise


@celery_app.task(base=GPUSequentialTask, bind=True, name="tasks.transcode_hls")
def transcode_hls_task(self, video_data: dict[str, Any]) -> dict[str, Any]:
    session_id = video_data.get("session_id", "default")
    video_id = video_data.get("video_id", "unknown")
    _abort_if_cancelled(video_id)

    def on_hls_progress(pct: int, msg: str) -> None:
        self.emit_progress(
            session_id=session_id,
            video_id=video_id,
            stage=ProcessingStage.HLS_TRANSCODE,
            progress=pct,
            detail=msg,
        )

    try:
        video_path = _resolve_video_path(video_data)
        output_dir = settings.hls_dir / video_id
        playlist_path = output_dir / "playlist.m3u8"

        if not video_data.get("force_reprocess") and is_hls_playlist_ready(playlist_path):
            on_hls_progress(100, "Reusing existing HLS stream")
            video_data["video_path"] = str(video_path)
            video_data["hls_playlist_path"] = str(playlist_path)
            video_data["hls_url"] = f"/api/hls/{video_id}/playlist.m3u8"
            video_data["hls_completed"] = True
            return video_data

        eff = get_effective_settings()
        result = segment_video_to_hls(
            video_path=video_path,
            output_dir=output_dir,
            file_id=video_id,
            segment_seconds=eff.hls_segment_seconds,
            max_height=eff.hls_max_height,
            preferred_encoder=eff.hls_video_encoder,
            segment_type=eff.hls_segment_type,
            gpu_enabled=video_data.get("gpu_enabled", eff.gpu_enabled),
            gpu_device_index=video_data.get("gpu_device_index", eff.gpu_device_index),
            on_progress=on_hls_progress,
        )

        purge_gpu_memory()
        _abort_if_cancelled(video_id)
        video_data["video_path"] = str(video_path)
        video_data["hls_playlist_path"] = result.playlist_path
        video_data["hls_url"] = f"/api/hls/{video_id}/playlist.m3u8"
        video_data["hls_segments"] = result.segment_count
        video_data["hls_encoder"] = result.video_encoder
        video_data["hls_completed"] = True
        return video_data

    except Ignore:
        raise
    except Exception as exc:
        _abort_if_cancelled(video_id)
        self.emit_progress(
            session_id=session_id,
            video_id=video_id,
            stage=ProcessingStage.FAILED,
            progress=0,
            detail=f"HLS segmentation failed: {str(exc)}",
        )
        raise


@celery_app.task(base=GPUSequentialTask, bind=True, name="tasks.compile_sync_manifest")
def compile_sync_manifest_task(self, video_data: dict[str, Any]) -> dict[str, Any]:
    session_id = video_data.get("session_id", "default")
    video_id = video_data.get("video_id", "unknown")
    _abort_if_cancelled(video_id)

    try:
        self.emit_progress(
            session_id=session_id,
            video_id=video_id,
            stage=ProcessingStage.SYNC_MANIFEST,
            progress=25,
            detail="Matching OCR chat & event anchors across streams",
        )

        owner_sess = find_session_for_video(video_id)
        manifest = compute_ocr_sync_manifest(
            library_session_id=owner_sess.id if owner_sess else None
        )
        entry = next((v for v in manifest.videos if v.file_id == video_id), None)

        self.emit_progress(
            session_id=session_id,
            video_id=video_id,
            stage=ProcessingStage.SYNC_MANIFEST,
            progress=100,
            detail=(
                f"Sync manifest compiled ({manifest.synced_count}/{manifest.total_videos} streams aligned"
                + (f", offset +{entry.offset_seconds}s" if entry and entry.sync_status == "synced" else "")
                + ")"
            ),
        )

        self.emit_progress(
            session_id=session_id,
            video_id=video_id,
            stage=ProcessingStage.COMPLETED,
            progress=100,
            detail="Video pipeline finished successfully",
        )

        if get_effective_settings().hls_cleanup_wav_after_pipeline:
            wav_path_str = video_data.get("wav_path")
            if wav_path_str:
                wav_path = Path(wav_path_str)
                if wav_path.is_file():
                    try:
                        wav_path.unlink()
                        logger.info("Purged intermediate 16kHz WAV to save disk: %s", wav_path)
                    except OSError:
                        pass

        video_data["offset_seconds"] = entry.offset_seconds if entry else 0.0
        video_data["sync_status"] = entry.sync_status if entry else "unmatched"
        video_data["pipeline_status"] = "success"
        return video_data

    except Ignore:
        raise
    except Exception as exc:
        _abort_if_cancelled(video_id)
        self.emit_progress(
            session_id=session_id,
            video_id=video_id,
            stage=ProcessingStage.FAILED,
            progress=0,
            detail=f"Sync manifest compilation failed: {str(exc)}",
        )
        raise


@celery_app.task(base=GPUSequentialTask, bind=True, name="tasks.download_youtube")
def download_youtube_task(self, video_data: dict[str, Any]) -> dict[str, Any]:
    session_id = video_data.get("session_id", "default")
    video_id = video_data.get("video_id", "unknown")
    _abort_if_cancelled(video_id)
    youtube_url = video_data.get("youtube_url", "")
    target_path = Path(video_data["video_path"])

    def on_download_progress(pct: int, msg: str) -> None:
        self.emit_progress(
            session_id=session_id,
            video_id=video_id,
            stage=ProcessingStage.DOWNLOAD,
            progress=pct,
            detail=msg,
        )

    def on_download_metadata(meta_title: str, meta_channel: str | None, meta_duration: float | None) -> None:
        update_fields: dict[str, object] = {
            "title": meta_title,
            "source_url": youtube_url,
        }
        if meta_channel:
            update_fields["channel_name"] = meta_channel
        if meta_duration:
            update_fields["duration_seconds"] = meta_duration
        update_video_meta(video_id, **update_fields)
        update_active_job_metadata(
            video_id,
            filename=f"{meta_title}.mp4",
            channel_name=meta_channel,
            source_url=youtube_url,
        )
        channel_suffix = f" ({meta_channel} on YouTube)" if meta_channel else ""
        self.emit_progress(
            session_id=session_id,
            video_id=video_id,
            stage=ProcessingStage.DOWNLOAD,
            progress=4,
            detail=f"Downloading '{meta_title}'{channel_suffix}",
        )

    try:
        if (
            target_path.is_file()
            and target_path.stat().st_size > 0
            and not video_data.get("force_reprocess")
        ):
            cached_meta = read_video_meta(video_id)
            cached_title = cached_meta.get("title")
            cached_channel = cached_meta.get("channel_name")
            duration = probe_video_duration(target_path, video_id)
            if not cached_title or not cached_channel:
                try:
                    fetched_title, fetched_channel, fetched_dur = fetch_youtube_metadata(youtube_url)
                    cached_title = cached_title or fetched_title
                    cached_channel = cached_channel or fetched_channel
                    duration = duration or fetched_dur
                    meta_patch: dict[str, object] = {"source_url": youtube_url}
                    if isinstance(cached_title, str) and cached_title:
                        meta_patch["title"] = cached_title
                    if isinstance(cached_channel, str) and cached_channel:
                        meta_patch["channel_name"] = cached_channel
                    if duration:
                        meta_patch["duration_seconds"] = duration
                    update_video_meta(video_id, **meta_patch)
                    update_active_job_metadata(
                        video_id,
                        filename=f"{cached_title}.mp4" if isinstance(cached_title, str) and cached_title else None,
                        channel_name=cached_channel if isinstance(cached_channel, str) else None,
                        source_url=youtube_url,
                    )
                except Exception as exc:
                    logger.debug("Skipped YouTube metadata backfill for %s: %s", video_id, exc)
            self.emit_progress(
                session_id=session_id,
                video_id=video_id,
                stage=ProcessingStage.DOWNLOAD,
                progress=100,
                detail="Reusing cached YouTube video file",
            )
            video_data["duration_seconds"] = duration
            if isinstance(cached_title, str) and cached_title:
                video_data["title"] = cached_title
            if isinstance(cached_channel, str) and cached_channel:
                video_data["channel_name"] = cached_channel
            video_data["downloaded"] = True
            return video_data

        dl_result = download_youtube_video(
            url=youtube_url,
            target_path=target_path,
            max_height=get_effective_settings().youtube_download_max_height,
            on_progress=on_download_progress,
            on_metadata=on_download_metadata,
            should_cancel=lambda: is_job_cancelled(video_id),
        )

        _abort_if_cancelled(video_id)

        try:
            extract_video_thumbnail(target_path, settings.thumbnails_dir / f"{video_id}.jpg")
        except Exception:
            pass

        probed_duration = dl_result.duration_seconds or probe_video_duration(target_path, video_id)
        meta_updates: dict[str, object] = {
            "duration_seconds": probed_duration,
            "title": dl_result.title,
            "source_url": dl_result.canonical_url,
        }
        if dl_result.uploader:
            meta_updates["channel_name"] = dl_result.uploader
        update_video_meta(video_id, **meta_updates)
        update_active_job_metadata(
            video_id,
            filename=f"{dl_result.title}.mp4",
            channel_name=dl_result.uploader,
            source_url=dl_result.canonical_url,
        )

        video_data["video_path"] = dl_result.output_path
        video_data["title"] = dl_result.title
        video_data["channel_name"] = dl_result.uploader
        video_data["duration_seconds"] = probed_duration
        video_data["downloaded"] = True
        return video_data

    except (Ignore, DownloadCancelledError):
        raise Ignore()
    except Exception as exc:
        _abort_if_cancelled(video_id)
        self.emit_progress(
            session_id=session_id,
            video_id=video_id,
            stage=ProcessingStage.FAILED,
            progress=0,
            detail=f"YouTube download failed: {str(exc)}",
        )
        raise


@celery_app.task(name="tasks.probe_hardware")
def probe_hardware_task() -> dict[str, Any]:
    """Re-probe worker GPUs and FFmpeg encoders on demand and publish to Redis."""
    from backend.app.services.hardware import (
        probe_hardware_inventory,
        publish_hardware_inventory,
    )
    from backend.app.services.hls import clear_encoder_probe_cache

    clear_encoder_probe_cache()
    inventory = probe_hardware_inventory(host_source="worker")
    publish_hardware_inventory(inventory)
    return inventory.model_dump()


def dispatch_sequential_video_pipeline(video_data: dict[str, Any]) -> Any:
    """Build and queue the strictly sequential Celery execution chain for a video."""
    video_data.setdefault("skip_stt", get_effective_settings().pipeline_skip_stt)
    pipeline_chain = chain(
        extract_audio_task.s(video_data),
        transcribe_speech_task.s(),
        detect_scenes_task.s(),
        extract_ocr_chat_task.s(),
        transcode_hls_task.s(),
        compile_sync_manifest_task.s(),
    )
    return pipeline_chain.apply_async()


def dispatch_youtube_ingestion_pipeline(video_data: dict[str, Any]) -> Any:
    """Queue YouTube download followed by the sequential processing pipeline."""
    video_data.setdefault("skip_stt", get_effective_settings().pipeline_skip_stt)
    pipeline_chain = chain(
        download_youtube_task.s(video_data),
        extract_audio_task.s(),
        transcribe_speech_task.s(),
        detect_scenes_task.s(),
        extract_ocr_chat_task.s(),
        transcode_hls_task.s(),
        compile_sync_manifest_task.s(),
    )
    return pipeline_chain.apply_async()
