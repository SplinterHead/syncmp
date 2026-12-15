import gc
import logging
from typing import Any

from celery import Task

from backend.app.models import ProcessingProgressEvent, ProcessingStage
from backend.app.services.events import is_job_cancelled, publish_progress_event

logger = logging.getLogger(__name__)


def purge_gpu_memory() -> None:
    """Explicitly deallocate garbage and purge GPU caches across CUDA and Apple Silicon MPS."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            logger.info("Purged CUDA cache memory.")
        elif (
            hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
            and hasattr(torch, "mps")
            and hasattr(torch.mps, "empty_cache")
        ):
            torch.mps.empty_cache()
            logger.info("Purged Apple Silicon MPS cache memory.")
    except ImportError:
        pass
    except RuntimeError as exc:
        logger.debug("Skipping GPU cache purge: %s", exc)


class GPUSequentialTask(Task):
    """Base Celery task enforcing explicit VRAM clearance and granular Redis progress dispatch."""

    abstract = True

    def emit_progress(
        self,
        session_id: str,
        video_id: str,
        stage: ProcessingStage,
        progress: int,
        detail: str | None = None,
    ) -> None:
        """Publish a granular SSE progress event via Redis Pub/Sub."""
        if is_job_cancelled(video_id):
            return
        event = ProcessingProgressEvent(
            session_id=session_id,
            video_id=video_id,
            stage=stage,
            progress=progress,
            detail=detail,
        )
        publish_progress_event(event)

    def on_success(self, retval: Any, task_id: str, args: tuple, kwargs: dict) -> None:
        purge_gpu_memory()
        super().on_success(retval, task_id, args, kwargs)

    def on_failure(
        self,
        exc: Exception,
        task_id: str,
        args: tuple,
        kwargs: dict,
        einfo: Any,
    ) -> None:
        purge_gpu_memory()
        logger.error(f"Task {task_id} failed with error: {exc}")
        super().on_failure(exc, task_id, args, kwargs, einfo)

