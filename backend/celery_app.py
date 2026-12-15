import logging

from celery import Celery
from celery.signals import worker_ready

from backend.app.config import settings

logger = logging.getLogger(__name__)

celery_app = Celery(
    "life_sync_worker",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=["backend.tasks.pipeline"],
)

celery_app.conf.update(
    # Strict sequential task consumption to prevent concurrent GPU tasks
    worker_concurrency=1,
    worker_prefetch_multiplier=1,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    task_track_started=True,
    # Serialization
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    # Result expiration
    result_expires=86400,  # 24 hours
)


@worker_ready.connect
def _publish_worker_hardware_capabilities(**kwargs: object) -> None:
    """Probe worker GPUs & encoders on startup and publish capabilities to Redis."""
    try:
        from backend.app.services.hardware import (
            probe_hardware_inventory,
            publish_hardware_inventory,
        )

        inventory = probe_hardware_inventory(host_source="worker")
        publish_hardware_inventory(inventory)
    except Exception as exc:
        logger.warning("Failed to probe/publish worker hardware inventory: %s", exc)
