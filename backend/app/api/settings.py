import logging
from typing import Any

from fastapi import APIRouter, Body, HTTPException, status
from pydantic import BaseModel, ValidationError

from backend.app.services.hardware import (
    HardwareInventory,
    STTExecutionPlan,
    get_hardware_inventory,
    probe_hardware_inventory,
    publish_hardware_inventory,
    resolve_stt_execution_plan,
)
from backend.app.services.hls import clear_encoder_probe_cache
from backend.app.services.runtime_settings import (
    RuntimePipelineSettings,
    get_default_settings,
    get_effective_settings,
    reset_runtime_settings,
    update_runtime_settings,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/settings", tags=["settings"])


class SettingsResponse(BaseModel):
    values: RuntimePipelineSettings
    defaults: RuntimePipelineSettings
    hardware: HardwareInventory
    resolved_stt: STTExecutionPlan


def _build_settings_response(
    values: RuntimePipelineSettings | None = None,
    hardware: HardwareInventory | None = None,
) -> SettingsResponse:
    effective = values or get_effective_settings()
    defaults = get_default_settings()
    hw = hardware or get_hardware_inventory(prefer_worker=True)
    resolved_stt = resolve_stt_execution_plan(runtime_cfg=effective, hardware_inventory=hw)
    return SettingsResponse(
        values=effective,
        defaults=defaults,
        hardware=hw,
        resolved_stt=resolved_stt,
    )


@router.get("", response_model=SettingsResponse)
async def read_settings() -> SettingsResponse:
    """Return effective runtime settings, env defaults, hardware inventory, and resolved STT target."""
    return _build_settings_response()


@router.patch("", response_model=SettingsResponse)
async def patch_settings(payload: dict[str, Any] = Body(...)) -> SettingsResponse:
    """Validate partial runtime setting overrides and persist atomically."""
    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Request body must be a JSON object.",
        )

    try:
        updated = update_runtime_settings(payload)
    except (ValueError, ValidationError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    if any(k in payload for k in ("gpu_enabled", "gpu_device_index", "hls_video_encoder")):
        clear_encoder_probe_cache()

    return _build_settings_response(values=updated)


@router.post("/reset", response_model=SettingsResponse)
async def reset_settings() -> SettingsResponse:
    """Clear all runtime overrides back to config.py / SYNCMP_* environment defaults."""
    defaults = reset_runtime_settings()
    clear_encoder_probe_cache()
    return _build_settings_response(values=defaults)


def _refresh_hardware_via_worker_or_local() -> HardwareInventory:
    """Trigger hardware re-probe on live Celery worker, falling back to local probe."""
    try:
        from backend.celery_app import celery_app
        from backend.tasks.pipeline import probe_hardware_task

        ping = celery_app.control.inspect(timeout=0.6).ping()
        if ping:
            async_res = probe_hardware_task.apply_async()
            raw = async_res.get(timeout=8.0)
            return HardwareInventory.model_validate(raw)
    except Exception as exc:
        logger.debug("Worker hardware probe unavailable (%s); probing locally.", exc)

    clear_encoder_probe_cache()
    inv = probe_hardware_inventory(host_source="local")
    publish_hardware_inventory(inv)
    return inv


@router.post("/hardware/refresh", response_model=SettingsResponse)
async def refresh_hardware() -> SettingsResponse:
    """Re-probe GPUs and encoders on the worker (or local host) and return refreshed state."""
    inv = _refresh_hardware_via_worker_or_local()
    return _build_settings_response(hardware=inv)
