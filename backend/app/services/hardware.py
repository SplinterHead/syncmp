import csv
import ctypes
import importlib.util
import io
import logging
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import redis
from pydantic import BaseModel, Field

from backend.app.config import settings

logger = logging.getLogger(__name__)

HARDWARE_CAPABILITIES_REDIS_KEY = "syncmp:hardware:capabilities"

WhisperComputeType = Literal["float16", "int8", "int8_float32", "float32"]

# Estimated peak VRAM (MB) including CUDA context, VAD, and beam-search headroom
_WHISPER_ESTIMATED_VRAM_MB: dict[str, dict[str, int]] = {
    "tiny": {"int8": 320, "float16": 450, "int8_float32": 480, "float32": 650},
    "tiny.en": {"int8": 320, "float16": 450, "int8_float32": 480, "float32": 650},
    "base": {"int8": 450, "float16": 650, "int8_float32": 700, "float32": 950},
    "base.en": {"int8": 450, "float16": 650, "int8_float32": 700, "float32": 950},
    "small": {"int8": 950, "float16": 1400, "int8_float32": 1500, "float32": 2200},
    "small.en": {"int8": 950, "float16": 1400, "int8_float32": 1500, "float32": 2200},
    "medium": {"int8": 1800, "float16": 3100, "int8_float32": 3300, "float32": 5200},
    "medium.en": {"int8": 1800, "float16": 3100, "int8_float32": 3300, "float32": 5200},
    "large-v3-turbo": {"int8": 1550, "float16": 2500, "int8_float32": 2700, "float32": 4500},
    "turbo": {"int8": 1550, "float16": 2500, "int8_float32": 2700, "float32": 4500},
    "large-v3": {"int8": 2850, "float16": 4800, "int8_float32": 5100, "float32": 8200},
    "large-v2": {"int8": 2850, "float16": 4800, "int8_float32": 5100, "float32": 8200},
    "large": {"int8": 2850, "float16": 4800, "int8_float32": 5100, "float32": 8200},
}


class GPUDeviceInfo(BaseModel):
    index: int
    uuid: str | None = None
    name: str
    vendor: Literal["nvidia", "apple", "unknown"] = "nvidia"
    vram_total_mb: int = 0
    vram_free_mb: int = 0
    compute_capability: str | None = None
    supported_whisper_compute_types: list[str] = Field(default_factory=list)
    recommended_whisper_compute_type: WhisperComputeType = "float32"
    nvenc_supported: bool = False


class HardwareInventory(BaseModel):
    probed_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    host_source: Literal["worker", "local"] = "local"
    cuda_available: bool = False
    onnx_cuda_available: bool = False
    videotoolbox_available: bool = False
    gpus: list[GPUDeviceInfo] = Field(default_factory=list)
    default_gpu_index: int | None = None
    available_encoders: list[str] = Field(default_factory=list)


class STTExecutionPlan(BaseModel):
    device: Literal["cuda", "cpu"]
    device_index: int = 0
    compute_type: WhisperComputeType
    model_size: str
    estimated_vram_mb: int = 0
    reason: str
    vram_warning: str | None = None


def _parse_compute_capability(cap: str | None) -> tuple[int, int] | None:
    if not cap:
        return None
    parts = cap.strip().split(".")
    if len(parts) < 2:
        return None
    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        return None


def _safe_int(raw: str | None, default: int = 0) -> int:
    if not raw:
        return default
    cleaned = raw.strip()
    if not cleaned or cleaned.upper() in {"[N/A]", "N/A", "NONE", "[NOT SUPPORTED]"}:
        return default
    try:
        return int(float(cleaned))
    except ValueError:
        return default


def select_whisper_compute_type(
    compute_capability: str | None,
    supported_types: list[str] | set[str],
) -> WhisperComputeType:
    """Choose the fastest safe CTranslate2 Whisper compute type from SM version & capability list."""
    supported = {str(t).strip().lower() for t in supported_types if t}
    sm = _parse_compute_capability(compute_capability)

    if sm is not None:
        if sm >= (7, 0):
            # Volta / Turing / Ampere / Ada / Blackwell: Tensor Core FP16 preferred
            order: tuple[WhisperComputeType, ...] = ("float16", "int8", "int8_float32", "float32")
        elif sm >= (6, 0):
            # Pascal (SM 6.x): DP4A integer acceleration; avoid slow emulated FP16
            order = ("int8", "int8_float32", "float16", "float32")
        else:
            # Maxwell / legacy (< SM 6.0)
            order = ("int8_float32", "float32", "int8", "float16")
    else:
        order = ("float16", "int8", "int8_float32", "float32")

    if not supported:
        # When ctranslate2 could not report supported types, return architecture default
        return order[0]

    for candidate in order:
        if candidate in supported:
            return candidate
    return "float32"


def _query_nvidia_smi() -> list[dict[str, Any]]:
    """Query NVIDIA GPUs via nvidia-smi without assuming torch is installed."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,uuid,name,memory.total,memory.free,compute_cap",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []

    if proc.returncode != 0 or not proc.stdout.strip():
        return []

    devices: list[dict[str, Any]] = []
    reader = csv.reader(io.StringIO(proc.stdout.strip()))
    for row in reader:
        if len(row) < 6:
            continue
        idx = _safe_int(row[0], default=-1)
        if idx < 0:
            continue
        uuid_val = row[1].strip() or None
        name_val = row[2].strip() or f"NVIDIA GPU {idx}"
        total_mb = _safe_int(row[3], default=0)
        free_mb = _safe_int(row[4], default=0)
        cap_val = row[5].strip()
        if cap_val.upper() in {"[N/A]", "N/A", ""}:
            cap_val = ""
        devices.append(
            {
                "index": idx,
                "uuid": uuid_val,
                "name": name_val,
                "vram_total_mb": total_mb,
                "vram_free_mb": free_mb,
                "compute_capability": cap_val or None,
            }
        )
    return devices


def _query_torch_cuda_fallback() -> list[dict[str, Any]]:
    """Fallback GPU discovery via PyTorch if nvidia-smi is unavailable."""
    try:
        import torch

        if not torch.cuda.is_available():
            return []
        devices: list[dict[str, Any]] = []
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            total_mb = int(props.total_memory // (1024 * 1024))
            free_mb = total_mb
            try:
                free_bytes, _ = torch.cuda.mem_get_info(idx)
                free_mb = int(free_bytes // (1024 * 1024))
            except Exception:
                pass
            devices.append(
                {
                    "index": idx,
                    "uuid": None,
                    "name": str(props.name),
                    "vram_total_mb": total_mb,
                    "vram_free_mb": free_mb,
                    "compute_capability": f"{props.major}.{props.minor}",
                }
            )
        return devices
    except Exception:
        return []


def _query_ctranslate2_cuda_count() -> int:
    try:
        import ctranslate2

        return int(ctranslate2.get_cuda_device_count())
    except Exception:
        return 0


def _query_ctranslate2_compute_types(device_index: int) -> list[str]:
    try:
        import ctranslate2

        types = ctranslate2.get_supported_compute_types("cuda", device_index)
        return sorted(str(t) for t in types)
    except Exception:
        return []


def _check_onnx_cuda_available() -> bool:
    try:
        import onnxruntime as ort

        return "CUDAExecutionProvider" in ort.get_available_providers()
    except Exception:
        return False


def _probe_ffmpeg_encoder(encoder: str, gpu_index: int | None = None) -> bool:
    """Probe whether FFmpeg can encode a 1-frame black test source with the given encoder."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=256x144:d=0.04",
        "-frames:v",
        "1",
        "-c:v",
        encoder,
    ]
    if encoder == "h264_nvenc" and gpu_index is not None:
        cmd.extend(["-gpu", str(gpu_index)])
    cmd.extend(["-pix_fmt", "yuv420p", "-f", "null", "-"])

    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            timeout=5,
            check=False,
        )
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def probe_hardware_inventory(host_source: Literal["worker", "local"] = "local") -> HardwareInventory:
    """Probe CUDA GPUs, CTranslate2 precisions, ONNX CUDA provider, and FFmpeg encoders."""
    raw_gpus = _query_nvidia_smi()
    if not raw_gpus:
        raw_gpus = _query_torch_cuda_fallback()

    ct2_cuda_count = _query_ctranslate2_cuda_count()
    onnx_cuda = _check_onnx_cuda_available()

    # If CTranslate2 detects CUDA devices even without nvidia-smi/torch, create generic entries
    if not raw_gpus and ct2_cuda_count > 0:
        raw_gpus = [
            {
                "index": idx,
                "uuid": None,
                "name": f"NVIDIA CUDA Device {idx}",
                "vram_total_mb": 0,
                "vram_free_mb": 0,
                "compute_capability": None,
            }
            for idx in range(ct2_cuda_count)
        ]

    gpus: list[GPUDeviceInfo] = []
    any_nvenc = False
    for entry in raw_gpus:
        idx = int(entry["index"])
        supported_types = _query_ctranslate2_compute_types(idx) if ct2_cuda_count > idx else []
        rec_compute = select_whisper_compute_type(entry.get("compute_capability"), supported_types)
        nvenc_ok = _probe_ffmpeg_encoder("h264_nvenc", gpu_index=idx)
        any_nvenc = any_nvenc or nvenc_ok
        gpus.append(
            GPUDeviceInfo(
                index=idx,
                uuid=entry.get("uuid"),
                name=entry["name"],
                vendor="nvidia",
                vram_total_mb=int(entry.get("vram_total_mb") or 0),
                vram_free_mb=int(entry.get("vram_free_mb") or 0),
                compute_capability=entry.get("compute_capability"),
                supported_whisper_compute_types=supported_types,
                recommended_whisper_compute_type=rec_compute,
                nvenc_supported=nvenc_ok,
            )
        )

    default_gpu_index: int | None = None
    if gpus:
        best_gpu = max(gpus, key=lambda g: (g.vram_total_mb, -g.index))
        default_gpu_index = best_gpu.index

    videotoolbox_ok = (
        platform.system() == "Darwin" and _probe_ffmpeg_encoder("h264_videotoolbox")
    )
    libx264_ok = _probe_ffmpeg_encoder("libx264")

    available_encoders: list[str] = []
    if any_nvenc:
        available_encoders.append("h264_nvenc")
    if videotoolbox_ok:
        available_encoders.append("h264_videotoolbox")
    if libx264_ok:
        available_encoders.append("libx264")

    return HardwareInventory(
        probed_at=datetime.now(timezone.utc).isoformat(),
        host_source=host_source,
        cuda_available=len(gpus) > 0 or ct2_cuda_count > 0,
        onnx_cuda_available=onnx_cuda,
        videotoolbox_available=videotoolbox_ok,
        gpus=gpus,
        default_gpu_index=default_gpu_index,
        available_encoders=available_encoders,
    )


def publish_hardware_inventory(inventory: HardwareInventory) -> bool:
    """Publish probed HardwareInventory JSON to Redis for API/UI consumption."""
    try:
        r = redis.Redis.from_url(settings.redis_url, decode_responses=True, socket_timeout=2.0)
        r.set(HARDWARE_CAPABILITIES_REDIS_KEY, inventory.model_dump_json())
        logger.info(
            "Published hardware inventory to Redis (%d NVIDIA GPU(s), onnx_cuda=%s, encoders=%s)",
            len(inventory.gpus),
            inventory.onnx_cuda_available,
            inventory.available_encoders,
        )
        return True
    except Exception as exc:
        logger.warning("Failed to publish hardware inventory to Redis: %s", exc)
        return False


def load_cached_hardware_inventory() -> HardwareInventory | None:
    """Read worker-published HardwareInventory from Redis if present."""
    try:
        r = redis.Redis.from_url(settings.redis_url, decode_responses=True, socket_timeout=1.5)
        raw = r.get(HARDWARE_CAPABILITIES_REDIS_KEY)
        if not raw:
            return None
        return HardwareInventory.model_validate_json(raw)
    except Exception as exc:
        logger.debug("Could not read cached hardware inventory from Redis: %s", exc)
        return None


def get_hardware_inventory(prefer_worker: bool = True) -> HardwareInventory:
    """Return worker HardwareInventory from Redis when available, else probe locally."""
    if prefer_worker:
        cached = load_cached_hardware_inventory()
        if cached is not None:
            return cached
    return probe_hardware_inventory(host_source="local")


def estimate_whisper_vram_mb(model_size: str, compute_type: str) -> int:
    key = model_size.strip().lower()
    table = _WHISPER_ESTIMATED_VRAM_MB.get(key)
    if not table:
        return 1500
    return table.get(compute_type, table.get("float16", 1500))


def resolve_whisper_model(
    requested_model: str,
    gpu: GPUDeviceInfo | None,
    gpu_enabled: bool,
    compute_type: str | None = None,
) -> tuple[str, int, str | None]:
    """Resolve 'best' or explicit Whisper model against GPU VRAM and active precision."""
    req = (requested_model or "best").strip()
    active_compute = compute_type or (gpu.recommended_whisper_compute_type if gpu else "int8")

    if not gpu_enabled or gpu is None:
        resolved = "base.en" if req.lower() == "best" else req
        return resolved, 0, None

    if req.lower() == "best":
        vram = gpu.vram_total_mb
        if vram <= 0:
            resolved = "small.en"
        elif vram < 2048:
            resolved = "tiny.en"
        elif vram < 4096:
            resolved = "base.en" if active_compute == "float32" else "small.en"
        elif vram < 8192:
            resolved = "small.en" if active_compute == "float32" else "large-v3-turbo"
        else:
            if active_compute == "float32" and vram < 12288:
                resolved = "medium.en"
            else:
                resolved = "large-v3"
    else:
        resolved = req

    est_vram = estimate_whisper_vram_mb(resolved, active_compute)
    warning: str | None = None
    if gpu.vram_total_mb > 0 and est_vram > int(gpu.vram_total_mb * 0.85):
        warning = (
            f"Model '{resolved}' ({active_compute}) estimates ~{est_vram} MB VRAM, exceeding 85% "
            f"of {gpu.name} ({gpu.vram_total_mb} MB)."
        )
    return resolved, est_vram, warning


def _cfg_value(runtime_cfg: Any, key: str, default: Any) -> Any:
    if runtime_cfg is None:
        return default
    if isinstance(runtime_cfg, dict):
        return runtime_cfg.get(key, default)
    return getattr(runtime_cfg, key, default)


_CUDA_LIBS_PRELOADED = False


def ensure_cuda_shared_libs_loaded() -> list[str]:
    """Preload CUDA 12 cuBLAS / cuDNN shared libraries with RTLD_GLOBAL on Linux.

    Allows CTranslate2 and ONNX Runtime to resolve ``dlopen('libcublas.so.12')``
    even when libraries live inside ``nvidia-*-cu12`` pip wheels or custom CUDA paths.
    """
    global _CUDA_LIBS_PRELOADED
    if _CUDA_LIBS_PRELOADED or not sys.platform.startswith("linux"):
        return []

    search_dirs: list[Path] = []
    for pkg in (
        "nvidia.nvjitlink",
        "nvidia.cuda_nvrtc",
        "nvidia.cublas",
        "nvidia.cudnn",
        "nvidia.cuda_runtime",
    ):
        try:
            spec = importlib.util.find_spec(pkg)
            if spec and spec.submodule_search_locations:
                for loc in spec.submodule_search_locations:
                    lib_dir = Path(loc) / "lib"
                    if lib_dir.is_dir():
                        search_dirs.append(lib_dir)
        except Exception:
            continue

    for sys_dir in (
        Path("/usr/local/cuda/lib64"),
        Path("/usr/local/cuda/targets/x86_64-linux/lib"),
        Path("/usr/local/cuda/targets/sbsa-linux/lib"),
        Path("/usr/lib/x86_64-linux-gnu"),
        Path("/usr/lib/aarch64-linux-gnu"),
    ):
        if sys_dir.is_dir():
            search_dirs.append(sys_dir)

    # Load in strict dependency order so dependent libs (libcublas -> libcublasLt) resolve cleanly
    ordered_libs = (
        "libnvJitLink.so.12",
        "libcublasLt.so.12",
        "libcublas.so.12",
        "libcudnn.so.9",
        "libcudnn_ops.so.9",
        "libcudnn_cnn.so.9",
    )
    loaded: list[str] = []
    rtld_global = getattr(ctypes, "RTLD_GLOBAL", 0)
    for lib_name in ordered_libs:
        for base in search_dirs:
            candidate = base / lib_name
            if not candidate.is_file():
                continue
            try:
                ctypes.CDLL(str(candidate), mode=rtld_global)
                loaded.append(str(candidate))
                break
            except OSError as exc:
                logger.warning("Could not preload CUDA library %s: %s", candidate, exc)

    _CUDA_LIBS_PRELOADED = True
    if loaded:
        logger.info("Preloaded CUDA shared libraries: %s", loaded)
    else:
        logger.warning(
            "No CUDA 12 shared libraries found in %s; GPU inference may fail if this container was built with GPU_BACKEND=cpu.",
            [str(d) for d in search_dirs],
        )
    return loaded


def select_target_gpu(
    hardware: HardwareInventory,
    requested_index: int | None,
) -> GPUDeviceInfo | None:
    """Resolve requested GPU index, falling back to default_gpu_index or first NVIDIA GPU."""
    if not hardware.gpus:
        return None
    if requested_index is not None:
        for g in hardware.gpus:
            if g.index == requested_index:
                return g
    if hardware.default_gpu_index is not None:
        for g in hardware.gpus:
            if g.index == hardware.default_gpu_index:
                return g
    return hardware.gpus[0]


def resolve_gpu_target(
    gpu_enabled: bool | None = None,
    gpu_device_index: int | None = None,
    hardware_inventory: HardwareInventory | None = None,
) -> tuple[bool, int]:
    """Resolve effective (gpu_enabled, gpu_device_index) against current hardware inventory."""
    enabled = settings.gpu_enabled if gpu_enabled is None else bool(gpu_enabled)
    requested_idx = settings.gpu_device_index if gpu_device_index is None else gpu_device_index
    if not enabled:
        return False, 0

    hardware = hardware_inventory or get_hardware_inventory()
    if not hardware.cuda_available or not hardware.gpus:
        return False, 0

    selected = select_target_gpu(hardware, requested_idx)
    return True, (selected.index if selected is not None else 0)


def resolve_stt_execution_plan(
    runtime_cfg: Any = None,
    hardware_inventory: HardwareInventory | None = None,
    model_size_override: str | None = None,
) -> STTExecutionPlan:
    """Resolve Whisper device, device_index, compute_type, and model size from capabilities."""
    gpu_enabled = bool(_cfg_value(runtime_cfg, "gpu_enabled", settings.gpu_enabled))
    req_gpu_idx = _cfg_value(runtime_cfg, "gpu_device_index", settings.gpu_device_index)
    req_model = model_size_override or str(_cfg_value(runtime_cfg, "stt_model_size", settings.stt_model_size))

    hardware = hardware_inventory or get_hardware_inventory()
    if not gpu_enabled:
        model, _, _ = resolve_whisper_model(req_model, gpu=None, gpu_enabled=False, compute_type="int8")
        return STTExecutionPlan(
            device="cpu",
            device_index=0,
            compute_type="int8",
            model_size=model,
            estimated_vram_mb=0,
            reason="GPU acceleration disabled; running on CPU with int8.",
        )

    if not hardware.cuda_available or not hardware.gpus:
        model, _, _ = resolve_whisper_model(req_model, gpu=None, gpu_enabled=False, compute_type="int8")
        return STTExecutionPlan(
            device="cpu",
            device_index=0,
            compute_type="int8",
            model_size=model,
            estimated_vram_mb=0,
            reason="No CUDA GPU detected; falling back to CPU with int8.",
        )

    gpu = select_target_gpu(hardware, req_gpu_idx)
    assert gpu is not None
    compute_type = gpu.recommended_whisper_compute_type
    model, est_vram, warning = resolve_whisper_model(
        req_model,
        gpu=gpu,
        gpu_enabled=True,
        compute_type=compute_type,
    )

    fallback_note = ""
    if req_gpu_idx is not None and req_gpu_idx != gpu.index:
        fallback_note = f" (requested GPU {req_gpu_idx} unavailable; fell back to GPU {gpu.index})"

    sm_str = f"SM {gpu.compute_capability}" if gpu.compute_capability else "CUDA"
    reason = (
        f"Selected GPU {gpu.index} ({gpu.name}, {gpu.vram_total_mb} MB VRAM, {sm_str}) "
        f"with {compute_type} precision{fallback_note}."
    )
    return STTExecutionPlan(
        device="cuda",
        device_index=gpu.index,
        compute_type=compute_type,
        model_size=model,
        estimated_vram_mb=est_vram,
        reason=reason,
        vram_warning=warning,
    )
