import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock, patch

from backend.app.config import settings

from backend.app.services.hardware import (
    GPUDeviceInfo,
    HardwareInventory,
    ensure_cuda_shared_libs_loaded,
    probe_hardware_inventory,
    resolve_stt_execution_plan,
    resolve_whisper_model,
    select_whisper_compute_type,
)
from backend.app.services.hls import (
    _encoder_video_args,
    clear_encoder_probe_cache,
    detect_h264_encoder,
)
from backend.app.services.ocr import _build_easyocr_reader, _build_rapidocr_reader
from backend.app.services.stt import transcribe_audio_whisper
from backend.tasks.pipeline import probe_hardware_task


def test_select_whisper_compute_type_by_architecture():
    # Turing / Ampere / Ada (SM >= 7.0) prefers float16
    assert select_whisper_compute_type("7.5", ["float16", "int8", "float32"]) == "float16"
    assert select_whisper_compute_type("8.6", ["float16", "int8", "float32"]) == "float16"
    # Pascal (SM 6.x) prefers int8 (DP4A) over slow emulated float16
    assert select_whisper_compute_type("6.1", ["float16", "int8", "float32"]) == "int8"
    # Legacy Maxwell (< 6.0) falls back to int8_float32 or float32
    assert select_whisper_compute_type("5.2", ["int8_float32", "float32"]) == "int8_float32"
    assert select_whisper_compute_type("5.2", ["float32"]) == "float32"


def test_probe_hardware_inventory_multi_gpu_and_compute_only():
    nvidia_smi_csv = (
        "0, GPU-aaa, NVIDIA GeForce RTX 2060, 6144, 5900, 7.5\n"
        "1, GPU-bbb, Tesla T4, 16384, 16000, 7.5\n"
    )

    def fake_run(cmd, **kwargs):
        if cmd[0] == "nvidia-smi":
            return SimpleNamespace(returncode=0, stdout=nvidia_smi_csv, stderr="")
        if cmd[0] == "ffmpeg":
            # Simulate GPU 0 has NVENC, GPU 1 is compute-only (no NVENC), libx264 works
            if "h264_nvenc" in cmd:
                gpu_idx = cmd[cmd.index("-gpu") + 1]
                rc = 0 if gpu_idx == "0" else 1
                return SimpleNamespace(returncode=rc, stdout="", stderr="")
            if "libx264" in cmd:
                return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(returncode=1, stdout="", stderr="")

    with (
        patch("backend.app.services.hardware.subprocess.run", side_effect=fake_run),
        patch("backend.app.services.hardware._query_ctranslate2_cuda_count", return_value=2),
        patch(
            "backend.app.services.hardware._query_ctranslate2_compute_types",
            return_value=["float16", "int8", "float32"],
        ),
        patch("backend.app.services.hardware._check_onnx_cuda_available", return_value=True),
    ):
        inv = probe_hardware_inventory(host_source="worker")

    assert inv.host_source == "worker"
    assert inv.cuda_available is True
    assert inv.onnx_cuda_available is True
    assert len(inv.gpus) == 2
    assert inv.default_gpu_index == 1  # Highest VRAM GPU selected automatically
    assert inv.gpus[0].nvenc_supported is True
    assert inv.gpus[1].nvenc_supported is False
    assert inv.gpus[0].recommended_whisper_compute_type == "float16"
    assert "h264_nvenc" in inv.available_encoders
    assert "libx264" in inv.available_encoders


def test_probe_hardware_inventory_resilient_when_no_gpu_or_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    with (
        patch("backend.app.services.hardware.subprocess.run", side_effect=FileNotFoundError("no nvidia-smi")),
        patch("backend.app.services.hardware._query_ctranslate2_cuda_count", return_value=0),
        patch("backend.app.services.hardware._check_onnx_cuda_available", return_value=False),
    ):
        inv = probe_hardware_inventory(host_source="local")

    assert inv.cuda_available is False
    assert inv.onnx_cuda_available is False
    assert inv.gpus == []
    assert inv.default_gpu_index is None


def test_resolve_stt_execution_plan_tiers_and_fallback():
    pascal_gpu = GPUDeviceInfo(
        index=0,
        name="NVIDIA GeForce GTX 1060 6GB",
        vram_total_mb=6144,
        vram_free_mb=6000,
        compute_capability="6.1",
        supported_whisper_compute_types=["int8", "float32"],
        recommended_whisper_compute_type="int8",
        nvenc_supported=True,
    )
    ampere_gpu = GPUDeviceInfo(
        index=1,
        name="NVIDIA GeForce RTX 3090",
        vram_total_mb=24576,
        vram_free_mb=24000,
        compute_capability="8.6",
        supported_whisper_compute_types=["float16", "int8", "float32"],
        recommended_whisper_compute_type="float16",
        nvenc_supported=True,
    )
    inv = HardwareInventory(
        host_source="worker",
        cuda_available=True,
        onnx_cuda_available=True,
        gpus=[pascal_gpu, ampere_gpu],
        default_gpu_index=1,
        available_encoders=["h264_nvenc", "libx264"],
    )

    # Disabled GPU forces CPU int8
    cpu_plan = resolve_stt_execution_plan(
        runtime_cfg={"gpu_enabled": False, "stt_model_size": "best"},
        hardware_inventory=inv,
    )
    assert cpu_plan.device == "cpu"
    assert cpu_plan.compute_type == "int8"
    assert cpu_plan.model_size == "base.en"

    # Explicit GPU 0 (Pascal 6GB) picks int8 + large-v3-turbo
    pascal_plan = resolve_stt_execution_plan(
        runtime_cfg={"gpu_enabled": True, "gpu_device_index": 0, "stt_model_size": "best"},
        hardware_inventory=inv,
    )
    assert pascal_plan.device == "cuda"
    assert pascal_plan.device_index == 0
    assert pascal_plan.compute_type == "int8"
    assert pascal_plan.model_size == "large-v3-turbo"

    # Unattached GPU index (99) gracefully falls back to default_gpu_index (1, 24GB -> large-v3)
    fallback_plan = resolve_stt_execution_plan(
        runtime_cfg={"gpu_enabled": True, "gpu_device_index": 99, "stt_model_size": "best"},
        hardware_inventory=inv,
    )
    assert fallback_plan.device == "cuda"
    assert fallback_plan.device_index == 1
    assert fallback_plan.compute_type == "float16"
    assert fallback_plan.model_size == "large-v3"

    # VRAM warning when manual large-v3 (float16 ~4800MB) exceeds 85% of a 4GB GPU
    small_turing = pascal_gpu.model_copy(
        update={
            "vram_total_mb": 4096,
            "compute_capability": "7.5",
            "recommended_whisper_compute_type": "float16",
        }
    )
    model, est, warning = resolve_whisper_model("large-v3", small_turing, gpu_enabled=True, compute_type="float16")
    assert model == "large-v3"
    assert est == 4800
    assert warning is not None and "85%" in warning


def test_resolve_whisper_model_all_vram_tiers():
    def _gpu(vram_mb: int, compute: str) -> GPUDeviceInfo:
        return GPUDeviceInfo(
            index=0,
            name="Test GPU",
            vram_total_mb=vram_mb,
            vram_free_mb=vram_mb,
            recommended_whisper_compute_type=compute,
        )

    assert resolve_whisper_model("best", None, gpu_enabled=False)[0] == "base.en"
    assert resolve_whisper_model("best", _gpu(1536, "float16"), gpu_enabled=True)[0] == "tiny.en"
    assert resolve_whisper_model("best", _gpu(3072, "float16"), gpu_enabled=True)[0] == "small.en"
    assert resolve_whisper_model("best", _gpu(3072, "float32"), gpu_enabled=True)[0] == "base.en"
    assert resolve_whisper_model("best", _gpu(6144, "float16"), gpu_enabled=True)[0] == "large-v3-turbo"
    assert resolve_whisper_model("best", _gpu(6144, "int8"), gpu_enabled=True)[0] == "large-v3-turbo"
    assert resolve_whisper_model("best", _gpu(6144, "float32"), gpu_enabled=True)[0] == "small.en"
    assert resolve_whisper_model("best", _gpu(10240, "float32"), gpu_enabled=True)[0] == "medium.en"
    assert resolve_whisper_model("best", _gpu(12288, "float16"), gpu_enabled=True)[0] == "large-v3"


def test_stt_transcribe_dispatches_device_and_index(tmp_path):
    wav = tmp_path / "audio.wav"
    wav.write_bytes(b"RIFFfake")

    inv = HardwareInventory(
        host_source="worker",
        cuda_available=True,
        gpus=[
            GPUDeviceInfo(
                index=1,
                name="NVIDIA RTX 3060",
                vram_total_mb=12288,
                vram_free_mb=12000,
                compute_capability="8.6",
                recommended_whisper_compute_type="float16",
            )
        ],
        default_gpu_index=1,
    )

    fake_info = SimpleNamespace(language="en", language_probability=0.99, duration=2.0)
    fake_model = MagicMock()
    fake_model.transcribe.return_value = ([], fake_info)

    with (
        patch("backend.app.services.stt.WhisperModel", return_value=fake_model) as mock_cls,
        patch("backend.app.services.stt.purge_gpu_memory"),
    ):
        transcribe_audio_whisper(
            wav_path=wav,
            model_size="best",
            gpu_enabled=True,
            gpu_device_index=1,
            hardware_inventory=inv,
        )

    mock_cls.assert_called_once_with(
        model_size_or_path="large-v3",
        device="cuda",
        device_index=1,
        compute_type="float16",
        download_root=ANY,
    )
    assert Path(mock_cls.call_args.kwargs["download_root"]) == settings.stt_model_dir


def test_ocr_readers_honor_gpu_enabled_and_device_index(tmp_path, monkeypatch):
    # RapidOCR CPU-forced when use_gpu=False
    fake_rapid_cls = MagicMock()
    fake_rapid_mod = SimpleNamespace(RapidOCR=fake_rapid_cls)
    fake_ort_mod = SimpleNamespace(get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", fake_rapid_mod)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort_mod)

    _build_rapidocr_reader(use_gpu=False, gpu_device_index=1)
    assert fake_rapid_cls.call_args.kwargs["det_use_cuda"] is False
    assert fake_rapid_cls.call_args.kwargs["rec_use_cuda"] is False

    # RapidOCR GPU-enabled binds CUDAExecutionProvider to device_id=1
    fake_det_sess = MagicMock()
    fake_det_sess.get_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    fake_rec_sess = MagicMock()
    fake_rec_sess.get_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    fake_reader_inst = SimpleNamespace(
        text_det=SimpleNamespace(infer=SimpleNamespace(session=fake_det_sess)),
        text_rec=SimpleNamespace(infer=SimpleNamespace(session=fake_rec_sess)),
    )
    fake_rapid_cls.return_value = fake_reader_inst

    _build_rapidocr_reader(use_gpu=True, gpu_device_index=1)
    assert fake_rapid_cls.call_args.kwargs["det_use_cuda"] is True
    assert fake_rapid_cls.call_args.kwargs["rec_use_cuda"] is True
    fake_det_sess.set_providers.assert_called_once_with(
        ["CUDAExecutionProvider", "CPUExecutionProvider"],
        [{"device_id": "1"}, {}],
    )
    fake_rec_sess.set_providers.assert_called_once_with(
        ["CUDAExecutionProvider", "CPUExecutionProvider"],
        [{"device_id": "1"}, {}],
    )

    # EasyOCR honors use_gpu=False and use_gpu=True with device index
    fake_easy_cls = MagicMock()
    monkeypatch.setitem(sys.modules, "easyocr", SimpleNamespace(Reader=fake_easy_cls))
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 2,
            set_device=MagicMock(),
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    _build_easyocr_reader(tmp_path / "easy", use_gpu=False, gpu_device_index=1)
    assert fake_easy_cls.call_args.kwargs["gpu"] is False
    fake_torch.cuda.set_device.assert_not_called()

    _build_easyocr_reader(tmp_path / "easy", use_gpu=True, gpu_device_index=1)
    fake_torch.cuda.set_device.assert_called_once_with(1)
    assert fake_easy_cls.call_args.kwargs["gpu"] == "cuda:1"


def test_hls_encoder_selection_and_nvenc_gpu_flag():
    clear_encoder_probe_cache()

    with patch("backend.app.services.hls._probe_encoder_usable") as mock_probe:
        mock_probe.side_effect = lambda enc, gpu_device_index=0: (
            enc == "h264_nvenc" and gpu_device_index == 1
        ) or enc == "libx264"

        # GPU 1 supports NVENC
        assert detect_h264_encoder("auto", gpu_enabled=True, gpu_device_index=1) == "h264_nvenc"
        # GPU 0 (compute-only) falls back cleanly to libx264
        assert detect_h264_encoder("auto", gpu_enabled=True, gpu_device_index=0) == "libx264"
        # gpu_enabled=False skips h264_nvenc even when preferred
        assert detect_h264_encoder("h264_nvenc", gpu_enabled=False, gpu_device_index=1) == "libx264"

    nvenc_args = _encoder_video_args("h264_nvenc", 4, gpu_device_index=2)
    assert "-gpu" in nvenc_args
    assert nvenc_args[nvenc_args.index("-gpu") + 1] == "2"

    clear_encoder_probe_cache()


def test_probe_hardware_task_publishes_to_redis():
    fake_inv = HardwareInventory(host_source="worker", cuda_available=False)
    with (
        patch("backend.app.services.hardware.probe_hardware_inventory", return_value=fake_inv) as mock_probe,
        patch("backend.app.services.hardware.publish_hardware_inventory", return_value=True) as mock_pub,
        patch("backend.app.services.hls.clear_encoder_probe_cache") as mock_clear,
    ):
        res = probe_hardware_task.apply().get()

    mock_clear.assert_called_once()
    mock_probe.assert_called_once_with(host_source="worker")
    mock_pub.assert_called_once_with(fake_inv)
    assert res["host_source"] == "worker"


def test_ensure_cuda_shared_libs_loaded_orders_dependencies(tmp_path, monkeypatch):
    import backend.app.services.hardware as hw

    cublas_dir = tmp_path / "nvidia" / "cublas"
    (cublas_dir / "lib").mkdir(parents=True)
    lt_so = cublas_dir / "lib" / "libcublasLt.so.12"
    cb_so = cublas_dir / "lib" / "libcublas.so.12"
    lt_so.write_text("")
    cb_so.write_text("")

    monkeypatch.setattr(hw, "_CUDA_LIBS_PRELOADED", False)
    monkeypatch.setattr(hw.sys, "platform", "linux")
    monkeypatch.setattr(
        hw.importlib.util,
        "find_spec",
        lambda pkg: SimpleNamespace(submodule_search_locations=[str(cublas_dir)]) if pkg == "nvidia.cublas" else None,
    )

    loaded_calls: list[str] = []
    with patch("backend.app.services.hardware.ctypes.CDLL", side_effect=lambda p, mode=0: loaded_calls.append(Path(p).name)):
        result = ensure_cuda_shared_libs_loaded()

    assert result[:2] == [str(lt_so), str(cb_so)]
    assert loaded_calls[:2] == ["libcublasLt.so.12", "libcublas.so.12"]
    monkeypatch.setattr(hw, "_CUDA_LIBS_PRELOADED", False)


def test_transcribe_audio_whisper_persists_download_root_and_wraps_cublas_error(tmp_path, monkeypatch):
    import pytest

    wav = tmp_path / "audio.wav"
    wav.write_bytes(b"RIFF")
    custom_cache = tmp_path / "whisper_models"
    monkeypatch.setattr(settings, "stt_model_dir", custom_cache)

    inv = HardwareInventory(
        host_source="worker",
        cuda_available=True,
        gpus=[
            GPUDeviceInfo(
                index=0,
                name="NVIDIA GeForce RTX 2060",
                vram_total_mb=6144,
                vram_free_mb=5800,
                compute_capability="7.5",
                recommended_whisper_compute_type="float16",
            )
        ],
        default_gpu_index=0,
    )

    fake_info = SimpleNamespace(language="en", language_probability=0.99, duration=1.0)
    fake_model = MagicMock()

    def _failing_segments():
        raise RuntimeError("Library libcublas.so.12 is not found or cannot be loaded")
        yield  # pragma: no cover

    fake_model.transcribe.return_value = (_failing_segments(), fake_info)

    with (
        patch("backend.app.services.stt.WhisperModel", return_value=fake_model) as mock_cls,
        patch("backend.app.services.stt.purge_gpu_memory"),
    ):
        with pytest.raises(RuntimeError, match="GPU_BACKEND=cuda"):
            transcribe_audio_whisper(
                wav_path=wav,
                model_size="small",
                gpu_enabled=True,
                hardware_inventory=inv,
            )

    assert custom_cache.is_dir()
    assert mock_cls.call_args.kwargs["download_root"] == str(custom_cache)


def test_extract_chat_ocr_events_falls_back_to_cpu_on_rapidocr_cuda_failure(tmp_path, monkeypatch):
    import numpy as np
    import backend.app.services.ocr as ocr_mod

    video = tmp_path / "clip.mp4"
    video.write_bytes(b"mp4")

    fake_stream = SimpleNamespace(width=640, height=360, duration_seconds=0.5)
    crop_w, crop_h, _, _ = ocr_mod._compute_crop_rect(
        640,
        360,
        settings.ocr_crop_x,
        settings.ocr_crop_y,
        settings.ocr_crop_w,
        settings.ocr_crop_h,
    )
    frame_bytes = b"\x00" * (crop_w * crop_h * 3)

    class _FakeStdout:
        def __init__(self, payload: bytes):
            self._chunks = [payload, b""]

        def read(self, _n: int) -> bytes:
            return self._chunks.pop(0) if self._chunks else b""

    class _FakeProc:
        def __init__(self, payload: bytes):
            self.stdout = _FakeStdout(payload)
            self.returncode = 0

        def wait(self, timeout=None):
            return 0

    build_calls: list[bool] = []
    recognize_calls: list[str] = []
    gpu_reader = object()
    cpu_reader = object()

    def _fake_build_runner(preferred, model_dir, use_gpu=True, gpu_device_index=0):
        build_calls.append(use_gpu)
        return "rapidocr", (gpu_reader if use_gpu else cpu_reader)

    def _fake_recognize(reader, engine_kind, proc_frame):
        if reader is gpu_reader:
            recognize_calls.append("gpu_fail")
            raise RuntimeError("CUDNN_FE failure 11: err 209 no kernel image")
        recognize_calls.append("cpu_ok")
        return [([[0, 0], [10, 0], [10, 10], [0, 10]], "Grian joined the game", 0.99)]

    with (
        patch.object(ocr_mod, "probe_hls_source", return_value=fake_stream),
        patch.object(ocr_mod, "resolve_gpu_target", return_value=(True, 0)),
        patch.object(ocr_mod, "_build_ocr_runner", side_effect=_fake_build_runner),
        patch.object(ocr_mod, "_evaluate_frame_gate", return_value=(True, np.zeros((1, 1), dtype=np.uint8))),
        patch.object(ocr_mod, "_recognize_frame", side_effect=_fake_recognize),
        patch.object(ocr_mod, "purge_gpu_memory") as mock_purge,
        patch.object(ocr_mod.subprocess, "Popen", return_value=_FakeProc(frame_bytes)),
    ):
        res = ocr_mod.extract_chat_ocr_events(
            video_path=video,
            output_json_path=tmp_path / "ocr.json",
            video_id="vid1",
            sample_fps=1.0,
            scenes=[],
            dynamic_region_snap=False,
        )

    assert build_calls == [True, False]
    assert recognize_calls == ["gpu_fail", "cpu_ok"]
    mock_purge.assert_called()
    assert len(res.events) == 1
    assert res.events[0].text == "Grian joined the game"
