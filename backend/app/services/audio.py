import asyncio
import json
import logging
import subprocess
from pathlib import Path
from pydantic import BaseModel

logger = logging.getLogger(__name__)


class AudioStreamMetadata(BaseModel):
    codec_name: str
    sample_rate: int
    channels: int
    duration_seconds: float


class AudioExtractionResult(BaseModel):
    input_video_path: str
    output_wav_path: str
    duration_seconds: float
    sample_rate: int
    channels: int
    file_size_bytes: int


def probe_audio_stream(video_path: Path) -> AudioStreamMetadata:
    """Probe audio stream properties using ffprobe."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found at: {video_path}")

    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
        str(video_path),
    ]

    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {result.stderr.strip()}")

    data = json.loads(result.stdout)
    audio_streams = [s for s in data.get("streams", []) if s.get("codec_type") == "audio"]

    if not audio_streams:
        raise ValueError(f"No audio stream found in container: {video_path}")

    stream = audio_streams[0]
    duration = float(stream.get("duration") or data.get("format", {}).get("duration", 0.0))
    sample_rate = int(stream.get("sample_rate", 44100))
    channels = int(stream.get("channels", 2))
    codec_name = stream.get("codec_name", "unknown")

    return AudioStreamMetadata(
        codec_name=codec_name,
        sample_rate=sample_rate,
        channels=channels,
        duration_seconds=duration,
    )


def extract_normalized_wav(
    video_path: Path,
    output_wav_path: Path,
    target_sample_rate: int = 16000,
) -> AudioExtractionResult:
    """Extract a 16kHz mono uncompressed PCM WAV track optimized for Whisper and cross-correlation."""
    meta = probe_audio_stream(video_path)

    output_wav_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg",
        "-y",  # Overwrite output if exists
        "-i",
        str(video_path),
        "-vn",  # Skip video decoding
        "-acodec",
        "pcm_s16le",  # Uncompressed 16-bit PCM
        "-ar",
        str(target_sample_rate),  # 16kHz
        "-ac",
        "1",  # Downmix to mono
        str(output_wav_path),
    ]

    logger.info(f"Extracting normalized WAV: {' '.join(cmd)}")
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg audio extraction failed: {result.stderr.strip()}")

    if not output_wav_path.exists():
        raise FileNotFoundError(f"Expected output WAV was not generated at: {output_wav_path}")

    file_size = output_wav_path.stat().st_size

    return AudioExtractionResult(
        input_video_path=str(video_path),
        output_wav_path=str(output_wav_path),
        duration_seconds=meta.duration_seconds,
        sample_rate=target_sample_rate,
        channels=1,
        file_size_bytes=file_size,
    )


async def async_extract_normalized_wav(
    video_path: Path,
    output_wav_path: Path,
    target_sample_rate: int = 16000,
) -> AudioExtractionResult:
    """Asynchronous wrapper for WAV extraction using an executor."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(
        None,
        extract_normalized_wav,
        video_path,
        output_wav_path,
        target_sample_rate,
    )

