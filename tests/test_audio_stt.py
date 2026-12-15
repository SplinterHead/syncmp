import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from backend.app.config import settings
from backend.app.services.audio import extract_normalized_wav, probe_audio_stream
from backend.app.services.stt import transcribe_audio_whisper
from backend.tasks.pipeline import extract_audio_task, transcribe_speech_task

TMP_MEDIA_DIR = Path("data/test_audio_stt")


@pytest.fixture(scope="module", autouse=True)
def setup_test_video():
    TMP_MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    test_video = TMP_MEDIA_DIR / "sample.mp4"

    # Generate 1.5s sine tone audio/video container
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=1.5",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        str(test_video),
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    yield test_video

    import shutil
    shutil.rmtree(TMP_MEDIA_DIR, ignore_errors=True)


def test_probe_audio_stream(setup_test_video):
    meta = probe_audio_stream(setup_test_video)
    assert meta.codec_name == "aac"
    assert meta.duration_seconds > 1.0
    assert meta.channels in (1, 2)


def test_extract_normalized_wav(setup_test_video):
    out_wav = TMP_MEDIA_DIR / "normalized.wav"
    result = extract_normalized_wav(setup_test_video, out_wav)

    assert out_wav.exists()
    assert result.sample_rate == 16000
    assert result.channels == 1
    assert result.file_size_bytes > 0


def test_transcribe_audio_whisper(setup_test_video):
    out_wav = TMP_MEDIA_DIR / "normalized.wav"
    if not out_wav.exists():
        extract_normalized_wav(setup_test_video, out_wav)

    json_out = TMP_MEDIA_DIR / "transcript.json"
    result = transcribe_audio_whisper(
        wav_path=out_wav,
        output_json_path=json_out,
        model_size="tiny",
    )

    assert result.duration_seconds > 1.0
    assert json_out.exists()


@patch("backend.tasks.base.publish_progress_event")
def test_audio_and_stt_celery_tasks(mock_publish, setup_test_video):
    video_data = {
        "session_id": "test_session_stt",
        "video_id": "vid_sample",
        "video_path": str(setup_test_video),
        "stt_model_size": "tiny",
    }

    # Step 1: Extract Audio Task
    audio_res = extract_audio_task.apply(args=[video_data]).get()
    assert audio_res["audio_extracted"] is True
    assert Path(audio_res["wav_path"]).exists()

    # Step 2: Transcribe Speech Task
    stt_res = transcribe_speech_task.apply(args=[audio_res]).get()
    assert stt_res["stt_completed"] is True
    assert Path(stt_res["transcript_path"]).exists()
    assert mock_publish.called

