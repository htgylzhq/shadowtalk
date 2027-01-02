"""Opt-in integration tests for the model-backed recording path."""

import math
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import main
from app.services.alignment import Wav2Vec2PhonemeAligner
from app.services.pitch import CrepePitchExtractor
from app.services.reference import ReferenceStore, load_reference_pcm

pytestmark = pytest.mark.skipif(
    os.getenv("SHADOWTALK_RUN_MODEL_TESTS") != "1",
    reason="requires the wav2vec2 and torchcrepe models; see README",
)


@pytest.fixture
def recordings(monkeypatch, tmp_path):
    """Load the real models and serve the recorded clips as references."""
    for name in ("librispeech", "librispeech-other"):
        shutil.copyfile(Path(__file__).with_name(f"{name}.wav"), tmp_path / f"{name}.wav")
    monkeypatch.setenv("SHADOWTALK_ALIGNER", "phoneme")
    monkeypatch.setenv("SHADOWTALK_PITCH", "torchcrepe")
    monkeypatch.setenv("SHADOWTALK_VAD", "energy")
    aligner = main.default_aligner()
    pitch = main.default_pitch_extractor()
    assert isinstance(aligner, Wav2Vec2PhonemeAligner)
    assert isinstance(pitch, CrepePitchExtractor)
    monkeypatch.setattr(main, "ALIGNER", aligner)
    monkeypatch.setattr(main, "PITCH_EXTRACTOR", pitch)
    monkeypatch.setattr(main, "REFERENCES_DIR", tmp_path)
    monkeypatch.setattr(main, "SESSIONS_DIR", tmp_path)
    monkeypatch.setattr(main, "REFERENCE_STORE", ReferenceStore())
    return tmp_path


def score_recording(pcm: bytes, reference_id: str) -> tuple[dict, dict, dict]:
    with TestClient(main.app) as client, client.websocket_connect("/ws/align") as ws:
        ws.send_json({"type": "start", "language": "en", "reference_id": reference_id})
        ready = ws.receive_json()
        assert ready["type"] == "ready"
        for offset in range(0, len(pcm), main.PCM_FRAME_BYTES):
            ws.send_bytes(pcm[offset:offset + main.PCM_FRAME_BYTES])
        ws.send_json({"type": "end"})
        return ready, ws.receive_json(), ws.receive_json()


def test_recorded_wav_returns_relative_gop_and_pitch(recordings):
    np.random.seed(0)  # CREPE dithers its pitch at random, which can push one delta past 0.2.
    reference_id = "librispeech"
    # Replay the same speaker as a baseline; a final 5 ms of silence also
    # exercises the partial-frame path without changing the spoken content.
    pcm = load_reference_pcm(recordings / f"{reference_id}.wav") + bytes(main.PCM_FRAME_BYTES // 4)
    ready, endpoint, score = score_recording(pcm, reference_id)

    assert endpoint["type"] == "endpoint"
    assert endpoint["reason"] == "client_end"
    assert endpoint["speech_ms"] > 0
    assert load_reference_pcm(recordings / endpoint["utterance_wav"]) == pcm
    assert score["type"] == "score"
    assert score["session_id"] == ready["session_id"]
    assert score["score_version"] == 1
    assert score["reference_id"] == reference_id
    assert score["alignment"] == score["reference_alignment"] == score["pitch"] == "ok"
    assert score["alignment_backend"] == "wav2vec2-phoneme"
    assert score["gop_source"] == "ctc_posteriors"
    assert score["pitch_backend"] == "torchcrepe"
    assert 0 < score["overall_gop"] <= 1
    scored = [row for row in score["scores"] if not row["flagged"]]
    assert len(scored) >= 3
    assert all(row["phoneme"] and 0 <= row["gop"] <= 1 for row in scored)
    assert all(
        row["gop"] is None and row["pitch_delta"] is None
        for row in score["scores"] if row["flagged"]
    )
    deltas = [row["pitch_delta"] for row in scored if row["pitch_delta"] is not None]
    assert deltas and all(math.isfinite(delta) and abs(delta) < 0.2 for delta in deltas)
    contour = score["pitch_contour"]
    assert contour["frame_s"] == pytest.approx(0.01)
    for trace in (contour["learner"], contour["reference"]):
        assert sum(sample is not None and math.isfinite(sample) for sample in trace) >= 10
    assert score["pitch_dtw_distance"] == pytest.approx(0, abs=0.2)


def test_different_recording_is_scored_as_the_learner(recordings):
    """Learner "where is that?" against reference "where is my brother now?".

    The two sides differ, so scoring the reference as the learner, or the
    other way round, fails here.
    """
    pcm = load_reference_pcm(recordings / "librispeech-other.wav")
    _, _, score = score_recording(pcm, "librispeech")

    assert score["alignment"] == score["reference_alignment"] == score["pitch"] == "ok"
    heard = score["transcript"].split()
    assert {"ð", "æ", "t"} <= set(heard)  # "that", which only the learner says
    assert {"b", "m"} <= set(score["skipped"])  # "my brother", only in the reference
    assert not {"b", "m"} & {row["phoneme"] for row in score["scores"]}
    contour = score["pitch_contour"]
    assert len(contour["learner"]) < len(contour["reference"])  # 1.7 s against 2.0 s
    assert score["pitch_dtw_distance"] > 1


@pytest.mark.parametrize("colour", [0, 1])  # white and pink
def test_background_noise_has_no_pitch(recordings, colour):
    spectrum = np.fft.rfft(np.random.default_rng(0).standard_normal(32_000))
    noise = np.fft.irfft(spectrum / np.maximum(np.arange(spectrum.size), 1) ** (colour / 2))
    pcm = (noise / np.abs(noise).max() * 300).astype("<i2").tobytes()
    assert not main.PITCH_EXTRACTOR.extract(pcm).voiced.any()
