"""The single scoring slot: disconnects, timeouts, and work done ahead of time."""

from threading import Event

import pytest
from fastapi.testclient import TestClient

from app import main
from app.services.alignment import AlignmentResult
from app.services.reference import ReferenceStore
from app.services.vad import save_utterance_wav

SPEECH = b"\x00\x20" * 320


class BlockingAligner:
    """Records each call and holds every one until released."""

    def __init__(self) -> None:
        self.calls: list[bytes] = []
        self.entered, self.release = Event(), Event()

    def align(self, pcm, language):
        self.calls.append(pcm)
        self.entered.set()
        self.release.wait(5)
        return AlignmentResult(language, "", [])


@pytest.fixture
def aligner(monkeypatch, tmp_path):
    stub = BlockingAligner()
    monkeypatch.setattr(main, "ALIGNER", stub)
    monkeypatch.setattr(main, "SESSIONS_DIR", tmp_path)
    monkeypatch.setattr(main, "REFERENCES_DIR", tmp_path)
    monkeypatch.setattr(main, "REFERENCE_STORE", ReferenceStore())
    yield stub
    stub.release.set()


def record(ws, frames: int) -> None:
    ws.send_json({"type": "start"})
    assert ws.receive_json()["type"] == "ready"
    for _ in range(frames):
        ws.send_bytes(SPEECH)
    ws.send_json({"type": "end"})
    assert ws.receive_json()["type"] == "endpoint"


def scored_frames(aligner) -> list[int]:
    return [len(pcm) // len(SPEECH) for pcm in aligner.calls]


# TestClient cancels the server side when a socket block exits, which would
# hide a missing disconnect handler. So both tests close and assert inside it.
def test_disconnected_learner_leaves_the_queue(aligner):
    with (
        TestClient(main.app) as client,
        client.websocket_connect("/ws/align") as first,
        client.websocket_connect("/ws/align") as gone,
        client.websocket_connect("/ws/align") as last,
    ):
        record(first, 1)
        assert aligner.entered.wait(2)
        record(gone, 2)
        gone.close()
        record(last, 3)
        aligner.release.set()
        assert first.receive_json()["type"] == "score"
        assert last.receive_json()["type"] == "score"
        assert scored_frames(aligner) == [1, 3]


def test_running_work_keeps_the_slot_after_a_disconnect(aligner):
    with (
        TestClient(main.app) as client,
        client.websocket_connect("/ws/align") as gone,
        client.websocket_connect("/ws/align") as last,
    ):
        record(gone, 1)
        assert aligner.entered.wait(2)
        aligner.entered.clear()
        gone.close()
        record(last, 2)
        assert not aligner.entered.wait(0.3)
        aligner.release.set()
        assert last.receive_json()["type"] == "score"
        assert scored_frames(aligner) == [1, 2]


def test_stuck_scoring_times_out_and_frees_the_slot(aligner, monkeypatch):
    monkeypatch.setattr(main, "SCORING_TIMEOUT_S", 0.2)
    with TestClient(main.app) as client, client.websocket_connect("/ws/align") as ws:
        record(ws, 1)
        assert ws.receive_json() == {"type": "error", "error": "scoring_timeout"}
        aligner.release.set()
        record(ws, 1)
        assert ws.receive_json()["type"] == "score"


def test_start_sent_during_scoring_is_kept(aligner):
    with TestClient(main.app) as client, client.websocket_connect("/ws/align") as ws:
        record(ws, 1)
        assert aligner.entered.wait(2)
        ws.send_json({"type": "start"})
        aligner.release.set()
        assert ws.receive_json()["type"] == "score"
        assert ws.receive_json()["type"] == "ready"


def test_reference_is_aligned_while_the_learner_speaks(aligner, tmp_path):
    save_utterance_wav(SPEECH * 4, tmp_path / "lesson.wav")
    with TestClient(main.app) as client, client.websocket_connect("/ws/align") as ws:
        ws.send_json({"type": "start", "language": "en", "reference_id": "lesson"})
        assert ws.receive_json()["type"] == "ready"
        assert aligner.entered.wait(2)  # nothing has been recorded yet
        assert aligner.calls == [SPEECH * 4]
        aligner.release.set()
        ws.send_bytes(SPEECH)
        ws.send_json({"type": "end"})
        assert ws.receive_json()["type"] == "endpoint"
        assert ws.receive_json()["reference_alignment"] == "ok"
    assert len(aligner.calls) == 2


def test_failed_reference_preparation_keeps_the_connection(aligner, monkeypatch, tmp_path):
    save_utterance_wav(SPEECH * 4, tmp_path / "lesson.wav")
    failed = Event()

    def fail(pcm, language):
        failed.set()
        raise RuntimeError("model crashed")

    monkeypatch.setattr(aligner, "align", fail)
    with TestClient(main.app) as client, client.websocket_connect("/ws/align") as ws:
        ws.send_json({"type": "start", "language": "en", "reference_id": "lesson"})
        assert ws.receive_json()["type"] == "ready"
        assert failed.wait(2)
        ws.send_bytes(SPEECH)
        ws.send_json({"type": "end"})
        assert ws.receive_json()["type"] == "endpoint"
        assert ws.receive_json()["type"] == "score"


def test_rejected_language_and_failed_save_are_reported(aligner, monkeypatch):
    def disk_full(session):
        raise OSError("No space left on device")

    monkeypatch.setattr(main.UtteranceSession, "save_utterance", disk_full)
    with TestClient(main.app) as client, client.websocket_connect("/ws/align") as ws:
        ws.send_json({"type": "start", "language": "klingon"})
        assert ws.receive_json() == {"type": "error", "error": "invalid_language"}
        ws.send_json({"type": "start", "language": "en"})
        assert ws.receive_json()["type"] == "ready"
        ws.send_bytes(SPEECH)
        ws.send_json({"type": "end"})
        assert ws.receive_json() == {"type": "error", "error": "recording_storage_failed"}


def test_models_warm_up_before_the_server_accepts_requests(monkeypatch):
    warmed = []

    class Model:
        def warm_up(self):
            warmed.append(self)

    monkeypatch.setattr(main, "ALIGNER", Model())
    monkeypatch.setattr(main, "PITCH_EXTRACTOR", Model())
    with TestClient(main.app):
        assert warmed == [main.ALIGNER, main.PITCH_EXTRACTOR]
