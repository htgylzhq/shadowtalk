"""ShadowTalk API.

Endpoints:
    GET  /health     liveness probe
    WS   /ws/align   streaming shadowing session

Streaming protocol (client -> server):
    - binary messages: 20 ms PCM16 frames, 16 kHz mono (640 bytes each)
    - text message {"type": "start", "language": "ja",
                    "reference_id": "<lesson sentence id>"}
    - text message {"type": "end"} when the utterance is finished

Server -> client:
    - {"type": "ready"} on start
    - {"type": "endpoint", ...} when Silero/energy VAD decides the
      utterance ended (silence after speech), even without an "end"
    - {"type": "score", ...} with per-unit GOP scores once alignment of
      the utterance completes. Scoring starts after endpointing.
    - {"type": "error", "error": "scoring_timeout"} instead of a score
      when the models take longer than SCORING_TIMEOUT_S

Day 2: VAD endpointing runs over the live stream and each finished
utterance is saved as a WAV under backend/data/sessions/<session>.wav
(never committed — see .gitignore). Silero VAD is used when torch and
the model are available; otherwise the energy VAD in services/vad.py
decides the endpoint.
"""

from __future__ import annotations

import importlib
import json
import logging
import os
import re
import time
import uuid
from collections.abc import AsyncIterator, Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from anyio import (
    CapacityLimiter,
    create_memory_object_stream,
    create_task_group,
    move_on_after,
    to_thread,
)
from anyio.abc import ObjectReceiveStream, ObjectSendStream, TaskGroup
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from app.services.alignment import (
    PHONEME_MODEL,
    Wav2Vec2PhonemeAligner,
    Aligner,
    AlignmentResult,
    AlignmentUnavailableError,
    WhisperXAligner,
    detect_language,
    profile_for,
    score_utterance,
)
from app.services.pitch import (
    CrepePitchExtractor,
    PitchContour,
    PitchExtractor,
    PitchUnavailableError,
)
from app.services.reference import ReferenceStore
from app.services.vad import (
    FRAME_MS,
    MIN_SPEECH_MS,
    VoiceActivityDetector,
    save_utterance_wav,
)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Load the configured models before accepting the first learner."""
    for model in (ALIGNER, PITCH_EXTRACTOR):
        warm_up = getattr(model, "warm_up", None)
        if warm_up is not None:
            await to_thread.run_sync(warm_up)
    yield


app = FastAPI(title="ShadowTalk API", version="0.1.0", lifespan=lifespan)
logger = logging.getLogger(__name__)
# Silero setup touches the shared torch.hub cache. Scoring shares its own
# slot for model initialization, inference, and reference-cache writes.
VAD_SETUP_LIMIT = CapacityLimiter(1)
SCORING_LIMIT = CapacityLimiter(1)
# A stuck model gives up its slot after this long. The iPhone app stops
# waiting after 30 s, so it still hears about the failure.
SCORING_TIMEOUT_S = 25.0
# Messages read ahead while an utterance is scored: 30 s of 20 ms frames.
READ_AHEAD_MESSAGES = 1500

SAMPLE_RATE_HZ = 16_000
# 20 ms of 16 kHz mono PCM16 = 320 samples = 640 bytes.
PCM_FRAME_BYTES = SAMPLE_RATE_HZ * FRAME_MS // 1000 * 2

SESSIONS_DIR = Path(__file__).resolve().parents[1] / "data" / "sessions"
REFERENCES_DIR = Path(__file__).resolve().parents[1] / "data" / "references"
# reference_id names a file under REFERENCES_DIR, so it is a bare slug.
REFERENCE_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")

# Day 4: cached reference alignments, keyed by reference_id. A
# reference recording is aligned once (same aligner as the learner)
# and reused for every attempt; see services/reference.py.
REFERENCE_STORE = ReferenceStore()

# Day 3: the aligner used to score finished utterances. None in local
# dev (no GPU / WhisperX stack here) — the score payload then says so
# explicitly ("alignment": "unavailable") instead of returning empty
# units as if alignment had run. Set it in production / on a GPU worker,
# e.g. `main.ALIGNER = WhisperXAligner(model_size="base", device="cuda")`,
# or via SHADOWTALK_ALIGNER=whisperx (see default_aligner below).


def _require(setting: str, *modules: str) -> None:
    """Fail startup when a requested scoring backend cannot be imported.

    Returning None instead would turn that part of scoring off without
    anyone noticing a broken install.
    """
    for module in modules:
        try:
            importlib.import_module(module)
        except Exception as exc:
            raise RuntimeError(f"{setting} is set, but {module} failed to import: {exc}") from exc


def _choice(setting: str, *known: str) -> str | None:
    """The setting's value, or None when unset; a misspelled one stops startup."""
    value = os.environ.get(setting)
    if not value:
        return None
    if value not in known:
        raise RuntimeError(f"{setting}={value!r} is not supported; use {' or '.join(known)}")
    return value


def default_aligner() -> Aligner | None:
    """Build the aligner from the environment, or None in local dev."""
    kind = _choice("SHADOWTALK_ALIGNER", "phoneme", "whisperx")
    device = os.environ.get("SHADOWTALK_DEVICE", "cpu")
    if kind == "phoneme":
        _require("SHADOWTALK_ALIGNER=phoneme", "torch", "transformers")
        return Wav2Vec2PhonemeAligner(
            model_name=os.environ.get("SHADOWTALK_PHONEME_MODEL", PHONEME_MODEL),
            device=device,
        )
    if kind is None:
        return None
    _require("SHADOWTALK_ALIGNER=whisperx", "faster_whisper", "whisperx")
    return WhisperXAligner(
        model_size=os.environ.get("SHADOWTALK_WHISPER_MODEL", "tiny"),
        device=os.environ.get("SHADOWTALK_DEVICE", "cpu"),
    )


# Day 5: F0 extractor for pitch-contour scoring. None in local dev (no
# torch / torchcrepe here) — the payload then says "pitch": "unavailable".
# Set it on a GPU worker, e.g. `main.PITCH_EXTRACTOR =
# CrepePitchExtractor(device="cuda")`, or via SHADOWTALK_PITCH=torchcrepe.
SCORE_PAYLOAD_VERSION = 1


def default_pitch_extractor() -> PitchExtractor | None:
    """Build the pitch extractor from the environment, or None in local dev."""
    if _choice("SHADOWTALK_PITCH", "torchcrepe") is None:
        return None
    _require("SHADOWTALK_PITCH=torchcrepe", "torchcrepe")
    return CrepePitchExtractor(
        model=os.environ.get("SHADOWTALK_CREPE_MODEL", "tiny"),
        device=os.environ.get("SHADOWTALK_DEVICE", "cpu"),
    )



ALIGNER: Aligner | None = default_aligner()
PITCH_EXTRACTOR: PitchExtractor | None = default_pitch_extractor()


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "service": "shadowtalk", "version": "0.1.0"}


class UtteranceSession:
    """Buffers one utterance's frames until endpointing."""

    def __init__(self) -> None:
        self.session_id: str = uuid.uuid4().hex[:12]
        self.frames: list[bytes] = []
        self.language_hint: str | None = None
        self.reference_id: str | None = None
        self.started_at: float = time.monotonic()
        self.vad = VoiceActivityDetector()
        self.endpoint_reason: str | None = None
        self.endpoint_sent: bool = False
        self._byte_buffer = b""

    @property
    def pcm(self) -> bytes:
        pcm = b"".join(self.frames)
        return pcm[:len(pcm) - len(pcm) % 2]

    @property
    def frame_count(self) -> int:
        return len(self.frames)

    def add_frame(self, data: bytes) -> bool:
        """Append a frame, run VAD over complete 20 ms chunks.

        Returns True when VAD endpointing just fired for this utterance.
        """
        if not data:
            return False
        self.frames.append(data)
        self._byte_buffer += data
        endpoint = False
        while len(self._byte_buffer) >= PCM_FRAME_BYTES:
            chunk, self._byte_buffer = (
                self._byte_buffer[:PCM_FRAME_BYTES],
                self._byte_buffer[PCM_FRAME_BYTES:],
            )
            result = self.vad.process_frame(chunk)
            if result.endpoint_reached:
                endpoint = True
        return endpoint

    def save_utterance(self) -> str | None:
        """Persist the utterance WAV; returns the file name, or None if empty."""
        pcm = self.pcm
        if not pcm:
            return None
        path = save_utterance_wav(pcm, SESSIONS_DIR / f"{self.session_id}.wav")
        return path.name


@app.websocket("/ws/align")
async def align_socket(websocket: WebSocket) -> None:
    await websocket.accept()
    send, receive = create_memory_object_stream[dict](READ_AHEAD_MESSAGES)
    async with create_task_group() as tasks:
        tasks.start_soon(_read_messages, websocket, send, tasks)
        await _serve_messages(websocket, receive, tasks)


async def _read_messages(
    websocket: WebSocket, send: ObjectSendStream[dict], tasks: TaskGroup
) -> None:
    """Keep reading during scoring, so a disconnect drops work still in line."""
    while True:
        message = await websocket.receive()
        if message["type"] == "websocket.disconnect":
            tasks.cancel_scope.cancel()
            return
        await send.send(message)


async def _serve_messages(
    websocket: WebSocket, receive: ObjectReceiveStream[dict], tasks: TaskGroup
) -> None:
    session: UtteranceSession | None = None
    try:
        async for message in receive:
            if "bytes" in message and message["bytes"] is not None:
                if session is None:
                    session = await to_thread.run_sync(UtteranceSession, limiter=VAD_SETUP_LIMIT)
                if not session.endpoint_sent and session.add_frame(message["bytes"]):
                    session.endpoint_sent = True
                    session.endpoint_reason = "vad"
                    await _finish_session(websocket, session)
                continue

            text = message.get("text")
            if not text:
                continue
            try:
                event = json.loads(text)
            except json.JSONDecodeError:
                continue
            if not isinstance(event, dict):
                continue

            if event.get("type") == "start":
                reference_id = event.get("reference_id")
                if reference_id is not None and not (
                    isinstance(reference_id, str) and REFERENCE_ID_RE.fullmatch(reference_id)
                ):
                    await websocket.send_json(
                        {"type": "error", "error": "invalid_reference_id"}
                    )
                    continue
                language = event.get("language")
                if language is not None:
                    try:
                        if not isinstance(language, str):
                            raise ValueError
                        detect_language(b"", hint=language)
                    except ValueError:
                        await websocket.send_json({"type": "error", "error": "invalid_language"})
                        continue
                session = await to_thread.run_sync(UtteranceSession, limiter=VAD_SETUP_LIMIT)
                session.language_hint = language
                session.reference_id = reference_id
                await websocket.send_json({"type": "ready", "session_id": session.session_id})
                if _reference_needs_preparing(reference_id, language):
                    tasks.start_soon(_prepare_reference, reference_id, language)

            elif event.get("type") == "end":
                if session is None:
                    session = await to_thread.run_sync(UtteranceSession, limiter=VAD_SETUP_LIMIT)
                if session.endpoint_sent:
                    continue
                session.endpoint_sent = True
                session.endpoint_reason = "client_end"
                await _finish_session(websocket, session)
    except WebSocketDisconnect:
        return


async def _finish_session(websocket: WebSocket, session: UtteranceSession) -> None:
    """Save the utterance, tell the client it ended, then score it."""
    try:
        wav_name = await to_thread.run_sync(session.save_utterance)
    except OSError:
        logger.exception("Failed to save recording %s", session.session_id)
        await websocket.send_json({"type": "error", "error": "recording_storage_failed"})
        return
    await websocket.send_json(
        {
            "type": "endpoint",
            "session_id": session.session_id,
            "reason": session.endpoint_reason,
            "speech_ms": session.vad.speech_ms,
            "utterance_wav": wav_name,
        }
    )
    try:
        score = await _run_in_scoring_slot(_score_session, session, wav_name)
    except TimeoutError:
        logger.error("Scoring timed out for %s", session.session_id)
        score = {"type": "error", "error": "scoring_timeout"}
    await websocket.send_json(score)


async def _run_in_scoring_slot(func: Callable[..., Any], *args: object) -> Any:
    """Run model work in the single scoring slot.

    A disconnect cancels work that is still waiting. Work that has started
    cannot be stopped, so it keeps the slot until it ends or times out.
    """
    async with SCORING_LIMIT:
        with move_on_after(SCORING_TIMEOUT_S, shield=True):
            return await to_thread.run_sync(
                func, *args, abandon_on_cancel=True, limiter=CapacityLimiter(1)
            )
    raise TimeoutError


def _reference_needs_preparing(reference_id: str | None, language: str | None) -> bool:
    return (
        ALIGNER is not None
        and reference_id is not None
        and language is not None
        and REFERENCE_STORE.get(reference_id) is None
        and (REFERENCES_DIR / f"{reference_id}.wav").exists()
    )


async def _prepare_reference(reference_id: str, language: str) -> None:
    """Align the reference while the learner speaks instead of afterwards."""

    def prepare() -> None:
        wav_path = REFERENCES_DIR / f"{reference_id}.wav"
        REFERENCE_STORE.align_from_wav(
            reference_id, wav_path, detect_language(b"", hint=language), ALIGNER
        )
        if PITCH_EXTRACTOR is not None:
            REFERENCE_STORE.pitch_contour(reference_id, PITCH_EXTRACTOR, wav_path)

    try:
        await _run_in_scoring_slot(prepare)
    except Exception:
        # Scoring tries again and reports the failure to the learner.
        logger.warning("Could not prepare reference %s", reference_id, exc_info=True)


def _score_session(
    session: UtteranceSession, wav_name: str | None = None
) -> dict:
    """Run alignment + scoring for a finished utterance.

    Day 4: the learner is scored *relative* to the canonical reference
    alignment for session.reference_id when one is available — from the
    in-memory ReferenceStore, or by aligning
    data/references/<reference_id>.wav once and caching it. When no
    reference exists the payload says so ("missing") and scoring falls
    back to the learner units alone, as in Day 3.
    """
    pcm = session.pcm
    # The aligner finds phonemes even in room noise, so a clip without speech
    # must not reach it. The VAD misses quiet speech and counts a tap on the
    # phone, so the pitch model decides unless the VAD heard enough speech.
    has_speech = session.vad.speech_ms > 0
    pitch: tuple[str, PitchContour | None, PitchContour | None] | None = None
    if session.vad.speech_ms < MIN_SPEECH_MS and any(pcm):
        pitch = _pitch_contours(session, pcm)
        if pitch[1] is not None:
            has_speech = bool(pitch[1].voiced.any())
    language = detect_language(pcm, hint=session.language_hint)
    profile = profile_for(language)

    # On a CPU the two models use different cores well, so run them together.
    # On a GPU they share one queue, and it gains nothing.
    pitch_job: Future | None = None
    if has_speech and pitch is None and getattr(PITCH_EXTRACTOR, "device", None) == "cpu":
        pool = ThreadPoolExecutor(max_workers=1)
        pitch_job = pool.submit(_pitch_contours, session, pcm)
        pool.shutdown(wait=False)

    aligner = ALIGNER
    alignment_status = "ok" if aligner is not None else "unavailable"
    if not has_speech:
        alignment_status = "no_speech"
    learner = AlignmentResult(language=language, transcript="", units=[])
    if aligner is not None and has_speech:
        try:
            learner = aligner.align(pcm, language)
        except AlignmentUnavailableError:
            alignment_status = "unavailable"
        except Exception:
            logger.exception("Learner alignment failed for %s", session.session_id)
            alignment_status = "error"

    reference = AlignmentResult(language=language, transcript="", units=[])
    reference_status = "missing"
    if session.reference_id:
        cached = REFERENCE_STORE.get(session.reference_id)
        if cached is not None:
            reference = cached
            reference_status = "ok"
        else:
            wav_path = REFERENCES_DIR / f"{session.reference_id}.wav"
            if wav_path.exists():
                if aligner is None or not has_speech:
                    reference_status = "unavailable"
                else:
                    try:
                        reference = REFERENCE_STORE.align_from_wav(
                            session.reference_id, wav_path, language, aligner
                        )
                        reference_status = "ok"
                    except AlignmentUnavailableError:
                        reference_status = "unavailable"
                    except Exception:
                        logger.exception("Reference alignment failed for %s", session.session_id)
                        reference_status = "error"
    if has_speech:
        pitch_status, learner_pitch, reference_pitch = pitch or (
            pitch_job.result() if pitch_job is not None else _pitch_contours(session, pcm)
        )
    else:
        pitch_status = "unvoiced" if pcm and PITCH_EXTRACTOR is not None else "unavailable"
        learner_pitch = reference_pitch = None
    result = score_utterance(
        learner,
        reference,
        learner_pitch=learner_pitch,
        reference_pitch=reference_pitch,
    )
    if pitch_status == "ok" and result.pitch_dtw_distance is None:
        pitch_status = "unvoiced"

    latency_ms = int((time.monotonic() - session.started_at) * 1000)
    return {
        "type": "score",
        "session_id": session.session_id,
        "language": language.value,
        "alignment_unit": profile.unit.value,
        "alignment": alignment_status,
        "alignment_backend": getattr(aligner, "name", None) if aligner else None,
        "transcript": learner.transcript,
        "reference_id": session.reference_id,
        "reference_alignment": reference_status,
        "skipped": result.skipped,
        "duration_dtw_distance": result.duration_dtw_distance,
        "frames_received": session.frame_count if pcm else 0,
        "utterance_wav": wav_name,
        "endpoint_reason": session.endpoint_reason,
        "vad_backend": session.vad.backend,
        "speech_ms": session.vad.speech_ms,
        "overall_gop": result.overall_gop,
        "gop_source": result.gop_source,
        "pitch": pitch_status,
        "pitch_backend": getattr(PITCH_EXTRACTOR, "name", None),
        "pitch_dtw_distance": result.pitch_dtw_distance,
        **(
            {"pitch_contour": result.pitch_comparison.contour_payload()}
            if result.pitch_comparison is not None
            else {}
        ),
        "units": [
            {
                "label": u.label,
                "gop": u.gop,
                "flagged": u.flagged,
                "duration_ratio": u.duration_ratio,
            }
            for u in result.units
        ],
        # Score payload v1 (Day 5): one entry per aligned unit. "phoneme"
        # is the unit label in the language profile's unit set (phoneme,
        # mora, or initial/final); "flagged" means confidence-gated, so
        # gop and pitch_delta are None and it is not a learner error.
        "score_version": SCORE_PAYLOAD_VERSION,
        "scores": [
            {
                # The unit label: an IPA phoneme with the phoneme aligner
                # (a Mandarin initial or toned final), a word with WhisperX.
                "phoneme": u.label,
                # Lesson word of the unit; None without <id>.txt lesson text.
                "word": u.word,
                "gop": u.gop,
                "pitch_delta": u.pitch_delta,
                # Mandarin finals only: lexical tone (1-4, 5 = neutral) and
                # the RMS semitone gap of the pitch shape vs. the reference.
                "tone": u.tone,
                "tone_distance": u.tone_distance,
                "flagged": u.flagged,
            }
            for u in result.units
        ],
        "session_ms": latency_ms,
    }


def _pitch_contours(
    session: UtteranceSession, pcm: bytes,
) -> tuple[str, PitchContour | None, PitchContour | None]:
    """F0 contours for the learner and the session's reference.

    Status: "ok" (both extracted), "missing" (no reference audio),
    "unavailable" (no extractor / torchcrepe), or "error".
    """
    extractor = PITCH_EXTRACTOR
    if extractor is None:
        return "unavailable", None, None
    try:
        learner_pitch = extractor.extract(pcm)
        reference_pitch = None
        if session.reference_id:
            reference_pitch = REFERENCE_STORE.pitch_contour(
                session.reference_id,
                extractor,
                REFERENCES_DIR / f"{session.reference_id}.wav",
            )
    except PitchUnavailableError:
        return "unavailable", None, None
    except Exception:
        logger.exception("Pitch extraction failed for %s", session.session_id)
        return "error", None, None
    if reference_pitch is None:
        return "missing", learner_pitch, None
    return "ok", learner_pitch, reference_pitch
