"""Text and voice HTTP API."""

from __future__ import annotations

import logging
import tempfile
import threading
import time
import uuid
from pathlib import Path

import httpx
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from voice.agent import ask
from voice.speech import (
    VOICE_PATH,
    SpeechError,
    inspect_wav,
    release_whisper,
    synthesize,
    transcribe,
    whisper_status,
)

log = logging.getLogger("voice.api")
app = FastAPI()
_CALLS = threading.Lock()


class ChatIn(BaseModel):
    text: str = Field(min_length=1, max_length=4000)


def runner(text: str) -> dict:
    """One model call at a time. Qwen and Whisper do not both fit in 8 GB."""
    with _CALLS:
        return ask(text)


@app.middleware("http")
async def request_id(request: Request, call_next):
    incoming = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    request.state.request_id = incoming
    try:
        response = await call_next(request)
    except Exception:
        log.exception("request %s failed", incoming)
        return JSONResponse(status_code=500, content={"detail": "request failed", "request_id": incoming})
    response.headers["X-Request-Id"] = incoming
    log.info("%s %s %s", incoming, request.method, request.url.path)
    return response


def _fail(status: int, detail: str) -> None:
    raise HTTPException(status_code=status, detail=detail[:300])


@app.get("/health")
def health() -> JSONResponse:
    """Report component files and the Ollama process. A running API is not enough."""
    ollama = False
    try:
        response = httpx.get("http://127.0.0.1:11434/api/tags", timeout=2.0)
        names = [item.get("name", "") for item in response.json().get("models", [])]
        ollama = response.status_code == 200 and any(name.startswith("qwen2.5") for name in names)
    except httpx.HTTPError:
        ollama = False
    body = {
        "api": "up",
        "piper_voice_file": VOICE_PATH.exists(),
        "ollama_qwen_listed": ollama,
        "whisper_loaded": whisper_status()["loaded"],
        "ready_for_voice": VOICE_PATH.exists() and ollama,
    }
    status = 200 if body["ready_for_voice"] else 503
    return JSONResponse(status_code=status, content=body)


@app.post("/chat")
def chat(body: ChatIn, request: Request) -> dict:
    started = time.perf_counter()
    try:
        result = runner(body.text)
    except Exception as exc:
        log.exception("chat failed")
        _fail(500, str(exc).splitlines()[0])
    result["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
    result["request_id"] = request.state.request_id
    return result


@app.post("/voice")
def voice(request: Request, audio: UploadFile = File(...)) -> FileResponse:
    started = time.perf_counter()
    raw = audio.file.read()
    if not raw:
        _fail(400, "empty audio")
    if len(raw) < 44 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        _fail(415, "unsupported audio: expected a WAV file")
    try:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "in.wav"
            source.write_bytes(raw)
            try:
                inspect_wav(source)
            except SpeechError as exc:
                _fail(400, str(exc))
            try:
                heard = transcribe(str(source))
            finally:
                release_whisper()
            if not heard["text"]:
                _fail(400, "no speech detected")
            result = runner(heard["text"])
            target = Path("data/last-reply.wav")
            spoken = synthesize(result["reply"] or "I have no reply.", str(target))
    except HTTPException:
        raise
    except SpeechError as exc:
        _fail(400, str(exc))
    except Exception as exc:
        log.exception("voice failed")
        _fail(500, str(exc).splitlines()[0])
    elapsed = round((time.perf_counter() - started) * 1000, 1)
    return FileResponse(
        target,
        media_type="audio/wav",
        headers={
            "X-Request-Id": request.state.request_id,
            "X-Latency-Ms": str(elapsed),
            "X-Transcript": heard["text"][:200],
            "X-Whisper-Ms": str(heard["latency_ms"]),
            "X-Piper-Ms": str(spoken["latency_ms"]),
        },
    )
