"""Speech in and speech out.

Whisper is faster-whisper `medium`. CUDA float16 is tried first. If that load
fails, the same call uses CPU int8 and records the fallback. Piper uses the
Lessac medium voice on CPU so it does not share the GPU with Whisper or Ollama.
"""

from __future__ import annotations

import gc
import shutil
import subprocess
import time
import wave
from pathlib import Path

# Versions that transcribed on this machine with faster-whisper medium, CUDA float16.
# Install with: pip install -e '.[cuda]'
CUDA_PINS = (
    ("nvidia-cublas-cu12", "12.9.3.13"),
    ("nvidia-cuda-nvrtc-cu12", "12.9.86"),
    ("nvidia-cudnn-cu12", "9.29.0.40"),
)

VOICE_PATH = Path("data/voices/en_US-lessac-medium.onnx")
VOICE_URL = (
    "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/"
    "en_US-lessac-medium.onnx"
)

_WHISPER = None
_WHISPER_META = {"model": "medium", "device": None, "compute_type": None, "fallback_error": None}
_PIPER = None


class SpeechError(RuntimeError):
    """The audio could not be read, transcribed, or synthesized."""


def whisper_status() -> dict:
    return {"loaded": _WHISPER is not None, **_WHISPER_META, "voice_file": VOICE_PATH.exists()}


def release_whisper() -> None:
    """Drop the Whisper model so the GPU can load Qwen."""
    global _WHISPER
    _WHISPER = None
    gc.collect()


def inspect_wav(path: str | Path) -> dict:
    file_path = Path(path)
    if not file_path.exists():
        raise SpeechError(f"audio file not found: {file_path}")
    raw = file_path.read_bytes()
    if len(raw) < 44 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise SpeechError("unsupported audio: expected a WAV file")
    try:
        handle = wave.open(str(file_path), "rb")
    except wave.Error as exc:
        raise SpeechError(f"corrupt wav: {exc}") from exc
    try:
        frames = handle.getnframes()
        rate = handle.getframerate()
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        audio = handle.readframes(frames)
    finally:
        handle.close()
    if frames <= 0 or rate <= 0:
        raise SpeechError("empty audio")
    duration = frames / rate
    silent = audio == b"\x00" * len(audio) or not any(audio)
    return {
        "path": str(file_path),
        "bytes": len(raw),
        "sample_rate": rate,
        "channels": channels,
        "sample_width": width,
        "frames": frames,
        "duration_s": round(duration, 3),
        "silent": silent,
    }


def cuda_library_dirs() -> list[str]:
    import importlib.util

    directories = []
    for package in ("nvidia.cublas", "nvidia.cudnn"):
        spec = importlib.util.find_spec(package)
        if spec is None or not spec.submodule_search_locations:
            continue
        lib_dir = Path(spec.submodule_search_locations[0]) / "lib"
        if lib_dir.is_dir():
            directories.append(str(lib_dir))
    return directories


def _preload_cuda_libraries() -> str | None:
    """Load pip-installed cuBLAS and cuDNN before ctranslate2 asks for them."""
    import ctypes
    import importlib.util

    import os

    directories = []
    for package, library in (("nvidia.cublas", "libcublas.so.12"), ("nvidia.cudnn", "libcudnn.so.9")):
        spec = importlib.util.find_spec(package)
        if spec is None or not spec.submodule_search_locations:
            return f"{package} is not installed"
        lib_dir = Path(spec.submodule_search_locations[0]) / "lib"
        path = lib_dir / library
        if not path.exists():
            return f"missing {path}"
        directories.append(str(lib_dir))
    os.environ["LD_LIBRARY_PATH"] = ":".join(directories + [os.environ.get("LD_LIBRARY_PATH", "")]).rstrip(":")
    for directory, library in (
        (directories[0], "libcublas.so.12"),
        (directories[0], "libcublasLt.so.12"),
        (directories[1], "libcudnn.so.9"),
    ):
        ctypes.CDLL(str(Path(directory) / library), mode=ctypes.RTLD_GLOBAL)
    return None


def _load_whisper():
    global _WHISPER
    if _WHISPER is not None:
        return _WHISPER
    from faster_whisper import WhisperModel

    preload_error = _preload_cuda_libraries()
    try:
        if preload_error:
            raise OSError(preload_error)
        _WHISPER = WhisperModel("medium", device="cuda", compute_type="float16")
        _WHISPER_META.update(device="cuda", compute_type="float16", fallback_error=None)
    except Exception as exc:
        _WHISPER = WhisperModel("medium", device="cpu", compute_type="int8")
        _WHISPER_META.update(device="cpu", compute_type="int8", fallback_error=str(exc))
    return _WHISPER


def _cpu_whisper():
    global _WHISPER
    from faster_whisper import WhisperModel

    _WHISPER = None
    gc.collect()
    _WHISPER = WhisperModel("medium", device="cpu", compute_type="int8")
    return _WHISPER


def cuda_runtime_status() -> dict:
    """Compare installed CUDA wheels with the pinned versions. Does not load Whisper."""
    import importlib.metadata as metadata

    packages = []
    missing = []
    mismatch = []
    for name, required in CUDA_PINS:
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            installed = None
            missing.append(name)
        if installed is not None and installed != required:
            mismatch.append({"package": name, "installed": installed, "required": required})
        packages.append({"package": name, "required": required, "installed": installed})
    return {"packages": packages, "missing": missing, "mismatch": mismatch, "ready": not missing and not mismatch}


def transcribe_cuda(wav_path: str) -> dict:
    """Transcribe on CUDA. Raises SpeechError instead of falling back to CPU."""
    global _WHISPER
    status = cuda_runtime_status()
    if not status["ready"]:
        raise SpeechError(f"CUDA runtime pins are not installed: {status}")
    info = inspect_wav(wav_path)
    preload_error = _preload_cuda_libraries()
    if preload_error:
        raise SpeechError(preload_error)
    from faster_whisper import WhisperModel

    _WHISPER = None
    gc.collect()
    try:
        _WHISPER = WhisperModel("medium", device="cuda", compute_type="float16")
    except Exception as exc:
        _WHISPER = None
        raise SpeechError(f"CUDA Whisper load failed: {exc}") from exc
    _WHISPER_META.update(device="cuda", compute_type="float16", fallback_error=None)
    started = time.perf_counter()
    samples = load_wav_mono_16k(wav_path)
    try:
        segments, recognized = _WHISPER.transcribe(samples)
    except Exception as exc:
        raise SpeechError(f"CUDA transcription failed: {exc}") from exc
    text = " ".join(segment.text.strip() for segment in segments).strip()
    if _WHISPER_META.get("device") != "cuda" or _WHISPER_META.get("fallback_error"):
        raise SpeechError("transcription did not stay on CUDA")
    return {
        "text": text,
        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        "model": "medium",
        "device": "cuda",
        "compute_type": "float16",
        "fallback_error": None,
        "language": getattr(recognized, "language", None),
        "audio": info,
        "runtime": status,
        "decoder": "wave module resampled to 16 kHz mono float32; PyAV was not used",
    }


def transcribe(wav_path: str) -> dict:
    """Transcribe one WAV file. Raises SpeechError for missing, empty, or corrupt audio."""
    info = inspect_wav(wav_path)
    started = time.perf_counter()
    model = _load_whisper()
    # faster-whisper 1.2.1 calls av.open(..., metadata_errors="ignore").
    # Installed PyAV 19.0.2 rejects that argument, so WAV is decoded here.
    samples = load_wav_mono_16k(wav_path)
    try:
        segments, recognized = model.transcribe(samples)
    except Exception as exc:
        if _WHISPER_META.get("device") != "cuda":
            raise
        _WHISPER_META["fallback_error"] = str(exc)
        model = _cpu_whisper()
        _WHISPER_META.update(device="cpu", compute_type="int8")
        segments, recognized = model.transcribe(samples)
    text = " ".join(segment.text.strip() for segment in segments).strip()
    return {
        "text": text,
        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        "model": "medium",
        "device": _WHISPER_META["device"],
        "compute_type": _WHISPER_META["compute_type"],
        "fallback_error": _WHISPER_META["fallback_error"],
        "language": getattr(recognized, "language", None),
        "audio": info,
        "decoder": "wave module resampled to 16 kHz mono float32; PyAV was not used",
    }


def load_wav_mono_16k(path: str | Path):
    """Read a WAV file into the float32 array Whisper expects."""
    import audioop

    import numpy as np

    handle = wave.open(str(path), "rb")
    try:
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        rate = handle.getframerate()
        pcm = handle.readframes(handle.getnframes())
    finally:
        handle.close()
    if not pcm or channels <= 0 or width <= 0 or rate <= 0:
        raise SpeechError("empty audio")
    if channels == 2:
        pcm = audioop.tomono(pcm, width, 0.5, 0.5)
        channels = 1
    if channels != 1:
        raise SpeechError(f"unsupported channel count: {channels}")
    if width != 2:
        pcm = audioop.lin2lin(pcm, width, 2)
    if rate != 16000:
        pcm, _ = audioop.ratecv(pcm, 2, 1, rate, 16000, None)
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


def synthesize(text: str, wav_path: str) -> dict:
    """Write a WAV file with Piper. Empty text is rejected before the model runs."""
    global _PIPER
    if not text or not text.strip():
        raise SpeechError("empty text")
    if _PIPER is None:
        from piper import PiperVoice

        if not VOICE_PATH.exists():
            raise SpeechError(f"missing piper voice at {VOICE_PATH}. Download {VOICE_URL}")
        _PIPER = PiperVoice.load(str(VOICE_PATH), use_cuda=False)
    destination = Path(wav_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with wave.open(str(destination), "wb") as handle:
        _PIPER.synthesize_wav(text, handle)
    latency_ms = round((time.perf_counter() - started) * 1000, 1)
    info = inspect_wav(destination)
    if info["duration_s"] <= 0 or info["bytes"] <= 44:
        raise SpeechError("piper wrote empty audio")
    return {"latency_ms": latency_ms, "device": "cpu", "voice": str(VOICE_PATH), **info}


def capture_microphone(wav_path: str, seconds: float = 2.0, device: str = "plughw:0,10") -> dict:
    """Record a short clip with arecord. Does not keep recording after `seconds`."""
    whole = int(round(seconds))
    if abs(seconds - whole) > 0.05 or whole < 1 or whole > 10:
        raise SpeechError("recording duration must be a whole number of seconds from 1 to 10")
    if shutil.which("arecord") is None:
        raise SpeechError("arecord is not installed")
    destination = Path(wav_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "arecord",
        "-D",
        device,
        "-f",
        "S16_LE",
        "-r",
        "16000",
        "-c",
        "1",
        "-d",
        str(whole),
        str(destination),
    ]
    started = time.perf_counter()
    completed = subprocess.run(command, capture_output=True, text=True, timeout=seconds + 10)
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "arecord failed").strip()
        raise SpeechError(detail[:300])
    info = inspect_wav(destination)
    return {
        "device": device,
        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        "rms": _rms(destination),
        **info,
    }


def _rms(path: Path) -> float:
    import audioop

    handle = wave.open(str(path), "rb")
    try:
        frames = handle.readframes(handle.getnframes())
        width = handle.getsampwidth()
    finally:
        handle.close()
    if not frames:
        return 0.0
    return round(audioop.rms(frames, width), 1)
