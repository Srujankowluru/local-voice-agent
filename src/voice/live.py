"""Machine checks. These call Whisper, Piper, Ollama, or Open-Meteo. Pytest does not."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import wave
from datetime import datetime, timezone
from pathlib import Path

from voice.corpus import DOCS, questions
from voice.rag import DocIndex
from voice.speech import capture_microphone, release_whisper, synthesize
from voice.store import ROOT, guard, scrub
from voice.tools import weather

PROMPTS = [
    ("conversation", "Hello. What can you help me with?", None),
    ("calculation", "What is (2 plus 3) times 4?", "calculate"),
    ("retrieval", "What is the torque limit of pump P-7?", "search_docs"),
    ("task", "Add a task to inspect the pump.", "add_task"),
    ("error", "Complete task 99999.", "complete_task"),
]
FACTS = [
    ("What is the torque limit of pump P-7?", "42 Nm", "pump-p7"),
    ("How many litres does tank T-9 hold?", "1200", "tank-t9"),
    ("What is the full-load current of motor M-1?", "27 A", "motor-m1"),
    ("What is the certificate number for gauge G-5?", "CAL-4481", "gauge-g5"),
    ("How often is bearing B-8 greased?", "30 days", "bearing-b8"),
]
SUPPORT = FACTS + [
    ("Which seal kit does pump P-3 use?", "SK-19", "pump-p3"),
    ("At what vibration does sensor S-12 alarm?", "4.5", "sensor-s12"),
    ("What temperature warning does sensor S-2 use?", "95", "sensor-s2"),
    ("When is filter F-1 changed?", "500", "filter-f1"),
    ("When does relay R-2 trip?", "32 A", "relay-r2"),
    ("What is the rating of breaker Q-1?", "63 A", "breaker-q1"),
    ("What NPSH does pump P-7 require?", "3.2", "npsh"),
    ("What is the duty point of pump P-7?", "40 m3/h", "duty"),
    ("What is the radial alignment limit for coupling C-2?", "0.05", "coupling-c2"),
    ("Which purchase order supplied pump P-7?", "PO-1788", "vendor"),
    ("Which revision of PID-14 is current?", "PID-14", "drawing"),
    ("How much oil does the gearbox hold?", "8 litres", "oil-46"),
    ("What supply voltage does PLC rack 1 use?", "24 V", "plc-1"),
    ("How long does the pump-room emergency lighting last?", "90 minutes", "light"),
    ("Which channel do the maintenance radios use?", "channel 3", "radio"),
    ("What time does the night shift start?", "22:00", "shift"),
    ("Which RAL colour is used on repaired line A pipe?", "RAL 5015", "paint"),
    ("What equipment tag is assigned to pump P-7?", "U1-P-7", "tag"),
    ("What is the canteen wifi password?", None, None),
]


def retrieval_report() -> dict:
    index = DocIndex()
    rows = []
    for text, doc_id in questions():
        hits = [hit["id"] for hit in index.search(text, k=5)]
        rank = hits.index(doc_id) + 1 if doc_id in hits else None
        rows.append({"question": text, "wanted": doc_id, "hits": hits, "rank": rank})
    size = len(rows)

    def recall(k: int) -> float:
        return round(sum(row["rank"] is not None and row["rank"] <= k for row in rows) / size, 4)

    return {
        "embedding": "sha256-bag-of-words",
        "preprocessing": "lowercase tokens, drop stopwords and one-character tokens, L2-normalized 384-d hash",
        "corpus_documents": len(DOCS),
        "chunking": "one note is one document",
        "queries": size,
        "recall_at_1": recall(1),
        "recall_at_3": recall(3),
        "recall_at_5": recall(5),
        "metric": "the labelled note id is inside the top k. This is not answer accuracy.",
        "failures": [row for row in rows if row["rank"] is None or row["rank"] > 3],
        "rows": rows,
    }


def _silence(path: Path, seconds: float = 1.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x00" * int(16000 * seconds))


def _playable(path: str) -> dict:
    from voice.speech import inspect_wav

    info = inspect_wav(path)
    info["playable"] = info["duration_s"] > 0.2 and info["bytes"] > 1000 and not info["silent"]
    return info


def _transcribe_batch(paths: list[str]) -> list[dict]:
    import subprocess

    destination = ROOT / "data" / "captures" / "transcripts.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    code = (
        "import json,sys\n"
        "from voice.speech import transcribe, release_whisper\n"
        "rows=[]\n"
        "for path in json.loads(sys.argv[1]):\n"
        "    try:\n"
        "        rows.append(transcribe(path))\n"
        "    except Exception as exc:\n"
        "        rows.append({'error': str(exc), 'path': path})\n"
        "release_whisper()\n"
        "open(sys.argv[2],'w').write(json.dumps(rows))\n"
    )
    import os

    from voice.speech import cuda_library_dirs

    env = os.environ.copy()
    libraries = ":".join(cuda_library_dirs())
    if libraries:
        env["LD_LIBRARY_PATH"] = libraries + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    completed = subprocess.run(
        [sys.executable, "-c", code, json.dumps(paths), str(destination)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=1800,
        env=env,
    )
    if completed.returncode != 0 or not destination.exists():
        raise RuntimeError((completed.stderr or completed.stdout or "whisper process failed")[-2000:])
    return json.loads(destination.read_text())


def voice_round(folder: Path | None = None) -> dict:
    """File audio through Whisper, the agent, and Piper. Silence is the controlled failure."""
    from voice.agent import ask

    folder = folder or (ROOT / "data" / "captures")
    folder.mkdir(parents=True, exist_ok=True)
    microphone = []
    for device in ("plughw:0,10", "plughw:0,1"):
        target = folder / f"mic-{device.replace(':', '-')}.wav"
        try:
            clip = capture_microphone(str(target), seconds=2.0, device=device)
            clip["speech_detected"] = clip["rms"] > 200
            microphone.append(clip)
        except Exception as exc:
            microphone.append({"device": device, "error": str(exc)})

    inputs = []
    for name, text, expected in PROMPTS:
        path = folder / f"in-{name}.wav"
        spoken = synthesize(text, str(path))
        inputs.append({"name": name, "prompt": text, "expect": expected, "wav": str(path), "piper": spoken})
    silence = folder / "in-silence.wav"
    _silence(silence)

    # A separate process so the Whisper CUDA context is gone before Qwen loads.
    batch = _transcribe_batch([item["wav"] for item in inputs] + [str(silence)])
    transcripts = []
    for item, heard in zip(inputs, batch[:-1]):
        heard = heard if isinstance(heard, dict) else {"error": "bad transcript"}
        transcripts.append({"name": item["name"], "prompt": item["prompt"], **heard})
    silence_row = batch[-1] if batch else {"error": "no silence result"}
    silence_heard = None if "error" in silence_row and "text" not in silence_row else silence_row
    silence_error = silence_row.get("error") if isinstance(silence_row, dict) else None
    first = next((row for row in transcripts if row.get("device")), {})
    whisper = {
        "model": "medium",
        "device": first.get("device"),
        "compute_type": first.get("compute_type"),
        "fallback_error": first.get("fallback_error"),
        "process": "subprocess",
    }

    turns = []
    for item, heard in zip(inputs, transcripts):
        if heard.get("error"):
            turns.append({"name": item["name"], "success": False, "error": heard["error"], "transcript": heard})
            continue
        if not heard.get("text"):
            turns.append({"name": item["name"], "success": False, "error": "empty transcript", "transcript": heard})
            continue
        result = ask(heard["text"])
        reply_path = folder / f"out-{item['name']}.wav"
        try:
            audio = synthesize(result["reply"] or "", str(reply_path))
            playable = _playable(str(reply_path))
            synth_error = None
        except Exception as exc:
            audio = None
            playable = {"playable": False}
            synth_error = str(exc)
        tools_used = result.get("tools", [])
        tool_names = [tool["name"] for tool in tools_used]
        tool_text = "\n".join(str(tool.get("result") or "") for tool in tools_used).lower()
        reply_text = str(result.get("reply") or "").lower()
        expected = item["expect"]
        if item["name"] == "conversation":
            succeeded = playable.get("playable") is True
        elif item["name"] == "error":
            surfaced = any(
                phrase in reply_text
                for phrase in ("no such task", "no task", "does not exist", "doesn't exist")
            )
            succeeded = (
                playable.get("playable") is True
                and tool_names == ["complete_task"]
                and tool_text.strip() == "no such task"
                and surfaced
                and "updated" not in reply_text
            )
        else:
            succeeded = playable.get("playable") is True and expected in tool_names
        turns.append(
            {
                "name": item["name"],
                "prompt": item["prompt"],
                "transcript": heard["text"],
                "whisper_ms": heard["latency_ms"],
                "tools": tools_used,
                "reply": result.get("reply"),
                "agent_ms": result.get("latency_ms"),
                "piper": audio,
                "output": playable,
                "synth_error": synth_error,
                "success": succeeded,
            }
        )
    return {
        "microphone": microphone,
        "whisper": whisper,
        "silence": {"error": silence_error, "transcript": silence_heard},
        "turns": turns,
        "note": "Input wav files were synthesized with Piper, then transcribed. They are audio files, not typed text. Microphone clips are separate and are not counted as these turns.",
    }


def answer_sample() -> dict:
    from voice.agent import ask

    rows = []
    for question, fact, doc_id in FACTS:
        result = ask(question)
        reply = result.get("reply") or ""
        blobs = " ".join(tool.get("result", "") for tool in result.get("tools", []))
        rows.append(
            {
                "question": question,
                "expected_fact": fact,
                "expected_doc": doc_id,
                "tools": [tool["name"] for tool in result.get("tools", [])],
                "reply": reply,
                "fact_in_reply": fact.lower() in reply.lower(),
                "fact_in_tool_result": fact.lower() in blobs.lower(),
                "supported": fact.lower() in reply.lower() and fact.lower() in blobs.lower(),
            }
        )
    return {
        "sample_size": len(rows),
        "supported": sum(row["supported"] for row in rows),
        "note": "Five hand-checked facts. Not a corpus-wide answer-accuracy score.",
        "rows": rows,
    }


def answer_support() -> dict:
    """Whether the reply contains the source fact and that fact was in the tool result."""
    import time

    from voice.agent import ask

    rows = []
    for question, fact, doc_id in SUPPORT:
        started = time.perf_counter()
        result = ask(question)
        reply = result.get("reply") or ""
        blobs = " ".join(str(tool.get("result") or "") for tool in result.get("tools", []))
        if fact is None:
            abstained = any(
                phrase in reply.lower()
                for phrase in ("do not contain", "does not contain", "don't know", "do not know", "not contain")
            )
            rows.append({
                "question": question,
                "expected_fact": None,
                "expected_doc": None,
                "tools": [tool["name"] for tool in result.get("tools", [])],
                "reply": reply,
                "supported": False,
                "abstained": abstained,
                "seconds": round(time.perf_counter() - started, 3),
                "agent_latency_ms": result.get("latency_ms"),
            })
            continue
        rows.append({
            "question": question,
            "expected_fact": fact,
            "expected_doc": doc_id,
            "tools": [tool["name"] for tool in result.get("tools", [])],
            "reply": reply,
            "fact_in_reply": fact.lower() in reply.lower(),
            "fact_in_tool_result": fact.lower() in blobs.lower(),
            "supported": fact.lower() in reply.lower() and fact.lower() in blobs.lower(),
            "seconds": round(time.perf_counter() - started, 3),
            "agent_latency_ms": result.get("latency_ms"),
        })
    factual = [row for row in rows if row["expected_fact"]]
    return {
        "factual_questions": len(factual),
        "supported": sum(row["supported"] for row in factual),
        "note": "Supported means the expected phrase is in the reply and in the retrieved tool text. This is not retrieval recall.",
        "rows": rows,
    }


def text_turns() -> dict:
    from voice.agent import ask

    questions_text = [
        "What is (2+3)*4?",
        "What is the torque limit of pump P-7?",
        "Add a task to inspect the pump and then list the tasks.",
        "Set a 5 second timer named tea.",
    ]
    rows = []
    for text in questions_text:
        result = ask(text)
        result["question"] = text
        rows.append(result)
    return {"turns": rows, "kind": "text", "not_voice": True}


def mcp_probe() -> dict:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def run() -> dict:
        params = StdioServerParameters(command=sys.executable, args=["-m", "voice.mcp_server"], env=os.environ.copy())
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                listed = await session.list_tools()
                names = sorted(tool.name for tool in listed.tools)
                good = await session.call_tool("calculate", {"expression": "6*7"})
                bad = await session.call_tool("calculate", {})
                unknown = None
                unknown_error = None
                try:
                    unknown = await session.call_tool("not_a_tool", {})
                except Exception as exc:
                    unknown_error = type(exc).__name__
                return {
                    "tools": names,
                    "calculate_6*7": good.content[0].text if good.content else "",
                    "missing_argument_is_error": bool(getattr(bad, "isError", False)) or "error" in str(bad).lower(),
                    "unknown_tool_error": unknown_error or str(unknown)[:200],
                }

    return asyncio.run(run())


def api_probe() -> dict:
    """Exercise /health and /voice. The successful voice call runs in a child process."""
    import subprocess

    from fastapi.testclient import TestClient

    from voice.api import app

    client = TestClient(app)
    health = client.get("/health")
    bad = client.post("/voice", files={"audio": ("x.bin", b"not-wav", "application/octet-stream")})
    blank = client.post("/voice", files={"audio": ("x.wav", b"", "audio/wav")})
    wav = ROOT / "data" / "captures" / "in-calculation.wav"
    try:
        import httpx

        httpx.post(
            "http://127.0.0.1:11434/api/generate",
            json={"model": "qwen2.5:7b-instruct", "keep_alive": 0},
            timeout=30.0,
        )
    except Exception:
        pass
    code = (
        "import json,sys\n"
        "from fastapi.testclient import TestClient\n"
        "from voice.api import app\n"
        "client=TestClient(app)\n"
        "raw=open(sys.argv[1],'rb').read()\n"
        "response=client.post('/voice', files={'audio': ('in.wav', raw, 'audio/wav')})\n"
        "open(sys.argv[2],'w').write(json.dumps({\n"
        " 'status': response.status_code,\n"
        " 'transcript': response.headers.get('x-transcript'),\n"
        " 'bytes': len(response.content),\n"
        " 'content_type': response.headers.get('content-type'),\n"
        " 'whisper_ms': response.headers.get('x-whisper-ms'),\n"
        " 'piper_ms': response.headers.get('x-piper-ms'),\n"
        " 'detail': None if response.status_code==200 else response.text[:300],\n"
        "}))\n"
    )
    destination = ROOT / "data" / "captures" / "api-voice.json"
    import os

    from voice.speech import cuda_library_dirs

    env = os.environ.copy()
    libraries = ":".join(cuda_library_dirs())
    if libraries:
        env["LD_LIBRARY_PATH"] = libraries + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    completed = subprocess.run(
        [sys.executable, "-c", code, str(wav), str(destination)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=1800,
        env=env,
    )
    voice_http = {"error": (completed.stderr or completed.stdout or "api voice failed")[-2000:]}
    if destination.exists() and completed.returncode == 0:
        voice_http = json.loads(destination.read_text())
    return {
        "health_status": health.status_code,
        "health": health.json(),
        "unsupported_audio_status": bad.status_code,
        "empty_audio_status": blank.status_code,
        "voice_wav": voice_http,
    }


def tank_trace() -> dict:
    """Follow the 1200-litre fact from the note to the model reply. Does not hardcode it."""
    from voice.agent import SYSTEM, ask
    from voice.rag import STOP, TOKEN, DocIndex, equipment_codes
    from voice.tools import search_docs

    note = dict(DOCS)["tank-t9"]
    question = "How many litres does tank T-9 hold?"
    paraphrase = "capacity of tank T-9"
    index = DocIndex()

    def tokens(text: str) -> list[str]:
        return [token for token in TOKEN.findall(text.lower()) if token not in STOP and len(token) > 1]

    def window(query: str) -> list[dict]:
        return [
            {"id": hit["id"], "distance": hit["distance"], "text": hit["text"]}
            for hit in index.search(query, k=2, include_codes=False)
        ]

    rows = []
    for query in (question, paraphrase):
        result = ask(query)
        rows.append(
            {
                "question": query,
                "tools": result.get("tools", []),
                "reply": result.get("reply"),
                "latency_ms": result.get("latency_ms"),
                "fact_in_tool_result": "1200" in " ".join(tool.get("result", "") for tool in result.get("tools", [])),
                "fact_in_reply": "1200" in (result.get("reply") or ""),
            }
        )
    return {
        "source_note": {"id": "tank-t9", "text": note},
        "indexed_document": note,
        "embedder": "sha256-bag-of-words; equipment codes such as T-9 are split and the single characters are dropped",
        "question_tokens": tokens(question),
        "paraphrase_tokens": tokens(paraphrase),
        "equipment_codes": {"question": equipment_codes(question), "paraphrase": equipment_codes(paraphrase)},
        "hash_top2": {"question": window(question), "paraphrase": window(paraphrase)},
        "tool_text": {"question": search_docs(question), "paraphrase": search_docs(paraphrase)},
        "system_prompt": SYSTEM,
        "turns": rows,
        "note": "The agent has no special case for this fact. search_docs adds notes that contain the equipment code after the hash hits.",
    }


def microphone_speech() -> dict:
    """Play one short sentence and record the microphone. Silence is not a pass."""
    import shutil
    import subprocess
    import time

    from voice.speech import synthesize

    folder = ROOT / "data" / "captures"
    folder.mkdir(parents=True, exist_ok=True)
    phrase = "How many litres does tank T-9 hold?"
    spoken = folder / "mic-phrase.wav"
    recorded = folder / "mic-spoken.wav"
    devices = subprocess.run(["arecord", "-l"], capture_output=True, text=True)
    playback = subprocess.run(["aplay", "-l"], capture_output=True, text=True)
    report = {
        "phrase": phrase,
        "arecord": devices.stdout,
        "aplay": playback.stdout,
        "speech_detected": False,
        "success": False,
    }
    try:
        made = synthesize(phrase, str(spoken))
    except Exception as exc:
        report["synth_error"] = str(exc)
        return report
    report["phrase_audio"] = made
    player = next((name for name in ("pw-play", "paplay", "aplay") if shutil.which(name)), None)
    if player is None:
        report["play_error"] = "no pw-play, paplay, or aplay"
        return report
    recorder = subprocess.Popen(
        ["arecord", "-D", "plughw:0,10", "-f", "S16_LE", "-r", "16000", "-c", "1", "-d", "6", str(recorded)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    time.sleep(0.4)
    played = subprocess.run([player, str(spoken)], capture_output=True, text=True, timeout=10)
    stdout, stderr = recorder.communicate(timeout=12)
    report["player"] = player
    report["play_returncode"] = played.returncode
    report["play_error"] = (played.stderr or "")[:300]
    report["record_returncode"] = recorder.returncode
    report["record_error"] = (stderr or stdout or "")[:300]
    if recorder.returncode != 0 or not recorded.exists():
        return report
    from voice.speech import _rms, inspect_wav

    info = inspect_wav(recorded)
    info["rms"] = _rms(recorded)
    info["peak_rms"] = _peak_rms(recorded)
    info["device"] = "plughw:0,10"
    report["recording"] = info
    report["speech_detected"] = info["peak_rms"] > 200 and not info["silent"]
    if not report["speech_detected"]:
        report["reason"] = "the microphone file has no speech above the RMS threshold"
        return report
    heard = _transcribe_cuda_file(str(recorded))
    report["transcription"] = heard
    if not heard.get("text"):
        report["reason"] = "Whisper returned an empty transcript"
        report["speech_detected"] = False
        return report
    from voice.agent import ask

    result = ask(heard["text"])
    reply_path = folder / "mic-spoken-reply.wav"
    audio = synthesize(result.get("reply") or "", str(reply_path))
    report["tools"] = result.get("tools", [])
    report["reply"] = result.get("reply")
    report["agent_ms"] = result.get("latency_ms")
    report["piper"] = audio
    heard_text = " ".join(heard["text"].lower().split())
    report["transcript_matches_phrase"] = heard_text.rstrip(".?") == phrase.lower().rstrip(".?")
    report["pipeline_completed"] = (
        heard.get("device") == "cuda"
        and not heard.get("fallback_error")
        and bool(result.get("tools"))
        and audio["duration_s"] > 0.2
    )
    report["success"] = report["pipeline_completed"] and report["transcript_matches_phrase"]
    if report["pipeline_completed"] and not report["transcript_matches_phrase"]:
        report["reason"] = "the microphone captured speech, but the transcript does not match the spoken phrase"
    return report


def _peak_rms(path: Path) -> float:
    import audioop

    handle = wave.open(str(path), "rb")
    try:
        width = handle.getsampwidth()
        rate = handle.getframerate()
        frames = handle.readframes(handle.getnframes())
    finally:
        handle.close()
    window = max(width, int(rate * 0.2) * width)
    step = max(width, window // 2)
    peak = 0
    for start in range(0, max(len(frames) - window, 0) + 1, step):
        peak = max(peak, audioop.rms(frames[start : start + window], width))
    return round(float(peak), 1)


def _transcribe_cuda_file(path: str) -> dict:
    import os
    import subprocess

    from voice.speech import cuda_library_dirs

    destination = ROOT / "data" / "captures" / "mic-transcript.json"
    code = (
        "import json,sys\n"
        "from voice.speech import transcribe_cuda, release_whisper\n"
        "try:\n"
        "    row=transcribe_cuda(sys.argv[1])\n"
        "except Exception as exc:\n"
        "    row={'error': str(exc)}\n"
        "release_whisper()\n"
        "open(sys.argv[2],'w').write(json.dumps(row))\n"
    )
    env = os.environ.copy()
    libraries = ":".join(cuda_library_dirs())
    if libraries:
        env["LD_LIBRARY_PATH"] = libraries + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    completed = subprocess.run(
        [sys.executable, "-c", code, path, str(destination)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=1800,
        env=env,
    )
    if destination.exists():
        return json.loads(destination.read_text())
    return {"error": (completed.stderr or completed.stdout or "whisper failed")[-2000:]}


def main() -> None:
    guard(ROOT / "results" / "runs" / "retrieval.json")
    guard(ROOT / "results" / "runs" / "eval.json")
    started = datetime.now(timezone.utc).isoformat()
    report = {
        "date": started,
        "base_commit": "4849424fd0cd0fcb392d34709b6cb378bed979fb",
        "code": "uncommitted phase 4 changes on top of that commit",
        "cwd": str(ROOT),
    }
    report["retrieval"] = retrieval_report()
    guard(ROOT / "results" / "runs" / "retrieval.json").write_text(json.dumps(scrub(report["retrieval"]), indent=2))
    try:
        report["weather"] = {"reply": weather("Berlin"), "service": "open-meteo"}
    except Exception as exc:
        report["weather"] = {"error": str(exc), "service": "open-meteo"}
    try:
        report["mcp"] = mcp_probe()
    except Exception as exc:
        report["mcp"] = {"error": str(exc)}
    try:
        report["voice"] = voice_round()
    except Exception as exc:
        release_whisper()
        report["voice"] = {"error": str(exc)}
    try:
        report["answers"] = answer_sample()
    except Exception as exc:
        report["answers"] = {"error": str(exc)}
    try:
        report["text"] = text_turns()
    except Exception as exc:
        report["text"] = {"error": str(exc)}
    try:
        report["api"] = api_probe()
    except Exception as exc:
        report["api"] = {"error": str(exc)}
    guard(ROOT / "results" / "runs" / "eval.json").write_text(json.dumps(scrub(report), indent=2))
    print(json.dumps({key: "error" in value if isinstance(value, dict) else value for key, value in report.items()}, indent=2))


if __name__ == "__main__":
    main()
