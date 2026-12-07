import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from voice import api
from voice.corpus import DOCS, questions
from voice.rag import DocIndex
from voice.tools import add_task, calculate, complete_task, list_tasks, search_docs, send_message, set_timer


@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    monkeypatch.setenv("VOICE_DB", str(tmp_path / "voice.sqlite"))
    # Reload the path captured at import.
    import voice.tools as tools

    tools._DB = Path(os.environ["VOICE_DB"])
    tools._INDEX = None


def test_calculator_allows_arithmetic_only():
    assert calculate("(2+3)*4") == "20"
    with pytest.raises(ValueError):
        calculate("__import__('os').system('id')")


def test_tasks_timers_and_messages():
    assert "task 1" in add_task("inspect pump")
    assert "inspect pump" in list_tasks()
    assert complete_task(1) == "updated"
    assert complete_task(99) == "no such task"
    started = __import__("time").perf_counter()
    assert "timer" in set_timer("tea", 30)
    assert __import__("time").perf_counter() - started < 1
    assert "queued" in send_message("shift lead", "pump is back")


def test_hybrid_keeps_the_equipment_code_in_front():
    from voice.rag import hybrid_search, lexical_search

    hits = hybrid_search("How many litres does tank T-9 hold?", k=3)
    assert hits[0]["id"] == "tank-t9"
    assert hits[0]["match"] == "equipment-code"
    lexical = lexical_search("How many litres does tank T-9 hold?", k=3)
    assert lexical[0]["id"] == "tank-t9"
    compact = hybrid_search("torque limit of pump P7", k=3)
    assert compact[0]["id"] == "pump-p7"


def test_search_returns_the_note():
    hits = DocIndex().search("torque limit of pump P-7", k=3)
    assert hits[0]["id"] == "pump-p7"
    assert "42 Nm" in search_docs("torque limit of pump P-7")


def test_retrieval_set():
    index = DocIndex()
    missed = [doc_id for text, doc_id in questions() if doc_id not in {hit["id"] for hit in index.search(text, k=3)}]
    assert not missed


def test_chat_endpoint(monkeypatch):
    def fake(text: str) -> dict:
        return {"reply": f"echo {text}", "tools": [], "citations": [], "latency_ms": 1}

    monkeypatch.setattr(api, "runner", fake)
    client = TestClient(api.app)
    response = client.post("/chat", json={"text": "hello"})
    assert response.status_code == 200
    assert response.json()["reply"] == "echo hello"
    assert "latency_ms" in response.json()


def test_chat_error(monkeypatch):
    def boom(text: str) -> dict:
        raise RuntimeError("model down")

    monkeypatch.setattr(api, "runner", boom)
    client = TestClient(api.app)
    response = client.post("/chat", json={"text": "hello"})
    assert response.status_code == 500


def test_wav_rejection_and_result_guard(tmp_path: Path):
    import hashlib
    import wave

    from voice.speech import SpeechError, inspect_wav
    from voice.store import guard

    good = tmp_path / "ok.wav"
    with wave.open(str(good), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x01\x00" * 1600)
    info = inspect_wav(good)
    assert info["duration_s"] == 0.1
    assert info["silent"] is False
    silent = tmp_path / "silent.wav"
    with wave.open(str(silent), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x00" * 1600)
    assert inspect_wav(silent)["silent"] is True
    empty = tmp_path / "empty.wav"
    with wave.open(str(empty), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"")
    with pytest.raises(SpeechError, match="empty"):
        inspect_wav(empty)
    junk = tmp_path / "nope.wav"
    junk.write_bytes(b"not a wav")
    with pytest.raises(SpeechError, match="unsupported"):
        inspect_wav(junk)
    with pytest.raises(SystemExit):
        guard(Path("results/live.json"))
    with pytest.raises(SystemExit):
        guard(Path("results/baseline/retrieval.json"))
    digest = hashlib.sha256((Path(__file__).resolve().parents[1] / "results/baseline/retrieval.json").read_bytes()).hexdigest()
    assert digest == "67b2f2b7ddd0ecf2d59f5a1f46d973ee9c61314a55edd391d0dd2f362357d33c"


def test_wav_decoder_resamples_to_whisper_rate(tmp_path: Path):
    import wave

    import numpy as np

    from voice.speech import load_wav_mono_16k

    source = tmp_path / "high.wav"
    with wave.open(str(source), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(22050)
        handle.writeframes(b"\x10\x00" * 22050)
    samples = load_wav_mono_16k(source)
    assert samples.dtype == np.float32
    assert abs(len(samples) - 16000) < 50


def test_tank_t9_capacity_is_retrieved_without_hardcoding():
    root = Path(__file__).resolve().parents[1]
    note = dict(DOCS)["tank-t9"]
    assert "1200" in note
    for query in (
        "How many litres does tank T-9 hold?",
        "capacity of tank T-9",
        "volume of tank T-9",
    ):
        found = search_docs(query)
        assert "[tank-t9]" in found
        assert "1200" in found
    assert "1200" not in (root / "src" / "voice" / "agent.py").read_text()
    assert "1200" not in (root / "src" / "voice" / "tools.py").read_text()


def test_cuda_pins_match_the_optional_extra():
    import tomllib

    from voice.speech import CUDA_PINS

    project = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())
    assert project["project"]["optional-dependencies"]["cuda"] == [
        f"{name}=={version}" for name, version in CUDA_PINS
    ]


def test_existing_runs_are_not_overwritten():
    from voice.store import guard

    with pytest.raises(SystemExit):
        guard(Path("results/runs/voice.json"))
    with pytest.raises(SystemExit):
        guard(Path("results/runs/eval.json"))
    with pytest.raises(SystemExit):
        guard(Path("results/live.json"))


def test_retrieval_ranks_are_not_answer_accuracy():
    from voice.live import retrieval_report

    report = retrieval_report()
    assert report["corpus_documents"] == 48
    assert report["queries"] == 20
    assert report["recall_at_3"] == 1.0
    assert report["recall_at_1"] <= report["recall_at_3"] <= report["recall_at_5"]
    assert "not answer accuracy" in report["metric"]


def test_health_and_voice_validation(monkeypatch):
    monkeypatch.setattr(api, "VOICE_PATH", Path("/tmp/voice-phase4-missing.onnx"))
    client = TestClient(api.app)
    health = client.get("/health")
    assert health.status_code == 503
    assert health.json()["api"] == "up"
    assert health.json()["piper_voice_file"] is False
    assert health.json()["ready_for_voice"] is False
    assert "X-Request-Id" in health.headers
    missing = client.post("/chat", json={})
    assert missing.status_code == 422
    empty = client.post("/chat", json={"text": ""})
    assert empty.status_code == 422
    called = {"n": 0}

    def fake_transcribe(path: str) -> dict:
        called["n"] += 1
        return {"text": "hello", "latency_ms": 1}

    monkeypatch.setattr(api, "transcribe", fake_transcribe)
    rejected = client.post("/voice", files={"audio": ("x.bin", b"not-wav", "application/octet-stream")})
    assert rejected.status_code == 415
    assert called["n"] == 0
    blank = client.post("/voice", files={"audio": ("x.wav", b"", "audio/wav")})
    assert blank.status_code == 400


def test_model_calls_do_not_overlap(monkeypatch):
    import threading
    import time

    state = {"inside": 0, "max": 0}

    def fake_ask(text: str, model: str = "qwen2.5:7b-instruct") -> dict:
        state["inside"] += 1
        state["max"] = max(state["max"], state["inside"])
        time.sleep(0.05)
        state["inside"] -= 1
        return {"reply": text, "tools": [], "citations": [], "latency_ms": 1}

    monkeypatch.setattr(api, "ask", fake_ask)
    threads = [threading.Thread(target=api.runner, args=("hello",)) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert state["max"] == 1


def test_mcp_discovers_and_runs_the_calculator():
    import asyncio
    import sys

    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def run():
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "voice.mcp_server"],
            env=os.environ.copy(),
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                listed = await session.list_tools()
                names = {tool.name for tool in listed.tools}
                assert {
                    "calculate",
                    "search_docs",
                    "weather",
                    "set_timer",
                    "list_timers",
                    "add_task",
                    "list_tasks",
                    "complete_task",
                    "send_message",
                    "list_messages",
                } <= names
                result = await session.call_tool("calculate", {"expression": "6*7"})
                assert "42" in result.content[0].text
                missing = await session.call_tool("calculate", {})
                assert missing.isError
                unknown = await session.call_tool("not_a_tool", {})
                assert unknown.isError

    asyncio.run(run())
