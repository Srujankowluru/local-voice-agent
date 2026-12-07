# Local voice agent

**Cite these numbers.** Hybrid retrieval on the reviewed 25 questions: recall@1 0.96, recall@3 1.0, recall@5 1.0 (`results/runs/v2/retrieval-hybrid.json`). On a separate 23 questions, 20 replies contained the expected phrase and that phrase was in the tool text. Recall is not answer accuracy. The recorded microphone pass did not produce a correct spoken answer. Timers are stored and do not fire.

![The first fusion scored 0.68 and was discarded](docs/figures/recall.png)

Answer support, including the stricter prompt that scored 17/23 and was reverted, is in [docs/results.md](docs/results.md).

A local assistant: typed text or a WAV file, Qwen2.5 7B Instruct through Ollama, MCP tools, and Piper speech. The V1 index is a SHA-256 bag-of-words vector. V2 search adds a local neural embedding and keeps an exact equipment-code match ahead of notes that do not contain the code.

## Status

**Implemented and tested**

- Text turns with tool discovery. The model receives the tool result before the final reply. Original record: `results/live.json` (four text turns, not voice). Repeated in `results/runs/eval.json`.
- Ten MCP tools: arithmetic, tasks, stored timers, a local message outbox, Open-Meteo weather, and note search.
- Retrieval on 48 notes and 20 labelled questions: recall@1 0.85, recall@3 1.0, recall@5 1.0. The original 20/20 figure is recall@3, not answer accuracy.
- Audio file → Whisper medium on CUDA float16 → agent → Piper WAV. Five turns in `results/runs/voice.json`, including one tool error that stayed an error.
- `POST /voice` returned a real WAV (HTTP 200, 2.972 s). Empty audio is 400. Non-WAV is 415.
- `GET /health` is 200 only when the Piper file is present and Ollama lists Qwen. Otherwise 503.

**Implemented, and tested as separate things**

- File audio, five turns, in `results/runs/voice.json`. Those inputs were synthesized WAV files, not a microphone.
- A CUDA-only transcription check, `python -m voice cuda`, in `results/runs/cuda-check.json`. It exits with an error if Whisper is not actually on CUDA.
- One acoustic capture: the speaker played a sentence and `plughw:0,10` recorded it (`results/runs/mic-speech.json`). Peak RMS 669. Whisper changed it to "How many leaders does tank TN-9 hold?", so the spoken answer was not correct. That file is not one of the five WAV passes.

**Partial**

- Whisper changed "(2 plus 3) times 4" into "2 plus 3 times 4". The tool then returned 14. The same expression typed as `(2+3)*4` returned 20.
- A five-question answer check supported 4 of 5 in `results/runs/eval.json`. An earlier run of the same five supported 5 of 5. That is a small sample, not a factuality score.
- CUDA transcription needs the pinned extra `pip install -e '.[cuda]'` (`nvidia-cublas-cu12==12.9.3.13`, `nvidia-cuda-nvrtc-cu12==12.9.86`, `nvidia-cudnn-cu12==9.29.0.40`). The ordinary `/voice` path can still fall back to CPU and records that. `python -m voice cuda` will not.

**Not implemented**

- A timer that fires by itself. The row is stored. Nothing schedules it.
- Delivery of messages through an external provider.
- Continuous listening, or keeping recordings after the requested duration.
- Decoding uploads with PyAV. faster-whisper 1.2.1 and PyAV 19.0.2 disagree on `metadata_errors`, so only WAV is accepted and it is decoded in this process.

## Install

```bash
python3 -m venv .venv
.venv/bin/pip install -e . pytest
```

Ollama must be running at `127.0.0.1:11434` with `qwen2.5:7b-instruct`. Do not keep Whisper medium and that 7B model loaded at the same time on an 8 GB GPU.

Piper voice, not stored in git:

`https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx`

and the matching `.onnx.json`. Place both in `data/voices/`. The tested voice is Lessac medium, 22050 Hz.

For the CUDA path that was measured:

```bash
.venv/bin/pip install -e '.[cuda]'
.venv/bin/python -m voice cuda
```

## Run

```bash
.venv/bin/uvicorn voice.api:app --host 127.0.0.1 --port 8000
```

`POST /chat` takes `{"text": "..."}`. `POST /voice` takes a WAV upload and returns a WAV. Typed text remains available when no microphone is used.

## Tests and measurements

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/pytest -q
.venv/bin/python -m voice retrieval   # writes results/runs/retrieval-code-match.json
.venv/bin/python -m voice cuda        # CUDA transcription only; fails if it leaves CUDA
.venv/bin/python -m voice tank        # Tank T-9 trace, including one model reply
.venv/bin/python -m voice mic         # speaker plus microphone; silence is not a pass
```

Commands refuse to write `results/live.json`, `results/retrieval.json`, `results/baseline/`, or any results file that already exists. The five WAV turns stay in `results/runs/voice.json`. The original files stay byte-identical to the original commit:

- `live.json` sha256 `1ba185244ca6981edc8de7627b0a6b194e97448d8c1130de1f1667f815da9cf7`
- `retrieval.json` sha256 `67b2f2b7ddd0ecf2d59f5a1f46d973ee9c61314a55edd391d0dd2f362357d33c`

Pytest result after the hybrid retriever: 16 passed. Pytest does not call Whisper, Ollama, or Open-Meteo.

## V2 hybrid retrieval

`search_docs` ranks notes with a reciprocal fusion of lexical overlap and `sentence-transformers/all-MiniLM-L6-v2`, loaded through fastembed on CPU. A note that contains a queried equipment code stays ahead of a note that does not. Hash vectors are still measured and are not described as neural embeddings.

`results/runs/v2/retrieval-compare.json` is the first fusion, which put every code mention first and scored worse. `results/runs/v2/retrieval-hybrid.json` is the kept ranker.

| set | hash @1 / @3 / @5 | lexical | dense | hybrid |
| --- | --- | --- | --- | --- |
| original 20 | 0.85 / 1.0 / 1.0 | 0.90 / 1.0 / 1.0 | 0.85 / 1.0 / 1.0 | 0.85 / 1.0 / 1.0 |
| reviewed 25 | 0.88 / 0.96 / 0.96 | 0.92 / 1.0 / 1.0 | 0.96 / 1.0 / 1.0 | 0.96 / 1.0 / 1.0 |

Recall is whether the labelled note is in the top k. It is not answer accuracy.

A separate 23-question check asks whether the expected phrase is in the reply and in the tool text. The kept prompt scored 20/23 in `results/runs/v2/answer-support.json`. Two misses never called the tool, including Tank T-9. One miss called the tool and wrote `m³` where the note says `m3`, so the exact phrase check failed. A stricter prompt that demanded the tool call first scored 17/23 in `answer-support-2.json` and was reverted. The canteen-password question is not in the notes; the reply said so. Timers still do not fire, and messages stay in the local outbox.

More detail: `analysis/voice_pipeline_audit.md`, `analysis/mcp_tool_audit.md`, `analysis/rag_evaluation.md`, `analysis/voice_evaluation.md`, and `docs/architecture.md`.
