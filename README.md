# Local voice agent

![Tests](https://github.com/Srujankowluru/local-voice-agent/actions/workflows/tests.yml/badge.svg)

<p align="center">
  <strong>A local voice assistant with an MCP tool layer and hybrid retrieval</strong><br/>
  <em>FastAPI · Ollama · Whisper · Piper · Chroma · MCP</em>
</p>

![Retrieval comparison](docs/figures/recall.png)

## Interview snapshot

| Measurement | Result |
| --- | ---: |
| Reviewed retrieval questions | 25 |
| Hybrid recall@1 | **0.96** |
| Hybrid recall@3 | **1.00** |
| Hybrid recall@5 | **1.00** |
| Separate answer-support check | 20/23 |
| File-based voice turns | 5 |
| Live microphone capture | 1 recorded pass; spoken answer was incorrect |

Recall measures whether the labelled note appears in the top-k retrieved notes. It is **not** answer accuracy. The 20/23 answer-support check is a separate small test: the expected phrase appeared in both the reply and tool output.

## System flow

```mermaid
flowchart TD
  A[Typed text or WAV upload] --> B[FastAPI]
  B --> C[Whisper transcription for audio]
  C --> D[Qwen2.5 7B through Ollama]
  D --> E{Tool required?}
  E -->|Yes| F[MCP tool discovery and call]
  F --> G[Tool result returned to model]
  G --> H[Final response]
  E -->|No| H
  H --> I[Piper text-to-speech for audio response]
  H --> J[Text response]
```

The assistant has ten MCP tools for arithmetic, tasks, stored timers, a local message outbox, weather and note search. The timer is stored but does not fire automatically; messages are not delivered through an external provider.

## Retrieval comparison

| Dataset | Method | Recall@1 | Recall@3 | Recall@5 |
| --- | --- | ---: | ---: | ---: |
| Original 20 | Hash baseline | 0.85 | 1.00 | 1.00 |
| Original 20 | Hybrid | 0.85 | 1.00 | 1.00 |
| Reviewed 25 | Hash baseline | 0.88 | 0.96 | 0.96 |
| Reviewed 25 | Lexical | 0.92 | 1.00 | 1.00 |
| Reviewed 25 | Dense | 0.96 | 1.00 | 1.00 |
| Reviewed 25 | **Hybrid** | **0.96** | **1.00** | **1.00** |

Hybrid retrieval combines lexical and dense ranks with reciprocal-rank fusion, while exact equipment-code matches receive priority. Dense retrieval uses `sentence-transformers/all-MiniLM-L6-v2` through fastembed on CPU.

## Install

Base install (lexical/hash fallback remains available):

```bash
python3 -m venv .venv
.venv/bin/pip install -e . pytest
```

Install the optional dense-retrieval dependency to reproduce the full hybrid retrieval path:

```bash
.venv/bin/pip install -e '.[rag]'
```

For the measured CUDA transcription path:

```bash
.venv/bin/pip install -e '.[cuda]'
.venv/bin/python -m voice cuda
```

Ollama must be running at `127.0.0.1:11434` with `qwen2.5:7b-instruct`. Piper voice files are not stored in git; download the Lessac medium `.onnx` and matching `.onnx.json` files into `data/voices/`. Do not keep Whisper medium and the 7B model loaded together on an 8 GB GPU.

## Run and test

```bash
.venv/bin/uvicorn voice.api:app --host 127.0.0.1 --port 8000
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/pytest -q
```

- `POST /chat` accepts `{"text": "..."}`.
- `POST /voice` accepts a WAV upload and returns a WAV.
- `GET /health` checks the Piper voice file and Ollama model availability.

Pytest uses scripted fixtures and does not call Ollama, Whisper, or Open-Meteo.

## What the evaluation does and does not show

- The recorded five-turn voice test used synthesized WAV files, not a microphone.
- One acoustic capture was recorded from a speaker and microphone. Whisper transcribed “Tank T-9” incorrectly, so the spoken answer was not correct.
- In the separate 23-question answer-support check, two misses never called the tool, including the Tank T-9 question. This is a **tool-selection failure**, not evidence that the retrieval index cannot find T-9: the direct retrieval test returns the T-9 note.
- A stricter prompt that required a tool call first scored 17/23 and was reverted; the kept prompt scored 20/23.
- The timer stores a row but has no scheduler. Messages remain in a local outbox.

See [the detailed results](docs/results.md), [architecture](docs/architecture.md), [RAG evaluation](analysis/rag_evaluation.md), and [voice evaluation](analysis/voice_evaluation.md).
