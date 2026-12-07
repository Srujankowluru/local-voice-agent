# Architecture

```mermaid
flowchart LR
  wav[WAV file] --> decode[WAV decode in process]
  decode --> whisper[faster-whisper medium]
  mic[arecord 1 to 10 s] --> wav
  text[Typed text] --> agent
  whisper --> agent[Qwen2.5 7B via Ollama]
  agent --> mcp[MCP stdio tools]
  mcp --> agent
  agent --> piper[Piper Lessac medium]
  piper --> out[Reply WAV]
```

FastAPI exposes `POST /chat`, `POST /voice`, and `GET /health`. A middleware sets `X-Request-Id`. Unhandled exceptions become HTTP 500 with that id and no traceback. Chat and voice calls share one lock so two model calls do not overlap. Whisper is released before Qwen is asked to run, because this machine has 8 GB of GPU memory.

The agent asks the MCP server for its tool list on every turn, binds those schemas to ChatOllama, and may take up to four tool rounds. Tool output is a `ToolMessage` before the next model call.

Tools that write state use `data/voice.sqlite`. Timers and messages are rows. Weather calls Open-Meteo. `search_docs` uses the hybrid ranker in `src/voice/rag.py`: lexical overlap plus `sentence-transformers/all-MiniLM-L6-v2` through fastembed on CPU. A note containing the queried equipment code stays ahead of one that does not. The SHA-256 bag-of-words index remains available for comparison and is the method behind the original recall figures in `analysis/rag_evaluation.md`.

`GET /health` is 200 only when the Piper file exists and Ollama lists a model whose name starts with `qwen2.5`. `whisper_loaded` is reported separately and is false when the model is not in memory. A running API process is not treated as a healthy model.

New measurements go to `results/runs/`. `results/live.json`, `results/retrieval.json`, and the copies under `results/baseline/` are refused by `voice.store.guard`.
