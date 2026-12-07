# Voice pipeline audit

Date of the working audio run: 2026-12-05T13:51:31Z. Base commit `4849424fd0cd0fcb392d34709b6cb378bed979fb`, with uncommitted phase 4 changes. Machine-readable record: `results/runs/voice.json`.

## Path

Speech file → WAV decode in this process → faster-whisper medium → Qwen2.5 7B Instruct through Ollama → MCP tool, when the model requests one → reply text → Piper Lessac medium WAV.

`POST /chat` skips both speech stages. `results/live.json` is four text turns from the original commit. It is not a voice run.

## What ran

| Stage | Result |
| --- | --- |
| Whisper on real WAV files | Worked. Model `medium`, device `cuda`, compute type `float16`, no CPU fallback. |
| Agent on the transcript | Worked. Tool results are appended as tool messages before the final reply. |
| Piper reply audio | Worked. Output WAVs are non-silent, 22050 Hz, longer than 0.2 s. |
| `POST /voice` | Worked once in `results/runs/voice.json`: HTTP 200, `audio/wav`, 131116 bytes, 2.972 s, transcript header `What is 2 plus 3 times 4?`. |
| Microphone | Two 2-second captures were written. Neither contained speech. |
| Digital silence | Whisper returned an empty transcript. The agent was not called. |

Whisper and Qwen are not loaded together. Transcription runs in a child process, that process exits, and only then does the agent call Ollama. `/voice` calls `release_whisper()` before the agent.

## Decoder and CUDA

faster-whisper 1.2.1 decodes files with `av.open(..., metadata_errors="ignore")`. Installed PyAV 19.0.2 rejects that argument. The first evaluation failed there (`results/runs/eval-transcription-blocked.json`). WAV files are now read with the standard library, converted to mono 16 kHz float32, and passed to Whisper as an array. Non-WAV uploads are rejected with HTTP 415 before Whisper runs.

ctranslate2 reported one CUDA device, but `libcublas.so.12` was not on the system. The second evaluation failed with that missing library (`results/runs/eval-cublas-missing.json`). Installing `nvidia-cublas-cu12==12.9.3.13`, `nvidia-cuda-nvrtc-cu12==12.9.86`, and `nvidia-cudnn-cu12==9.29.0.40`, and putting their `lib` directories on `LD_LIBRARY_PATH` for the child process, let Whisper load on CUDA. Those packages are in the virtualenv. They are not in `pyproject.toml`. Without them, transcription is supposed to fall back to CPU int8 and record the error.

## Speech synthesis

Voice file: `data/voices/en_US-lessac-medium.onnx`, from the rhasspy/piper-voices Lessac medium release (`en_US`, 22050 Hz). The directory is gitignored. Piper is loaded with `use_cuda=False`. Empty text is rejected before the model runs. The five reply files are `data/captures/out-*.wav`.

## Microphone

`arecord -d` accepts whole seconds. A first attempt with `2.0` failed and is recorded in the blocked evaluation. The later captures used 2 seconds:

- `plughw:0,10` (DMIC Raw): 64044 bytes, 2.0 s, RMS 11, `speech_detected` false.
- `plughw:0,1` (Jack In): 64044 bytes, 2.0 s, RMS 0, silent.

Those two clips were not speech and were not sent through the agent. A later test played one sentence on the speaker and recorded the DMIC; the clip contains speech, Whisper misheard it, and it is recorded separately in `results/runs/mic-speech.json`. It is not part of the five WAV passes.
