# Voice evaluation

Working run: `results/runs/voice.json`, 2026-12-05T13:51:31Z. Whisper `medium`, CUDA float16. Agent model `qwen2.5:7b-instruct` through Ollama. Piper Lessac medium on CPU. Base commit `4849424`, plus uncommitted phase 4 code. Pytest does not load these models.

The input WAVs were synthesized with Piper from known sentences, then transcribed. They are audio files. They are not microphone recordings and they are not typed text. Microphone clips are listed separately and are not part of the five turns.

| Turn | Transcript | Tool result | Reply audio |
| --- | --- | --- | --- |
| conversation | "Hello, what can you help me with?" | No tool. | 9.985 s, playable. |
| calculation | "What is 2 plus 3 times 4?" | `calculate` `2 + 3 * 4` = `14`. | 3.007 s, playable. |
| retrieval | "What is the torque limit of Pump P7?" | `search_docs` returned pump-p7, `42 Nm`. | 12.562 s, playable. |
| task | "Add a task to inspect the pump." | `add_task` returned `task 5`. | 3.262 s, playable. |
| error | "Complete task 99999." | `complete_task` returned `no such task`. | 7.047 s, playable. The reply said there is no task 99999. |

All five met the recorded success rule: a non-empty transcript, playable reply audio, the expected tool when one was required, and, for the error turn, the tool failure repeated in the reply rather than a claim that the task was updated.

The spoken calculation was "(2 plus 3) times 4". Whisper dropped the parentheses, so the tool computed 14 rather than 20. The text-only question `(2+3)*4` did return 20. That difference is a transcription change, not a calculator change.

One second of digital silence transcribed to an empty string in 275.6 ms on CUDA. It was not sent to the agent.

`POST /voice` with `data/captures/in-calculation.wav` returned HTTP 200, `audio/wav`, transcript `What is 2 plus 3 times 4?`, Whisper 1929.6 ms, Piper 67.5 ms, and a 2.972 s file at `data/last-reply.wav`. Empty audio returned 400. A non-WAV body returned 415.

Earlier attempts are kept: `results/runs/eval-transcription-blocked.json` (PyAV `metadata_errors`) and `results/runs/eval-cublas-missing.json` (`libcublas.so.12` missing). Those runs did not transcribe audio.

## CUDA check

`python -m voice cuda` refuses a CPU fallback. `results/runs/cuda-check.json` recorded device `cuda`, compute type `float16`, transcript `What is 2 plus 3 times 4?`, latency 441.3 ms, and the pinned wheels `nvidia-cublas-cu12==12.9.3.13`, `nvidia-cuda-nvrtc-cu12==12.9.86`, `nvidia-cudnn-cu12==9.29.0.40`.

## Microphone

This is separate from the five WAV turns. `results/runs/mic-speech.json` played "How many litres does tank T-9 hold?" on the laptop speaker with `pw-play` and recorded 6.0 s from `plughw:0,10` (DMIC). Peak RMS was 669, so the clip contains speech. Whisper medium on CUDA transcribed it as "How many leaders does tank TN-9 hold?" in 535.1 ms. Qwen called `search_docs` with that wording. The tool result did not contain the tank note, and the reply said so. Piper wrote a 14.408 s reply. The pipeline ran. The transcript does not match the phrase, so this is not a successful spoken answer. Silence from the earlier 2-second captures remains a failed speech check.
