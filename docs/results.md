# Results

Local Whisper, Qwen2.5 7B Instruct, ten MCP tools, and Piper. Retrieval recall is whether the labelled note is in the top k. It is not answer accuracy.

## Reviewed 25 questions, recall at 1

| Ranker | Recall at 1 | Recall at 3 | Recall at 5 |
| --- | ---: | ---: | ---: |
| Hash | 0.88 | 0.96 | 0.96 |
| Lexical | 0.92 | 1.00 | 1.00 |
| Dense MiniLM | 0.96 | 1.00 | 1.00 |
| First fusion, discarded | 0.68 | 0.92 | 0.96 |
| Kept fusion | 0.96 | 1.00 | 1.00 |

The first fusion put every equipment-code mention first and scored worse than the hash index. The kept fusion matches dense search and keeps an exact code match ahead of a note that does not contain the code.

![Recall at 1, including the fusion that was discarded](figures/recall.png)

On the original 20 questions, hash recall is 0.85 / 1.00 / 1.00 and the kept fusion is 0.85 / 1.00 / 1.00. That set does not show a gain.

## Answer support

A reply is supported when the expected phrase is in the reply and in the tool text.

| Prompt | Supported |
| --- | ---: |
| Kept prompt | 20/23 |
| Stricter prompt, reverted | 17/23 |

![The stricter prompt supported fewer replies](figures/answers.png)

Two misses never called the tool. One called the tool and wrote `m³` where the note says `m3`. A question whose answer is not in the notes was answered by saying so.

No successful live microphone conversation was recorded. Timers are stored and do not fire. Messages stay in a local outbox.
