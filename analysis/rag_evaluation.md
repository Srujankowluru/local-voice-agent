# Retrieval and a small answer check

The embedder is SHA-256 bag-of-words, not a neural model. Tokens are lowercase `[a-z0-9]+`. Stopwords and one-character tokens are dropped. Each remaining token adds +1 or -1 into one of 384 buckets, then the vector is L2-normalized (`src/voice/rag.py`). The corpus is 48 notes, one document per note, with no chunking (`src/voice/corpus.py`).

## Retrieval

`results/retrieval.json` and `results/baseline/retrieval.json` are the original top-3 check: 20 of 20 labelled notes appear in the top 3. That file's `accuracy` field is this hit rate. It is not answer accuracy.

The same 20 questions scored again into `results/runs/retrieval.json` and `results/runs/eval.json`:

| Metric | Score |
| --- | --- |
| Recall@1 | 0.85 (17/20) |
| Recall@3 | 1.0 (20/20) |
| Recall@5 | 1.0 (20/20) |

No query missed the top 3. Three labelled notes were second, not first:

- `sensor-s12`, behind `alarm-vib`
- `breaker-q1`, behind `lockout`
- `duty`, behind `npsh`

`search_docs` returns two hits. A note at rank 2 is still visible to the model. A note that is only rank 3 would not be.

## Answer check

Five questions were sent to Qwen2.5 7B Instruct. A row counts as supported only when the expected fact is in the tool result and in the reply. This is not a corpus-wide factuality score.

`results/runs/eval.json` (2026-12-05T13:45:06Z) supported 4 of 5. The miss was "How many litres does tank T-9 hold?" That file is unchanged.

## Tank T-9

The source note is `tank-t9`: "Tank T-9 holds 1200 litres. The low-level switch trips at 150 litres." That string is what gets indexed. The hash embedder tokenizes on `[a-z0-9]+` and drops stopwords and one-character tokens, so `T-9` becomes `t` and `9` and both are dropped. A query such as "capacity of tank T-9" therefore keeps only `capacity` and `tank`. `capacity` is not in any note. The hash top two for that query, measured again in `results/runs/tank-t9.json`, are `gas` and `estop`. Neither contains 1200. `search_docs` used to return only those two hits. The model then said the notes did not give the capacity. The labelled question still has hash rank 1 for `tank-t9`; recall@3 was not the failure.

`search_docs` now keeps those hash hits and then appends every note that contains an equipment code from the query. For `T-9` that adds `tank-t9` and `start-seq`. The agent source does not contain `1200`. On 2026-12-05 the model called `search_docs` for both the original question (it rewrote the query to "tank T-9 capacity") and "capacity of tank T-9". Both tool results included the 1200-litre sentence, and both replies stated 1200 litres. Details, including the system prompt and the tool text, are in `results/runs/tank-t9.json`.

Hash recall on the 20 questions was measured again into `results/runs/retrieval-code-match.json` and is still recall@1 0.85, recall@3 1.0, recall@5 1.0. Code matches are appended after the hash window, so they do not change those ranks.

The voice retrieval turn is separate. Whisper heard "What is the torque limit of Pump P7?", `search_docs` returned the pump-p7 note containing `42 Nm`, and the reply included that value. It also included the second hit, the hearing-protection note.
