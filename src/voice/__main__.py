"""Commands: retrieval, eval, voice, cuda, tank, mic."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

from voice.live import main as run_eval
from voice.live import microphone_speech, retrieval_report, tank_trace
from voice.speech import release_whisper, transcribe_cuda
from voice.store import ROOT, guard, scrub


def _stamp(payload: dict) -> dict:
    payload["date"] = datetime.now(timezone.utc).isoformat()
    payload["base_commit"] = "4849424fd0cd0fcb392d34709b6cb378bed979fb"
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        nargs="?",
        default="retrieval",
        choices=("retrieval", "eval", "voice", "cuda", "tank", "mic", "hybrid", "support", "pipeline"),
    )
    args = parser.parse_args()
    if args.command == "eval":
        run_eval()
        return
    if args.command == "voice":
        from voice.live import api_probe, voice_round

        destination = guard(ROOT / "results" / "runs" / "voice.json")
        payload = _stamp({"voice": voice_round(), "api": api_probe()})
        destination.write_text(json.dumps(scrub(payload), indent=2))
        turns = payload["voice"].get("turns", [])
        print(json.dumps({"turns": len(turns), "success": [row.get("success") for row in turns]}))
        return
    if args.command == "cuda":
        destination = guard(ROOT / "results" / "runs" / "cuda-check.json")
        sample = ROOT / "data" / "captures" / "in-calculation.wav"
        try:
            row = transcribe_cuda(str(sample))
            payload = _stamp({"ok": row.get("device") == "cuda" and not row.get("fallback_error"), "transcription": row})
        except Exception as exc:
            payload = _stamp({"ok": False, "error": str(exc)})
        finally:
            release_whisper()
        destination.write_text(json.dumps(scrub(payload), indent=2))
        if not payload["ok"]:
            raise SystemExit(payload.get("error") or "CUDA transcription did not run")
        print(json.dumps({"device": payload["transcription"]["device"], "text": payload["transcription"]["text"], "latency_ms": payload["transcription"]["latency_ms"]}))
        return
    if args.command == "tank":
        destination = guard(ROOT / "results" / "runs" / "tank-t9.json")
        payload = _stamp(tank_trace())
        destination.write_text(json.dumps(scrub(payload), indent=2))
        print(json.dumps([{"q": row["question"], "fact_in_tool_result": row["fact_in_tool_result"], "fact_in_reply": row["fact_in_reply"]} for row in payload["turns"]]))
        return
    if args.command == "mic":
        destination = guard(ROOT / "results" / "runs" / "mic-speech.json")
        payload = _stamp(microphone_speech())
        destination.write_text(json.dumps(scrub(payload), indent=2))
        print(json.dumps({"speech_detected": payload["speech_detected"], "success": payload["success"], "reason": payload.get("reason")}))
        return
    if args.command == "hybrid":
        import time

        from voice.corpus import questions, reviewed_questions, unanswerable_questions
        from voice.rag import dense_status, hybrid_search, retrieval_comparison

        destination = guard(ROOT / "results" / "runs" / "v2" / "retrieval-hybrid.json")
        started = time.perf_counter()
        original = retrieval_comparison(questions())
        reviewed = retrieval_comparison(reviewed_questions())
        empty = []
        for text in unanswerable_questions():
            hits = hybrid_search(text, k=3)
            empty.append({"question": text, "hybrid_hits": [hit["id"] for hit in hits], "expected_note": None})
        payload = _stamp({
            "dense_model": dense_status(),
            "original_20": {name: {key: value[key] for key in ("recall_at_1", "recall_at_3", "recall_at_5")} for name, value in original["methods"].items()},
            "reviewed_25": {name: {key: value[key] for key in ("recall_at_1", "recall_at_3", "recall_at_5")} for name, value in reviewed["methods"].items()},
            "original_rows": original["methods"],
            "reviewed_rows": reviewed["methods"],
            "unanswerable": empty,
            "seconds": round(time.perf_counter() - started, 3),
            "note": "Recall is whether the labelled note is in the top k. It is not answer accuracy. Exact equipment-code matches are placed ahead of dense neighbours.",
        })
        destination.write_text(json.dumps(scrub(payload), indent=2))
        print(json.dumps({"dense": payload["dense_model"], "original_20": payload["original_20"], "reviewed_25": payload["reviewed_25"]}))
        return
    if args.command == "support":
        from voice.live import answer_support

        destination = guard(ROOT / "results" / "runs" / "v2" / "answer-support-2.json")
        payload = _stamp(answer_support())
        destination.write_text(json.dumps(scrub(payload), indent=2))
        print(json.dumps({"factual_questions": payload["factual_questions"], "supported": payload["supported"]}))
        return
    if args.command == "pipeline":
        from voice.live import voice_round

        destination = guard(ROOT / "results" / "runs" / "v2" / "voice-pipeline.json")
        payload = _stamp(voice_round(ROOT / "data" / "captures-v2"))
        destination.write_text(json.dumps(scrub(payload), indent=2))
        turns = payload.get("turns", [])
        print(json.dumps({"turns": len(turns), "success": [row.get("success") for row in turns]}))
        return
    destination = guard(ROOT / "results" / "runs" / "retrieval-code-match.json")
    payload = retrieval_report()
    destination.write_text(json.dumps(payload, indent=2))
    print(json.dumps({key: payload[key] for key in ("queries", "recall_at_1", "recall_at_3", "recall_at_5")}))


if __name__ == "__main__":
    main()
