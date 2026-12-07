"""Result paths. Baseline files are read-only."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROTECTED = {
    (ROOT / "results" / "live.json").resolve(),
    (ROOT / "results" / "retrieval.json").resolve(),
    (ROOT / "results" / "baseline" / "live.json").resolve(),
    (ROOT / "results" / "baseline" / "retrieval.json").resolve(),
}


def scrub(value):
    """Drop this machine's home path from anything that will be saved."""
    prefix = str(ROOT) + "/"
    if isinstance(value, str):
        if value == str(ROOT):
            return "."
        return value.replace(prefix, "")
    if isinstance(value, list):
        return [scrub(item) for item in value]
    if isinstance(value, dict):
        return {key: scrub(item) for key, item in value.items()}
    return value


def guard(path: Path | str) -> Path:
    destination = Path(path)
    if not destination.is_absolute():
        destination = ROOT / destination
    destination = destination.resolve()
    if destination in PROTECTED:
        raise SystemExit(f"refusing to write protected results file {destination}")
    if destination.exists() and "results" in destination.parts:
        raise SystemExit(f"refusing to overwrite existing results file {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    return destination
