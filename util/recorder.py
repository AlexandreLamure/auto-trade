"""Append-only recording of cycle inputs (news, Alpaca calls, LLM calls) for later replay.

One gzipped JSONL file per stream per market day:
    <dataset_dir>/<YYYY-MM-DD ET>/<stream>.jsonl.gz
Each line: {"ts": ISO UTC, "cycle": "<kind>:<id>", ...payload}.
Recording failures are logged and never interrupt a cycle.
"""

from __future__ import annotations

import gzip
import json
import logging
from pathlib import Path
from typing import Any

from util.session import now_et
from util.time import to_iso, utcnow

logger = logging.getLogger(__name__)

_dir: Path | None = None
_cycle = ""


def configure(directory: str | None) -> None:
    """Enable recording into directory (None or empty disables it)."""
    global _dir
    _dir = Path(directory) if directory else None


def set_cycle(kind: str, cycle_id: str) -> None:
    """Tag following records with the running cycle (cycles run sequentially)."""
    global _cycle
    _cycle = f"{kind}:{cycle_id}"


def record(stream: str, payload: dict[str, Any]) -> None:
    if _dir is None:
        return
    try:
        day_dir = _dir / now_et().strftime("%Y-%m-%d")
        day_dir.mkdir(parents=True, exist_ok=True)
        line = json.dumps(
            {"ts": to_iso(utcnow()), "cycle": _cycle, **payload},
            ensure_ascii=False,
            default=str,
        )
        with gzip.open(day_dir / f"{stream}.jsonl.gz", "at", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Recorder failed for %s: %s", stream, exc)
