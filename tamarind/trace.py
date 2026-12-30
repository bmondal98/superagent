"""One JSON line per decision step, per conversation: what happened and what it was based on."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path


class Tracer:
    def __init__(self, session_id: str, directory: Path | None):
        self.session_id = session_id
        self.path = None
        if directory is not None:
            directory.mkdir(parents=True, exist_ok=True)
            self.path = directory / f"{session_id}.jsonl"
        self.events: list[dict] = []
        self.lock = threading.Lock()

    def emit(self, type_: str, **data):
        ev = {"ts": round(time.time(), 3), "session": self.session_id,
              "step": len(self.events) + 1, "type": type_, **data}
        with self.lock:
            self.events.append(ev)
            if self.path:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(ev, ensure_ascii=False, default=str) + "\n")


def read_trace(session_id: str, directory: Path) -> list[dict]:
    p = directory / f"{session_id}.jsonl"
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
