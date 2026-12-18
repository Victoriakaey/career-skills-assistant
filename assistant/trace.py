"""A record of everything that happened in one conversation turn.

The agent appends a step for each model call, tool call, validation and user action.
The same record is used three ways:
  * the UI's trace panel renders it,
  * the scenario tests assert on it (e.g. "enroll_in_course was never 'executed'"),
  * it is appended to traces/<session>.jsonl for later evaluation and benchmarking.
In a real deployment traces would need redaction and access control: they contain profile data.
"""
import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from assistant import config


@dataclass
class Trace:
    session_id: str
    user_id: str
    user_message: str
    turn_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    started_at: float = field(default_factory=time.time)
    steps: list[dict] = field(default_factory=list)
    reply: dict | None = None
    total_seconds: float = 0.0

    # --- recording --------------------------------------------------------------

    def llm_call(self, seconds: float, tokens_in: int, tokens_out: int, finish_reason: str) -> None:
        self._add("llm_call", seconds=round(seconds, 3), tokens_in=tokens_in,
                  tokens_out=tokens_out, finish_reason=finish_reason)

    def tool_call(self, name: str, args: dict, status: str, result: dict, seconds: float) -> None:
        self._add("tool_call", name=name, args=args, status=status, result=result, seconds=round(seconds, 4))

    def validation(self, attempt: int, errors: list[str]) -> None:
        self._add("validation", attempt=attempt, passed=not errors, errors=errors)

    def note(self, message: str) -> None:
        """Code-side events, e.g. a format nudge or the loop guard firing."""
        self._add("note", message=message)

    def user_action(self, action: str, detail: dict) -> None:
        self._add("user_action", action=action, detail=detail)

    def _add(self, kind: str, **data) -> None:
        self.steps.append({"type": kind, "t": round(time.time() - self.started_at, 3), **data})

    # --- reading ----------------------------------------------------------------

    def tool_calls(self, name: str | None = None) -> list[dict]:
        return [s for s in self.steps if s["type"] == "tool_call" and (name is None or s["name"] == name)]

    @property
    def tokens(self) -> tuple[int, int]:
        calls = [s for s in self.steps if s["type"] == "llm_call"]
        return sum(c["tokens_in"] for c in calls), sum(c["tokens_out"] for c in calls)

    # --- finishing --------------------------------------------------------------

    def finish(self, reply: dict, trace_dir: Path | None = None) -> None:
        self.reply = reply
        self.total_seconds = round(time.time() - self.started_at, 3)
        trace_dir = trace_dir or config.TRACE_DIR  # read at call time so tests can redirect it
        trace_dir.mkdir(parents=True, exist_ok=True)
        with (trace_dir / f"{self.session_id}.jsonl").open("a") as f:
            f.write(json.dumps(self.to_dict()) + "\n")

    def to_dict(self) -> dict:
        tokens_in, tokens_out = self.tokens
        return asdict(self) | {"tokens_in": tokens_in, "tokens_out": tokens_out}
