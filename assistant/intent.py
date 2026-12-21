"""Decide, before the main loop, whether a turn is a recommendation request.

The model's answer is untrusted: anything other than a clear RECOMMEND or OTHER
returns None, and the caller falls back to the old rule (searching jobs = recommending).
"""
import re
from typing import Callable

from assistant import prompts

RECOMMEND, OTHER = "recommend", "other"


def classify(chat_fn: Callable, user_message: str):
    """Returns (intent or None, the model response) so the caller can trace the call."""
    response = chat_fn([{"role": "system", "content": prompts.INTENT_PROMPT},
                        {"role": "user", "content": user_message}], [])
    return parse(response.content), response


def parse(text: str) -> str | None:
    words = re.findall(r"[A-Z]+", (text or "").upper())
    found = {w for w in words if w in ("RECOMMEND", "OTHER")}
    return {"RECOMMEND": RECOMMEND, "OTHER": OTHER}[found.pop()] if len(found) == 1 else None
