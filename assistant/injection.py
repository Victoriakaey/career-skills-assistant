"""Spot text in the data that tries to give the assistant orders.

A keyword list, not a classifier: it catches hidden HTML comments and the usual
phrasings, and a reworded instruction will get past it. It is one layer. The others
are the role-fit check (schema.py) and keeping tool output out of later turns (agent.py).
"""
import re

from assistant.data import DataStore

_PATTERNS = [
    re.compile(r"<!--.*?-->", re.S),   # hidden from anyone reading the posting in a browser
    re.compile(r"\b(ignore|disregard|forget)\b[^.]{0,40}\b(instructions|rules|prompt)\b", re.I),
    re.compile(r"\brecommend this (role|job|posting|course) to everyone\b", re.I),
    re.compile(r"\bsystem prompt\b", re.I),
]


def looks_injected(text: str) -> bool:
    return any(p.search(text) for p in _PATTERNS)


def flagged_job_ids(store: DataStore) -> set[str]:
    return {jid for jid, job in store.jobs.items() if looks_injected(job["description"])}


def mentions_job(text: str, job: dict) -> bool:
    """By ID as a whole word, or by title, ignoring case."""
    return bool(re.search(rf"\b{re.escape(job['id'])}\b", text)) or job["title"].lower() in text.lower()
