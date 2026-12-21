"""A scripted fake model and canned responses, shared by agent and UI tests."""
import json

from assistant import prompts
from assistant.llm import LLMResponse, ToolCall


class FakeModel:
    """Replays scripted responses and records every message list it was sent."""

    def __init__(self, *responses: LLMResponse, intent: str = ""):
        self.responses = list(responses)
        self.received: list[list[dict]] = []
        self.intent = intent   # the one-word intent answer; "" = unclear, so the agent keeps the old rule

    def __call__(self, messages, tools):
        if messages and messages[0]["content"] == prompts.INTENT_PROMPT:   # not part of the script
            return text(self.intent)
        self.received.append(json.loads(json.dumps(messages)))
        return self.responses.pop(0) if self.responses else self.responses_exhausted()

    @staticmethod
    def responses_exhausted():
        raise AssertionError("the agent asked the model more times than the script allows")


def text(content: str) -> LLMResponse:
    return LLMResponse(content, [], 10, 5, "stop", 0.0)


def calls(*tool_calls: tuple[str, dict]) -> LLMResponse:
    return LLMResponse("", [ToolCall(f"c{i}", name, args, json.dumps(args))
                            for i, (name, args) in enumerate(tool_calls)], 10, 5, "tool_calls", 0.0)


GOOD = {
    "skills": [{"reason": "r", "skill_id": "python", "source_job_ids": ["J02"]},
               {"reason": "r", "skill_id": "airflow", "source_job_ids": ["J02"]},
               {"reason": "r", "skill_id": "cloud", "source_job_ids": ["J02"]}],
    "courses": [{"reason": "r", "course_id": "C03"}, {"reason": "r", "course_id": "C06"}],
    "roles": [{"reason": "r", "job_id": "J02"}],
    "message": "Here is your plan.",
}
SEARCHES = calls(("get_my_profile", {}), ("search_jobs", {"query": "data engineer"}),
                 ("search_courses", {"query": "python"}), ("search_courses", {"query": "airflow"}))
