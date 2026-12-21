"""The only module that talks to the model.

Uses the OpenAI-compatible chat API, which Ollama (default), OpenAI and many other
providers serve. Switching provider = changing LLM_BASE_URL / LLM_MODEL / LLM_API_KEY.
"""
import json
import time
from dataclasses import dataclass

from openai import OpenAI

from assistant import config


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict | None   # None when the model produced arguments that are not valid JSON
    raw_arguments: str


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[ToolCall]
    tokens_in: int
    tokens_out: int
    finish_reason: str
    seconds: float


_client = OpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY)


def chat(messages: list[dict], tools: list[dict]) -> LLMResponse:
    started = time.time()
    response = _client.chat.completions.create(
        model=config.LLM_MODEL,
        messages=messages,
        **({"tools": tools} if tools else {}),   # some servers reject an empty tool list
        temperature=config.LLM_TEMPERATURE,
    )
    choice = response.choices[0]
    usage = response.usage
    return LLMResponse(
        content=choice.message.content or "",
        tool_calls=[_parse(tc) for tc in (choice.message.tool_calls or [])],
        tokens_in=usage.prompt_tokens if usage else 0,
        tokens_out=usage.completion_tokens if usage else 0,
        finish_reason=choice.finish_reason or "",
        seconds=time.time() - started,
    )


def _parse(tool_call) -> ToolCall:
    raw = tool_call.function.arguments or "{}"
    try:
        args = json.loads(raw)
        args = args if isinstance(args, dict) else None
    except json.JSONDecodeError:
        args = None
    return ToolCall(id=tool_call.id, name=tool_call.function.name, arguments=args, raw_arguments=raw)
