"""Thin wrapper over the NVIDIA OpenAI-compatible endpoint, with retry/backoff for rate limits."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

import openai

from . import config


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[dict] = field(default_factory=list)   # {id, name, arguments(str)}
    usage: dict = field(default_factory=dict)


class LLM:
    def __init__(self, model: str | None = None):
        self.model = model or config.NVIDIA_MODEL
        self.client = openai.OpenAI(api_key=config.NVIDIA_API_KEY, base_url=config.NVIDIA_BASE_URL,
                                    timeout=90, max_retries=0)

    def complete(self, messages: list[dict], tools: list[dict] | None = None) -> LLMResponse:
        delay = 2.0
        for attempt in range(6):
            try:
                r = self.client.chat.completions.create(
                    model=self.model, messages=messages, tools=tools or None,
                    temperature=0, max_tokens=900)
                m = r.choices[0].message
                content = re.sub(r"<think>.*?</think>", "", m.content or "", flags=re.S).strip()
                calls = [{"id": t.id, "name": t.function.name, "arguments": t.function.arguments or "{}"}
                         for t in (m.tool_calls or [])]
                u = r.usage
                return LLMResponse(content, calls, {"prompt": getattr(u, "prompt_tokens", None),
                                                    "completion": getattr(u, "completion_tokens", None)})
            except (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError,
                    openai.InternalServerError):
                if attempt == 5:
                    raise
                time.sleep(delay)
                delay = min(delay * 2, 30)
