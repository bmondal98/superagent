"""Thin wrapper over the NVIDIA OpenAI-compatible endpoint, with retry/backoff for rate limits."""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field

import openai

from . import config


class _Gate:
    """Spaces out calls so all threads together stay under the provider's requests-per-minute limit."""

    def __init__(self, rpm: int):
        self.gap = 60.0 / max(rpm, 1)
        self.next = 0.0
        self.lock = threading.Lock()

    def wait(self):
        with self.lock:
            now = time.monotonic()
            start = max(now, self.next)
            self.next = start + self.gap
        if start > now:
            time.sleep(start - now)


_gate = _Gate(config.NVIDIA_MAX_RPM)


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[dict] = field(default_factory=list)   # {id, name, arguments(str)}
    usage: dict = field(default_factory=dict)
    finish_reason: str = ""


class LLM:
    def __init__(self, model: str | None = None):
        self.model = model or config.NVIDIA_MODEL
        self.client = openai.OpenAI(api_key=config.NVIDIA_API_KEY, base_url=config.NVIDIA_BASE_URL,
                                    timeout=90, max_retries=0)

    def complete(self, messages: list[dict], tools: list[dict] | None = None) -> LLMResponse:
        resp = self._complete(messages, tools, max_tokens=1200)
        if not resp.content and not resp.tool_calls and resp.finish_reason == "length":
            # ran out of budget before answering (reasoning ate it): retry once with more room
            resp = self._complete(messages, tools, max_tokens=4000)
        return resp

    def _complete(self, messages, tools, max_tokens) -> LLMResponse:
        delay = 2.0
        extra = None if config.NVIDIA_THINKING else {"chat_template_kwargs": {"enable_thinking": False}}
        for attempt in range(8):
            try:
                _gate.wait()
                r = self.client.chat.completions.create(
                    model=self.model, messages=messages, tools=tools or None,
                    temperature=0, max_tokens=max_tokens, extra_body=extra)
                m = r.choices[0].message
                content = re.sub(r"<think>.*?</think>", "", m.content or "", flags=re.S).strip()
                calls = [{"id": t.id, "name": t.function.name, "arguments": t.function.arguments or "{}"}
                         for t in (m.tool_calls or [])]
                u = r.usage
                return LLMResponse(content, calls, {"prompt": getattr(u, "prompt_tokens", None),
                                                    "completion": getattr(u, "completion_tokens", None)},
                                   r.choices[0].finish_reason or "")
            except (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError,
                    openai.InternalServerError) as e:
                if attempt == 7:
                    raise
                retry_after = 0.0
                headers = getattr(getattr(e, "response", None), "headers", None)
                if headers is not None:
                    try:
                        retry_after = float(headers.get("retry-after", 0))
                    except (TypeError, ValueError):
                        pass
                time.sleep(max(delay, retry_after))
                delay = min(delay * 2, 60)
