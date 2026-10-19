"""Deterministic stand-ins for tests, CI and offline demos (no model required)."""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Callable, Iterable
from typing import Any

from aqp.llm.router import Completion, Message


class ScriptedCompletion:
    """A ``CompletionFn`` that replays scripted replies (str or dict -> JSON) in order.

    Also records every request so tests can assert on prompts.
    A reply may be an Exception instance, which is raised (to test fallbacks).
    """

    def __init__(self, replies: Iterable[str | dict[str, Any] | Exception]) -> None:
        self.replies: deque[str | dict[str, Any] | Exception] = deque(replies)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, *, model: str, messages: list[Message], **kwargs: Any) -> Completion:
        self.calls.append({"model": model, "messages": messages, **kwargs})
        if not self.replies:
            raise RuntimeError("ScriptedCompletion exhausted")
        reply = self.replies.popleft()
        if isinstance(reply, Exception):
            raise reply
        content = reply if isinstance(reply, str) else json.dumps(reply)
        return Completion(content=content, input_tokens=10, output_tokens=10)


class FunctionCompletion:
    """A ``CompletionFn`` computing the reply from the request (rule-based offline 'model')."""

    def __init__(self, fn: Callable[[str, list[Message]], dict[str, Any] | str]) -> None:
        self.fn = fn

    def __call__(self, *, model: str, messages: list[Message], **_: Any) -> Completion:
        out = self.fn(model, messages)
        return Completion(content=out if isinstance(out, str) else json.dumps(out))
