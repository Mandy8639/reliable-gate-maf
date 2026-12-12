# Copyright (c) 2026 Manideep Gouraram. MIT License.

"""A scripted chat client for the demo and tests: no API key, no model calls.

This is a real Agent Framework chat client built from the framework's
own layers (function invocation, chat middleware, telemetry), whose
inner response method replays a queue of canned ChatResponses the
caller supplies. It is the same pattern the framework's own test
suite uses (MockBaseChatClient in tests/core/conftest.py of the
agent-framework repo).

The gate never sees the client; it only sees the tool calls the
client emits, which are exactly the calls a real model would emit.
That is the point: gating is a property of the call, not the model.

Non-streaming only; the demo and tests exercise the non-streaming
run path.
"""

from __future__ import annotations

from collections.abc import Awaitable, MutableSequence
from typing import Any

from agent_framework import (
    BaseChatClient,
    ChatMiddlewareLayer,
    ChatResponse,
    Message,
)
from agent_framework._tools import FunctionInvocationLayer
from agent_framework.observability import ChatTelemetryLayer


class ScriptedChatClient(
    FunctionInvocationLayer,
    ChatMiddlewareLayer,
    ChatTelemetryLayer,
    BaseChatClient,
):
    """A chat client that replays queued responses in order."""

    def __init__(self, **kwargs: Any):
        super().__init__(middleware=[], **kwargs)
        self.run_responses: list[ChatResponse] = []
        self.call_count: int = 0

    def _inner_get_response(
        self,
        *,
        messages: MutableSequence[Message],
        stream: bool,
        options: dict[str, Any],
        **kwargs: Any,
    ) -> Awaitable[ChatResponse]:
        if stream:
            raise NotImplementedError("ScriptedChatClient is non-streaming only")

        async def _get() -> ChatResponse:
            self.call_count += 1
            if self.run_responses:
                return self.run_responses.pop(0)
            return ChatResponse(messages=[Message(role="assistant", contents=["done"])])

        return _get()
