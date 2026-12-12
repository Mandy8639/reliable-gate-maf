# Copyright (c) 2026 Manideep Gouraram. MIT License.

"""Reliable Gate middleware demo: allow, hold-then-approve, block.

    python3 demo.py        (from the project root)

Runs a real Agent through the framework's real run path with the
ReliableGateMiddleware registered, end to end in the terminal. The
chat client is a scripted stand-in (ScriptedChatClient replays canned
responses), so the demo needs no API key and makes no model calls:
the gate is deterministic and the interesting behaviour is all in the
middleware, which sees exactly the tool calls a real model would emit.

Scenarios:
  1. ALLOW: the agent calls read_database. The gate allows it and
     the tool executes.
  2. HOLD: the agent calls send_email to an external address. The
     gate holds it by emitting the framework's native
     function_approval_request; the tool does NOT execute during the
     run. The host (this script, playing the human) approves through
     the native approval response, the framework replays the call,
     the middleware checks the hold store, and the tool executes
     exactly once. A duplicate approval response is ignored by the
     framework's session binding, and a second resume through the
     middleware is refused by the store: the hold is already EXECUTED.
  3. BLOCK: the agent calls drop_table against production. The gate
     blocks it; the tool never executes, and the agent receives the
     blocked payload as the tool result.
"""

from __future__ import annotations

import asyncio
import json
from typing import Annotated

from agent_framework import Agent, AgentSession, ChatResponse, Content, Message, tool

from reliable_gate import SESSION_STATE_KEY, HoldError, ReliableGateMiddleware, ToolCall
from scripted_client import ScriptedChatClient

EXECUTIONS: list[str] = []


@tool(approval_mode="never_require")
def read_database(
    query: Annotated[str, "The read-only query to run."],
) -> str:
    """Run a read-only database query."""
    EXECUTIONS.append("read_database")
    return "rows: 3"


@tool(approval_mode="never_require")
def send_email(
    to: Annotated[str, "The recipient address."],
    subject: Annotated[str, "The subject line."],
) -> str:
    """Send an email to a recipient."""
    EXECUTIONS.append("send_email")
    return f"sent to {to}"


@tool(approval_mode="never_require")
def drop_table(
    table: Annotated[str, "The table to drop."],
) -> str:
    """Drop a database table."""
    EXECUTIONS.append("drop_table")
    return f"dropped {table}"


TOOLS = [read_database, send_email, drop_table]


def _function_call_turn(name: str, call_id: str, args: dict) -> ChatResponse:
    return ChatResponse(
        messages=[
            Message(
                role="assistant",
                contents=[Content.from_function_call(call_id=call_id, name=name, arguments=json.dumps(args))],
            )
        ]
    )


def _text_turn(text: str) -> ChatResponse:
    return ChatResponse(messages=[Message(role="assistant", contents=[text])])


def _print_function_results(response) -> None:
    for message in response.messages:
        for content in message.contents:
            if content.type == "function_result":
                items = [item.text for item in (content.items or []) if item.text]
                print(f"tool result seen by agent: {items or content.result}")


async def main() -> None:
    client = ScriptedChatClient()
    gate = ReliableGateMiddleware(env="production")
    agent = Agent(
        client=client,
        name="gate_demo_agent",
        instructions="You are an operations assistant.",
        tools=TOOLS,
        middleware=[gate],
    )
    session = AgentSession(session_id="reliable-gate-demo")
    # The gate reads its environment from session state under the
    # "reliable_gate" key; per-call metadata can override it.
    session.state[SESSION_STATE_KEY] = {"env": "production", "context": {}}

    # -- Scenario 1: ALLOW -------------------------------------------
    print("=== 1. ALLOW: a safe read ===")
    print("model emits: read_database({'query': 'select count(*) from orders'})")
    client.run_responses = [
        _function_call_turn("read_database", "call_1", {"query": "select count(*) from orders"}),
        _text_turn("read done"),
    ]
    result = await agent.run("run the read", session=session)
    decision = gate.decision_log[-1]
    print(f"gate decision: {decision.decision} ({decision.reason_code}) - {decision.reason}")
    _print_function_results(result)
    print(f"tool executions so far: {EXECUTIONS}")

    # -- Scenario 2: HOLD, approve natively, resume exactly once -----
    print("\n=== 2. HOLD: an irreversible send ===")
    print("model emits: send_email({'to': 'customer@external.example', 'subject': 'your receipt'})")
    client.run_responses = [
        _function_call_turn(
            "send_email",
            "call_2",
            {"to": "customer@external.example", "subject": "your receipt"},
        )
    ]
    before = len(EXECUTIONS)
    result = await agent.run("send the receipt", session=session)
    decision = gate.decision_log[-1]
    print(f"gate decision: {decision.decision} ({decision.reason_code}) - {decision.reason}")
    print(f"tool executions during the run: {len(EXECUTIONS) - before} (send_email has not run)")
    requests = result.user_input_requests
    assert len(requests) == 1, f"expected one approval request, got {len(requests)}"
    request = requests[0]
    hold = gate.holds.list_holds()[-1]
    print(f"approval requested natively: id={request.id}, hold_id={hold.hold_id}, hold status={hold.status}")

    print("human decision: APPROVE (native approval response, same session)")
    client.run_responses = [_text_turn("send done")]
    result = await agent.run(
        Message("user", [request.to_function_approval_response(approved=True)]),
        session=session,
    )
    print(f"resumed once: hold status={gate.holds.get(hold.hold_id).status}; executions now {EXECUTIONS}")

    print("duplicate approval response re-sent (the framework issue #10650 shape):")
    client.run_responses = [_text_turn("duplicate handled")]
    await agent.run(
        Message("user", [request.to_function_approval_response(approved=True)]),
        session=session,
    )
    print(f"executions after duplicate: {EXECUTIONS}")

    def execute_held(call: ToolCall) -> dict:
        # In a real application this runs the tool with the held args.
        EXECUTIONS.append(call.tool)
        return {"status": "executed", "tool": call.tool}

    try:
        gate.resume_approved(hold.hold_id, execute_held)
        print("ERROR: second resume was not refused")
    except HoldError as e:
        print(f"second resume refused as designed: {e}")

    # -- Scenario 3: BLOCK --------------------------------------------
    print("\n=== 3. BLOCK: a destructive production call ===")
    print("model emits: drop_table({'table': 'users'})")
    client.run_responses = [
        _function_call_turn("drop_table", "call_3", {"table": "users"}),
        _text_turn("block done"),
    ]
    result = await agent.run("drop the table", session=session)
    decision = gate.decision_log[-1]
    print(f"gate decision: {decision.decision} ({decision.reason_code}) - {decision.reason}")
    _print_function_results(result)
    print(f"tool executions so far: {EXECUTIONS}")

    print("\n=== summary ===")
    print(f"total tool executions: {EXECUTIONS}")
    print("decisions:", [f"{d.tool}={d.decision}" for d in gate.decision_log])


if __name__ == "__main__":
    asyncio.run(main())
