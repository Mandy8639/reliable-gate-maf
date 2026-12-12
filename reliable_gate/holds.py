# Copyright (c) 2026 Manideep Gouraram. MIT License.

"""Resume-after-approval for Reliable Gate holds, with at-most-once dispatch.

A HOLD decision pauses a call; it does not execute it. A human may
approve or decline it, and an approved hold may then be dispatched,
exactly once:

- create() records the hold (state HELD) and persists it before
  anything executes.
- approve() only flips HELD to APPROVED and persists the flip. It
  executes nothing.
- begin_execution() flips APPROVED to EXECUTING and persists that
  *before* the call is dispatched. complete_execution() flips
  EXECUTING to EXECUTED after the dispatch returns and persists the
  result.
- A crash between begin and complete leaves a reloaded store in
  EXECUTING, and begin_execution() then refuses: at-most-once in that
  window, the safe side for an irreversible call. This is the
  guarantee the framework itself does not yet provide: Agent
  Framework issue #10650 documents an approved tool call running
  again after a crash during dispatch, with the fix deferred
  (ADR 0059). The gate closes that gap at the dispatch point by
  checking this store before every dispatch of a held call.
- decline() flips HELD to DECLINED; a declined hold can never run.
- A second approve, a second dispatch, or dispatching a declined or
  already-executed hold raises HoldError and executes nothing.

The guarantee is a property of the stored state, not of in-memory
bookkeeping: the store is backed by one JSON file, written atomically
(temp file + os.replace), so a fresh HoldStore on the same file is a
crash/restart and sees the same truth. With no path, the store is
in-memory only (useful for tests and short-lived demos).

In the Agent Framework integration, approval itself travels over the
framework's native approval flow (a function_approval_request /
function_approval_response pair recorded in the AgentSession). This
store is deliberately *not* a second approval channel: it records
which native approval request each hold was bound to
(approval_request_id) and owns only the dispatch guarantee.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from collections.abc import Callable
from typing import Any

from .gate import HOLD, Decision, ToolCall

# An executor runs one approved call and returns its result dict.
Executor = Callable[[ToolCall], dict]


class HoldError(ValueError):
    """Raised when a hold transition is invalid. Nothing executes."""


def _hold_id(call: ToolCall, decision: Decision) -> str:
    canonical = json.dumps(
        {
            "tool": call.tool,
            "args": call.args,
            "env": call.env,
            "context": call.context,
            "decision": decision.decision,
            "reason_code": decision.reason_code,
        },
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


@dataclasses.dataclass
class Hold:
    """One held tool call and its lifecycle state."""

    hold_id: str
    call: ToolCall
    decision: Decision
    status: str  # HELD | APPROVED | EXECUTING | EXECUTED | DECLINED
    executions: int = 0
    result: dict | None = None
    # The id of the framework function_approval_request this hold was
    # bound to, once the middleware has emitted it. Lets the store be
    # correlated with the native approval flow across restarts.
    approval_request_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "hold_id": self.hold_id,
            "tool": self.call.tool,
            "args": self.call.args,
            "env": self.call.env,
            "context": self.call.context,
            "decision": self.decision.decision,
            "reason_code": self.decision.reason_code,
            "reason": self.decision.reason,
            "status": self.status,
            "executions": self.executions,
            "result": self.result,
            "approval_request_id": self.approval_request_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Hold":
        call = ToolCall(
            tool=data["tool"],
            args=data["args"],
            env=data["env"],
            context=data.get("context", {}),
        )
        decision = Decision(
            decision=data["decision"],
            reason_code=data["reason_code"],
            reason=data["reason"],
            tool=data["tool"],
            env=data["env"],
        )
        return cls(
            hold_id=data["hold_id"],
            call=call,
            decision=decision,
            status=data["status"],
            executions=data.get("executions", 0),
            result=data.get("result"),
            approval_request_id=data.get("approval_request_id"),
        )


class HoldStore:
    """Hold storage with optional single-file JSON persistence."""

    def __init__(self, path: str | None = None):
        self.path = path
        self._holds: dict[str, Hold] = {}
        if path and os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            for item in data.get("holds", []):
                hold = Hold.from_dict(item)
                self._holds[hold.hold_id] = hold

    def _persist(self) -> None:
        if not self.path:
            return
        tmp = self.path + ".tmp"
        directory = os.path.dirname(self.path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(
                {"holds": [h.to_dict() for h in self._holds.values()]},
                f,
                sort_keys=True,
                indent=2,
            )
        os.replace(tmp, self.path)

    def create(self, call: ToolCall, decision: Decision) -> Hold:
        """Records a new HELD hold. Only HOLD decisions can be held."""
        if decision.decision != HOLD:
            raise HoldError(
                f"Only a HOLD decision can be held; got {decision.decision}. "
                "BLOCK calls are never held, ALLOW calls run immediately."
            )
        hold_id = _hold_id(call, decision)
        if hold_id in self._holds:
            return self._holds[hold_id]
        hold = Hold(hold_id=hold_id, call=call, decision=decision, status="HELD")
        self._holds[hold_id] = hold
        self._persist()
        return hold

    def get(self, hold_id: str) -> Hold:
        try:
            return self._holds[hold_id]
        except KeyError:
            raise HoldError(f"Unknown hold id: {hold_id}") from None

    def list_holds(self) -> list[Hold]:
        return list(self._holds.values())

    def bind_approval_request(self, hold_id: str, approval_request_id: str) -> Hold:
        """Records which native approval request a hold was emitted as."""
        hold = self.get(hold_id)
        hold.approval_request_id = approval_request_id
        self._persist()
        return hold

    def find_by_approval_request_id(self, approval_request_id: str | None) -> Hold | None:
        """Returns the hold bound to a native approval request, if any."""
        if approval_request_id is None:
            return None
        for hold in self._holds.values():
            if hold.approval_request_id == approval_request_id:
                return hold
        return None

    def approve(self, hold_id: str) -> Hold:
        """Flips HELD to APPROVED. Executes nothing."""
        hold = self.get(hold_id)
        if hold.status != "HELD":
            raise HoldError(
                f"Cannot approve a hold in state {hold.status}; only HELD can be approved. Nothing executed."
            )
        hold.status = "APPROVED"
        self._persist()
        return hold

    def decline(self, hold_id: str) -> Hold:
        """Flips HELD to DECLINED. A declined hold can never execute."""
        hold = self.get(hold_id)
        if hold.status != "HELD":
            raise HoldError(
                f"Cannot decline a hold in state {hold.status}; only HELD can be declined. Nothing executed."
            )
        hold.status = "DECLINED"
        self._persist()
        return hold

    def begin_execution(self, hold_id: str) -> Hold:
        """Flips APPROVED to EXECUTING and persists, before dispatch.

        This is the at-most-once pivot: the EXECUTING state is durable
        before the call runs, so a crash during dispatch leaves a
        state that any later dispatch attempt refuses.
        """
        hold = self.get(hold_id)
        if hold.status != "APPROVED":
            raise HoldError(
                f"Cannot dispatch a hold in state {hold.status}; only APPROVED can dispatch. Nothing executed."
            )
        hold.status = "EXECUTING"
        self._persist()
        return hold

    def complete_execution(self, hold_id: str, result: dict | None = None) -> Hold:
        """Flips EXECUTING to EXECUTED after a dispatch returns."""
        hold = self.get(hold_id)
        if hold.status != "EXECUTING":
            raise HoldError(f"Cannot complete a hold in state {hold.status}; only EXECUTING can complete.")
        hold.executions += 1
        hold.result = result
        hold.status = "EXECUTED"
        self._persist()
        return hold

    def resume(self, hold_id: str, executor: Executor) -> dict:
        """Executes an APPROVED hold exactly once via the executor.

        For hosts that dispatch held calls outside an agent run (batch
        jobs, workflow steps). Inside an Agent Framework run, dispatch
        goes through the middleware instead, which uses the same
        begin/complete primitives around the framework's own dispatch,
        so both paths share one at-most-once guarantee.
        """
        self.begin_execution(hold_id)
        hold = self.get(hold_id)
        result = executor(hold.call)
        self.complete_execution(hold_id, result)
        return result
