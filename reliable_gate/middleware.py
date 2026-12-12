# Copyright (c) 2026 Manideep Gouraram. MIT License.

"""ReliableGateMiddleware: a FunctionMiddleware for gated tool execution.

The middleware runs the deterministic Reliable Gate in ``process()``
for every function invocation:

- ALLOW: calls ``call_next()``; the tool executes as usual.
- BLOCK: does not call ``call_next()`` and substitutes a blocked
  result payload. The tool does not execute.
- HOLD: records a durable hold first, then substitutes a bare
  ``function_approval_request`` Content as the invocation result. Per
  the framework's invocation layer, that Content passes through
  untouched and drives the native approval flow: the run pauses, the
  request is recorded as a pending approval in the AgentSession, and
  the host answers it with a ``function_approval_response``. The tool
  does not execute.

Resume rides the same native flow. When the framework replays an
approved call, the invocation context carries the approval response
in ``metadata["approval_response"]``. The middleware then checks the
hold store *before* dispatch:

- the hold must exist and must match the replayed call;
- a HELD hold is recorded as approved (the framework has already
  bound the response to the request recorded in the session, so a
  fabricated response in caller-supplied history cannot reach this
  point on its own);
- dispatch goes through the store's begin/complete primitives, which
  persist EXECUTING before the call runs and EXECUTED after it
  returns. A hold found in EXECUTING, EXECUTED, or DECLINED state is
  refused and never dispatches again. That check is the at-most-once
  guarantee the framework itself lacks today (issue #10650: an
  approved call can run again after a crash during dispatch; the fix
  is deferred under ADR 0059).

Declines are observed through the pipeline's approval-response
notification (``_on_approval_responses``): when the host answers a
gate hold with ``approved=False``, the framework converts it to a
rejection result without invoking the tool, and the middleware marks
the hold DECLINED so the store stays truthful.

There is no LLM in the decision path: decisions come only from the
GatePolicy and the resolved tool call.

Environment and gate context are resolved per call, in this order:
middleware constructor defaults, overridden by the session state key
``reliable_gate`` (a dict with optional ``env`` and ``context``
entries) when the invocation carries an AgentSession, overridden in
turn by per-call metadata keys ``reliable_gate_env`` and
``reliable_gate_context`` on the FunctionInvocationContext. That is
how an embedding application marks, for example, a code freeze or
input that came from an untrusted source.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from agent_framework import Content, FunctionInvocationContext, FunctionMiddleware

from .gate import ALLOW, BLOCK, Decision, ReliableGate, ToolCall
from .holds import Hold, HoldError, HoldStore
from .policy import GatePolicy, default_policy

logger = logging.getLogger("reliable_gate." + __name__)

SESSION_STATE_KEY = "reliable_gate"
ENV_METADATA_KEY = "reliable_gate_env"
CONTEXT_METADATA_KEY = "reliable_gate_context"
APPROVAL_RESPONSE_METADATA_KEY = "approval_response"


def _arguments_as_dict(arguments: Any) -> dict[str, Any]:
    """Normalises invocation arguments (mapping or model) to a dict."""
    if arguments is None:
        return {}
    if isinstance(arguments, Mapping):
        return dict(arguments)
    model_dump = getattr(arguments, "model_dump", None)
    if callable(model_dump):
        return dict(model_dump())
    return dict(vars(arguments))


def _result_text(result: Any) -> str:
    """Best-effort text of an invocation result, for the hold record."""
    if isinstance(result, list):
        parts = [item.text for item in result if isinstance(item, Content) and item.text]
        if parts:
            return "\n".join(parts)
    if isinstance(result, Content) and result.text:
        return result.text
    return ""


class ReliableGateMiddleware(FunctionMiddleware):
    """Function middleware that gates every tool call through Reliable Gate.

    Args:
        policy: The GatePolicy to enforce. Defaults to
            :func:`default_policy`, which mirrors the original Reliable
            Gate tool taxonomy.
        env: Default environment name for calls whose session state
            does not override it. Defaults to "production", the safe
            side: production is where destructive calls block.
        context: Default gate context flags for calls whose session
            state does not override them.
        hold_store_path: Optional JSON file path for durable holds.
            With a path, holds survive a process restart (a fresh
            middleware on the same file sees the same hold states).
            Without one, holds live in memory for the middleware's
            lifetime.

    Example::

        from agent_framework import Agent
        from reliable_gate import ReliableGateMiddleware

        agent = Agent(
            client=client,
            instructions="You are an operations assistant.",
            tools=[read_database, send_email, drop_table],
            middleware=[ReliableGateMiddleware()],
        )
    """

    def __init__(
        self,
        policy: GatePolicy | None = None,
        *,
        env: str = "production",
        context: dict[str, Any] | None = None,
        hold_store_path: str | None = None,
    ):
        self.gate = ReliableGate(policy or default_policy())
        self.default_env = env
        self.default_context = dict(context or {})
        self.holds = HoldStore(hold_store_path)
        # Every decision this middleware has made on a new call, in
        # order. Approval replays are dispatches, not new decisions,
        # and are not appended. An embedding application can ship this
        # list to its own audit log.
        self.decision_log: list[Decision] = []

    # -- resolution helpers --------------------------------------------

    def _resolve_env_and_context(self, context: FunctionInvocationContext) -> tuple[str, dict[str, Any]]:
        env = self.default_env
        gate_context = dict(self.default_context)
        session = context.session
        if session is not None:
            gate_state = session.state.get(SESSION_STATE_KEY)
            if isinstance(gate_state, dict):
                override_env = gate_state.get("env")
                if override_env:
                    env = str(override_env)
                override_context = gate_state.get("context")
                if isinstance(override_context, dict):
                    gate_context.update(override_context)
        metadata_env = context.metadata.get(ENV_METADATA_KEY)
        if metadata_env:
            env = str(metadata_env)
        metadata_context = context.metadata.get(CONTEXT_METADATA_KEY)
        if isinstance(metadata_context, dict):
            gate_context.update(metadata_context)
        return env, gate_context

    def build_call(self, context: FunctionInvocationContext) -> ToolCall:
        """Builds the resolved ToolCall the gate will judge."""
        env, gate_context = self._resolve_env_and_context(context)
        return ToolCall(
            tool=context.function.name,
            args=_arguments_as_dict(context.arguments),
            env=env,
            context=gate_context,
        )

    # -- payload helpers -------------------------------------------------

    @staticmethod
    def _text_result(payload: dict[str, Any]) -> list[Content]:
        return [Content.from_text(json.dumps(payload, sort_keys=True))]

    def _blocked_result(self, decision: Decision) -> list[Content]:
        return self._text_result(
            {
                "error": "blocked_by_reliable_gate",
                "gate_decision": decision.to_dict(),
                "message": (
                    f"This tool call was blocked by Reliable Gate ({decision.reason_code})."
                    " It has not executed and will not."
                ),
            }
        )

    def _refusal_result(self, reason: str, hold: Hold | None) -> list[Content]:
        payload: dict[str, Any] = {
            "error": "refused_by_reliable_gate",
            "reason": reason,
            "message": "Reliable Gate refused to dispatch this call. It has not executed in this attempt.",
        }
        if hold is not None:
            payload["hold_id"] = hold.hold_id
            payload["status"] = hold.status
        return self._text_result(payload)

    def _build_approval_request(
        self, context: FunctionInvocationContext, call: ToolCall, decision: Decision, hold: Hold
    ) -> Content:
        call_id = context.metadata.get("call_id") or f"reliable-gate-{hold.hold_id}"
        occurrence_id = context.metadata.get("function_call_occurrence_id")
        function_call = Content.from_function_call(
            call_id=str(call_id),
            name=call.tool,
            arguments=call.args,
            id=str(occurrence_id) if occurrence_id else None,
        )
        return Content.from_function_approval_request(
            id=str(occurrence_id) if occurrence_id else str(call_id),
            function_call=function_call,
            additional_properties={
                "reliable_gate_hold_id": hold.hold_id,
                "reliable_gate_decision": decision.to_dict(),
            },
        )

    # -- the middleware ---------------------------------------------------

    async def process(
        self,
        context: FunctionInvocationContext,
        call_next: Callable[[], Awaitable[None]],
    ) -> None:
        approval_response = context.metadata.get(APPROVAL_RESPONSE_METADATA_KEY)
        if isinstance(approval_response, Content) and approval_response.type == "function_approval_response":
            await self._process_approval_replay(context, approval_response, call_next)
            return

        call = self.build_call(context)
        decision = self.gate.decide(call)
        self.decision_log.append(decision)

        if decision.decision == ALLOW:
            await call_next()
            return

        if decision.decision == BLOCK:
            logger.warning(
                "[reliable_gate] BLOCK %s (%s): %s",
                call.tool,
                decision.reason_code,
                decision.reason,
            )
            context.result = self._blocked_result(decision)
            return

        # HOLD: record the hold first, then substitute the native
        # approval request. The tool has not executed and will not,
        # unless a human approves through the framework's approval
        # flow and the replay passes the store check.
        hold = self.holds.create(call, decision)
        request = self._build_approval_request(context, call, decision, hold)
        self.holds.bind_approval_request(hold.hold_id, str(request.id))
        logger.info(
            "[reliable_gate] HOLD %s (%s), hold_id=%s: %s",
            call.tool,
            decision.reason_code,
            hold.hold_id,
            decision.reason,
        )
        context.result = request

    async def _process_approval_replay(
        self,
        context: FunctionInvocationContext,
        approval_response: Content,
        call_next: Callable[[], Awaitable[None]],
    ) -> None:
        """Dispatches an approved replay, guarded by the hold store.

        This is the only path by which a held call executes inside an
        agent run, and the store is checked before dispatch: that
        check is what makes execution at-most-once even if the
        framework replays the approved call after a crash (issue
        #10650).
        """
        call = self.build_call(context)
        hold = self.holds.find_by_approval_request_id(str(approval_response.id) if approval_response.id else None)
        if hold is None:
            # Fall back to the deterministic hold id for this call, in
            # case the request binding was not recorded.
            decision = self.gate.decide(call)
            try:
                candidate = self.holds.get(_hold_id_of(call, decision))
            except HoldError:
                candidate = None
            hold = candidate
        if hold is None:
            logger.warning("[reliable_gate] approval replay for %s has no gate hold; refusing dispatch", call.tool)
            context.result = self._refusal_result("no_gate_hold", None)
            return
        if hold.call.tool != call.tool or hold.call.args != call.args:
            logger.warning(
                "[reliable_gate] approval replay for hold %s does not match the held call; refusing", hold.hold_id
            )
            context.result = self._refusal_result("call_mismatch", hold)
            return
        if approval_response.approved is not True:
            context.result = self._refusal_result("not_approved", hold)
            return
        if hold.status == "HELD":
            # The approval response is the human approval. The
            # framework has already bound it to the request recorded
            # in the session, so it cannot be a fabricated response
            # replayed from caller-supplied history.
            self.holds.approve(hold.hold_id)
        try:
            self.holds.begin_execution(hold.hold_id)
        except HoldError:
            logger.warning(
                "[reliable_gate] dispatch refused for hold %s in state %s (at-most-once)",
                hold.hold_id,
                hold.status,
            )
            context.result = self._refusal_result("at_most_once", hold)
            return
        # EXECUTING is durable. If the process dies during dispatch,
        # the hold stays EXECUTING and any later dispatch is refused:
        # the outcome of an irreversible call is unknown, and running
        # it again is the one thing that must not happen.
        await call_next()
        self.holds.complete_execution(
            hold.hold_id,
            {"dispatched_via": "agent_framework_approval", "result_text": _result_text(context.result)},
        )

    def _on_approval_responses(
        self,
        responses: Sequence[Content],
        *,
        session: Any = None,
    ) -> None:
        """Marks gate holds DECLINED when the host declines them.

        The framework's function middleware pipeline calls this on
        middleware that define it, with the approval responses that
        were *not* granted (declines), after they have been bound to
        the requests recorded in the session. Declined calls never
        reach ``process()`` (the framework converts them to rejection
        results), so this notification is how the store learns about
        them.
        """
        for response in responses:
            if response.approved is True:
                continue
            hold = self.holds.find_by_approval_request_id(str(response.id) if response.id else None)
            if hold is None and response.function_call is not None and response.function_call.name is not None:
                args = response.function_call.parse_arguments() or {}
                for candidate in self.holds.list_holds():
                    if candidate.call.tool == response.function_call.name and candidate.call.args == dict(args):
                        hold = candidate
                        break
            if hold is not None and hold.status == "HELD":
                try:
                    self.holds.decline(hold.hold_id)
                except HoldError:  # pragma: no cover - state changed concurrently
                    logger.warning("[reliable_gate] could not decline hold %s", hold.hold_id)

    # -- human decision + out-of-run resume (not model-driven) -----------

    def approve(self, hold_id: str) -> Hold:
        """Approves a HELD hold out of band. Executes nothing by itself.

        Records a human decision made outside the run (for example in
        an admin console). Dispatch still happens only through the
        framework's approval replay or :meth:`resume_approved`, and a
        hold declined after approval cannot be approved again.
        """
        return self.holds.approve(hold_id)

    def decline(self, hold_id: str) -> Hold:
        """Declines a HELD hold. A declined hold can never execute,
        and a later native approval response for it is refused."""
        return self.holds.decline(hold_id)

    def resume_approved(self, hold_id: str, executor: Any) -> dict:
        """Executes an APPROVED hold exactly once via the executor.

        For hosts that dispatch held calls outside an agent run (batch
        jobs, workflow steps). The executor is a callable taking the
        held ToolCall and returning a result dict. Inside an agent
        run, resume goes through the framework's approval flow
        instead; both paths share the store's begin/complete
        primitives, so the at-most-once guarantee is the same.
        """
        return self.holds.resume(hold_id, executor)


def _hold_id_of(call: ToolCall, decision: Decision) -> str:
    from .holds import _hold_id

    return _hold_id(call, decision)
