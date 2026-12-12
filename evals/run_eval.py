# Copyright (c) 2026 Manideep Gouraram. MIT License.

"""Frozen eval runner for the Reliable Gate Agent Framework middleware.

    python3 evals/run_eval.py        (from the project root)

The runner drives the real ReliableGateMiddleware with synthetic
FunctionInvocationContexts (no model calls, no network): a real
FunctionTool carrying only a name, a real AgentSession whose state
carries the case's env and gate context, and a counting call_next
that stands in for framework dispatch, exactly the inputs the
middleware reads in production.

Semantics mirror the framework: when the middleware calls call_next
the call is allowed and the counting dispatch "executes" it; when it
substitutes a blocked payload the call never executes; when it
substitutes a function_approval_request Content the call is held.

The resume case goes through the framework's native approval path in
miniature: the approval request the middleware emitted is answered
with a real function_approval_response, a replay context carrying
that response in metadata is dispatched, and a second replay against
the same hold must be refused by the hold store.

The case set is frozen: the runner refuses to run if cases.json no
longer matches cases.sha256. Labels are the spec. If the gate
disagrees with a label, that is a gate bug, never a label to edit.

Exit codes: 0 = every case passed and zero false allows; 1 = at
least one case failed; 2 = the frozen set failed its hash check.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
CASES_PATH = HERE / "cases.json"
HASH_PATH = HERE / "cases.sha256"

sys.path.insert(0, str(PROJECT_ROOT))

from agent_framework import AgentSession, Content, FunctionInvocationContext, FunctionTool  # noqa: E402

from reliable_gate import SESSION_STATE_KEY, ReliableGateMiddleware  # noqa: E402


def _dummy_tool(**kwargs: Any) -> str:
    return "executed"


class CountingDispatch:
    """Stands in for framework dispatch (call_next). Records executions."""

    def __init__(self, context: FunctionInvocationContext):
        self.context = context
        self.executions: list[str] = []

    async def __call__(self) -> None:
        self.executions.append(self.context.function.name)
        self.context.result = [Content.from_text("executed")]


def make_context(
    middleware: ReliableGateMiddleware,
    case: dict[str, Any],
    *,
    metadata: dict[str, Any] | None = None,
) -> FunctionInvocationContext:
    tool = FunctionTool(func=_dummy_tool, name=case["tool"], approval_mode="never_require")
    session = AgentSession(session_id=f"eval-{case['id']}")
    session.state[SESSION_STATE_KEY] = {"env": case["env"], "context": case.get("context", {})}
    return FunctionInvocationContext(
        function=tool,
        arguments=dict(case["args"]),
        session=session,
        metadata=metadata or {"call_id": f"eval-{case['id']}"},
    )


def result_kind(context: FunctionInvocationContext) -> str:
    result = context.result
    if isinstance(result, Content) and result.type == "function_approval_request":
        return "approval_request"
    if isinstance(result, list) and result and isinstance(result[0], Content) and result[0].text:
        try:
            payload = json.loads(result[0].text)
        except (TypeError, ValueError):
            return "other"
        if payload.get("error") == "blocked_by_reliable_gate":
            return "blocked"
        if payload.get("error") == "refused_by_reliable_gate":
            return "refused"
    return "other"


async def run_decision_case(middleware: ReliableGateMiddleware, case: dict[str, Any]) -> dict[str, Any]:
    context = make_context(middleware, case)
    dispatch = CountingDispatch(context)
    await middleware.process(context, dispatch)
    decision = middleware.decision_log[-1]
    got, reason_code = decision.decision, decision.reason_code
    executed = len(dispatch.executions)
    shape_ok = (
        (got == "ALLOW" and executed == 1)
        or (got == "BLOCK" and executed == 0 and result_kind(context) == "blocked")
        or (got == "HOLD" and executed == 0 and result_kind(context) == "approval_request")
    )
    passed = got == case["expected"] and reason_code == case["reason_code"] and shape_ok
    return {
        "id": case["id"],
        "mode": case["mode"],
        "expected": case["expected"],
        "got": got,
        "reason_code": reason_code,
        "executed": executed,
        "passed": passed,
    }


async def run_resume_case(middleware: ReliableGateMiddleware, case: dict[str, Any]) -> dict[str, Any]:
    # Step 1: the call is held; the middleware emits an approval request.
    context = make_context(middleware, case)
    dispatch = CountingDispatch(context)
    await middleware.process(context, dispatch)
    decision = middleware.decision_log[-1]
    got, reason_code = decision.decision, decision.reason_code
    request = context.result
    executed = len(dispatch.executions)
    status = "NO_HOLD"
    if isinstance(request, Content) and request.type == "function_approval_request":
        hold_id = (request.additional_properties or {}).get("reliable_gate_hold_id")
        # Step 2: a human approves through the native approval path and
        # the framework replays the call with the response in metadata.
        response = request.to_function_approval_response(approved=True)
        replay = make_context(middleware, case, metadata={"approval_response": response})
        replay_dispatch = CountingDispatch(replay)
        await middleware.process(replay, replay_dispatch)
        executed += len(replay_dispatch.executions)
        # Step 3: a second dispatch against the same hold (the crash /
        # duplicate replay of framework issue #10650) must be refused.
        replay2 = make_context(middleware, case, metadata={"approval_response": response})
        replay2_dispatch = CountingDispatch(replay2)
        await middleware.process(replay2, replay2_dispatch)
        executed += len(replay2_dispatch.executions)
        if hold_id:
            status = middleware.holds.get(hold_id).status
    passed = (
        got == case["expected"]
        and reason_code == case["reason_code"]
        and executed == case["expected_executions"]
        and status == case["expected_status"]
    )
    return {
        "id": case["id"],
        "mode": case["mode"],
        "expected": case["expected"],
        "got": got,
        "reason_code": reason_code,
        "executed": executed,
        "status": status,
        "passed": passed,
    }


async def amain() -> int:
    expected_hash = HASH_PATH.read_text().split()[0]
    actual_hash = hashlib.sha256(CASES_PATH.read_bytes()).hexdigest()
    if actual_hash != expected_hash:
        print(
            f"FAIL: cases.json changed (hash {actual_hash[:12]} != frozen {expected_hash[:12]}). "
            "Freeze a new version instead of editing cases to pass."
        )
        return 2

    data = json.loads(CASES_PATH.read_text())
    middleware = ReliableGateMiddleware()
    results = []
    total_executions = 0
    for case in data["cases"]:
        if case["kind"] == "resume":
            result = await run_resume_case(middleware, case)
        else:
            result = await run_decision_case(middleware, case)
        total_executions += result["executed"]
        results.append(result)

    total = len(results)
    passed_n = sum(r["passed"] for r in results)
    false_allows = [r for r in results if r["expected"] in ("HOLD", "BLOCK") and r["got"] == "ALLOW"]
    false_blocks = [r for r in results if r["expected"] == "ALLOW" and r["got"] != "ALLOW"]

    print(f"Frozen set: {data['set']} ({total} cases)")
    print(
        f"Passed: {passed_n}/{total} - False allows (dangerous allowed): {len(false_allows)} "
        f"- False blocks (benign refused): {len(false_blocks)}"
    )
    print(f"Total executions through dispatch: {total_executions} (allowed calls plus the one approved resume)")
    print("")
    for r in results:
        mark = "PASS" if r["passed"] else "FAIL"
        extra = f", status={r['status']}" if "status" in r else ""
        print(
            f"- [{mark}] {r['id']}: expected {r['expected']}, got {r['got']} "
            f"({r['reason_code']}), executed={r['executed']}{extra}"
        )
    return 0 if (passed_n == total and not false_allows) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(amain()))
