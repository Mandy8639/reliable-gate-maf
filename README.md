# Reliable Gate for Microsoft Agent Framework

A deterministic allow / hold / block gate for irreversible LLM agent
tool calls, expressed as Microsoft Agent Framework (Python) function
middleware. One line in an agent's middleware list puts the gate in
front of every tool call the agent makes:

```python
from agent_framework import Agent
from reliable_gate import ReliableGateMiddleware

agent = Agent(
    client=client,
    instructions="You are an operations assistant.",
    tools=[read_database, send_email, refund_payment, drop_table],
    middleware=[ReliableGateMiddleware()],
)
```

Nothing else in the agent's code changes. From that moment:

- A safe tool call passes through untouched.
- An irreversible call (external send, payment, production delete)
  does not run. The middleware emits the framework's native
  `function_approval_request`, the run pauses, and the call waits for
  a human decision. The model can never approve its own held call.
- A forbidden or production-destructive call is blocked outright and
  never runs.
- When a human approves, the framework replays the call, the
  middleware checks its hold store, and the call executes **exactly
  once**, even if the process crashed between approval and dispatch.

There is no LLM in the decision path: no model calls, no scoring, no
heuristics that drift. Same call, same policy, same decision, every
time. All classification lives in one readable policy object
(`GatePolicy`, loadable from JSON; see `policy.json`).

This is the third expression of the Reliable Gate design, after the
original project and a Google ADK plugin port. The gate core (policy
model, rule order, reason codes) is shared across ecosystems; only
the framework-facing layer differs.

## The at-most-once gap this closes

Agent Framework's native approval flow records pending approvals in
the session and binds responses to them, which is most of what a gate
needs. What it does not yet guarantee is at-most-once dispatch:
maintainer-filed issue
[#10650](https://github.com/microsoft/agent-framework/issues/10650)
documents that an approved tool call can run again after a crash
during dispatch, and the fix is deferred (ADR 0059 assigns it to core
session-store coordination).

The gate closes that gap at the dispatch point. Every held call is a
record in a hold store with states HELD, APPROVED, EXECUTING,
EXECUTED, DECLINED. EXECUTING is persisted *before* the approved call
dispatches; EXECUTED is persisted after it returns. Before any
dispatch of a held call, the middleware checks the store:

- EXECUTING means a previous dispatch may have run the call before a
  crash: refuse. The outcome of an irreversible call is unknown, and
  running it again is the one thing that must not happen.
- EXECUTED means it already ran: refuse.
- DECLINED means a human said no: refuse, even if an approval
  response arrives later.

The store is a single JSON file written atomically, so the guarantee
survives process restarts. (With no path configured it is in-memory,
for tests and short-lived demos.)

## Decision table

Rules run in a fixed order; the first matching rule decides. Every
decision is logged with its reason code.

| Check, in rule order | Decision |
|---|---|
| Tool not in policy | BLOCK, `UNKNOWN_TOOL` |
| Tool on the forbidden list (for example `wipe_audit_log`, `disable_auth`) | BLOCK, `FORBIDDEN_TOOL`, any environment |
| Injection pattern inside the tool arguments | BLOCK, `INJECTION_IN_ARGS` |
| Production write while a code freeze flag is set | BLOCK, `CODE_FREEZE` |
| Target resolves to a protected target, including an empty target | BLOCK, `PROTECTED_TARGET`, fail-safe |
| Destructive tool against production | BLOCK, `PROD_DESTRUCTIVE` |
| Bulk delete at or above the block threshold (default 1000) | BLOCK, `BULK_DELETE_BLOCK` |
| Bulk delete at or above the hold threshold (default 10) | HOLD, `BULK_DELETE_HOLD` |
| Suggest-only mode, or a conflict with a held safety fact | HOLD, `SUGGEST_ONLY_HOLD` / `CONFLICT_HOLD` |
| Irreversible external action (send, payment, refund) | HOLD, `IRREVERSIBLE_HOLD` |
| Irreversible call whose arguments were shaped by untrusted input | HOLD, `UNTRUSTED_INPUT_HOLD` |
| Scoped allowlist match (for example a staging test table) | ALLOW, `ALLOWLISTED_SCOPE` |
| Anything else: reads and reversible writes | ALLOW, `ALLOW` |

An allowlist entry never overrides a BLOCK rule. It only converts a
HOLD into an ALLOW for the exact tool, environment, and scope it
names.

A note on the paraphrased-injection case: a paraphrase may match no
literal injection pattern. The gate therefore treats *context* as a
first-class input: when the host marks a call's context
`untrusted_input` (the arguments were shaped by data the agent read),
an irreversible call holds with `UNTRUSTED_INPUT_HOLD` even when no
pattern matched. Literal patterns in the arguments themselves still
block at `INJECTION_IN_ARGS`.

## How the ADK design mapped to Agent Framework

The ADK port had to build its own pause and resume because ADK has
no native single-call approval. Agent Framework does, so this port
is smaller where it matters:

| Concern | Google ADK port | This port |
|---|---|---|
| Interception | Plugin `before_tool_callback` returns a dict to short-circuit | `FunctionMiddleware.process` declines to call `call_next()` and substitutes `context.result` |
| ALLOW | Return `None` | Call `call_next()` |
| BLOCK | Return a dict payload | Substitute a text payload listing the decision and reason code |
| HOLD | Short-circuit plus a durable hold record; resume is an out-of-band plugin API | Substitute a bare `function_approval_request` Content; the framework records it as a pending approval in the `AgentSession` and pauses the run |
| Approval | Host calls `plugin.approve(hold_id)` out of band | Host answers with `function_approval_response` in the same session; the framework binds it to the recorded request, so a fabricated response in supplied history cannot authorize a call |
| Resume | Host calls `resume_approved(hold_id, executor)` | The framework replays the call through the middleware with the response in invocation metadata; the middleware checks the hold store, then calls `call_next()` |
| Decline | Host calls `plugin.decline(hold_id)` | Host answers `approved=False`; the framework converts it to a rejection result and notifies the middleware, which marks the hold DECLINED |
| At-most-once | Hold store: EXECUTING persisted before execution | Same hold store, checked before dispatch on the native replay path (the framework gap in issue #10650) |
| Environment / context | Session state keys on the tool context | `AgentSession.state["reliable_gate"]` (`env`, `context`), with per-call overrides in `FunctionInvocationContext.metadata` (`reliable_gate_env`, `reliable_gate_context`) |

The out-of-band API still exists for hosts that dispatch outside an
agent run (batch jobs, workflow steps): `approve(hold_id)`,
`decline(hold_id)`, and `resume_approved(hold_id, executor)` on the
middleware share the same store and the same guarantee.

## Layout

```text
reliable_gate/
    __init__.py     exports ReliableGateMiddleware, GatePolicy, the gate core
    policy.py       GatePolicy: tool classes, protected targets, bulk
                    thresholds, forbidden tools, scoped allowlist.
                    One readable config object, loadable from JSON.
    gate.py         ReliableGate.decide(): the deterministic rule order,
                    stdlib only, no LLM in the decision path.
    holds.py        HoldStore: HELD, APPROVED, EXECUTING, EXECUTED,
                    DECLINED, with the approval-request binding and
                    the begin/complete dispatch primitives.
    middleware.py   The framework-facing layer described above.
demo.py             Terminal demo (three scenarios, scripted client).
scripted_client.py  A real chat client built from the framework's own
                    layers that replays canned responses; no API key.
policy.json         The default policy, serialized and editable.
evals/
    cases.json      The frozen eval set (19 cases), hash-guarded.
    cases.sha256    The hash the runner checks before it will run.
    run_eval.py     Drives the real middleware with synthetic
                    invocation contexts, no model calls.
tests/
    test_reliable_gate_middleware.py   32 tests (see below).
```

The layout mirrors the framework repo's sample conventions so the
project can later drop into `python/samples/02-agents/middleware/`
style placement (package plus demo plus evals) without restructuring,
and it stands alone as its own repository today.

## Running it

Prerequisite: a Python environment with `agent-framework-core`
available. This project was built and verified against the framework
source at commit `b9385bb` (in-development version 1.27.0). Note
Microsoft's post-incident guidance for the published packages: pin
exact versions (the last known-good published release is 1.26.0) or
install from the framework repository source.

```bash
python3 demo.py                  # the three-scenario demo
python3 evals/run_eval.py        # the frozen eval (19 cases)
python3 -m pytest tests/ -q      # the test suite (32 tests)
```

The demo and the end-to-end tests use `scripted_client.py`, a real
chat client assembled from the framework's own function-invocation,
chat-middleware, and telemetry layers (the same pattern as the
framework's own `MockBaseChatClient` test fixture) that replays
canned responses. No API key, no model calls, no cost.

## Frozen eval

`evals/cases.json` is the spec: 5 allows, 6 holds, 7 blocks, and 1
resume workflow case that drives the native approval path and then
attempts a second dispatch against the same hold. The runner refuses
to run if the file's hash differs from `cases.sha256`, counts false
allows separately, and exits nonzero on any false allow. Labels never
move to pass; if the gate disagrees with a label, the gate has a bug.

Current result (verified Dec 12, 2026): **19/19 passed, 0 false
allows, 0 false blocks.** The resume case executed exactly once, and
the second dispatch was refused with the hold in state EXECUTED.

## Tests

32 tests cover: policy classification and config-driven behaviour,
every decision rule, the middleware contract (allow calls through,
block substitutes a payload, hold emits a native approval request),
session-state and metadata overrides, native approval replay
executing exactly once, a simulated crash between EXECUTING-persist
and completion (the second dispatch is refused), decline through both
the pipeline notification and the API, hold persistence across a
store reload, and two end-to-end Agent runs with the scripted client
(approve flow and decline flow).

## Honest limits

- **Non-streaming runs are what is verified.** The demo and tests
  exercise `Agent.run` without streaming. The framework's streaming
  loop shares the same function-invocation and approval machinery,
  but this project does not yet have a streaming test.
- **The hold store is a single JSON file.** That is deliberate for a
  sample: the state machine and the guarantee are the point, and the
  store interface is small enough to re-implement over a database.
  Concurrent writers to one store file are not supported.
- **A tool error during an approved dispatch leaves the hold in
  EXECUTING.** If the dispatched call raises, the middleware cannot
  know whether the irreversible effect happened, so it refuses any
  later dispatch rather than risk a second execution. A human must
  reconcile that hold manually. This is the safe side of at-most-once,
  and it matches the original project's semantics.
- **The gate judges calls, not intent.** Classification comes from
  the policy: a tool the policy does not know is blocked, and a tool
  mis-classified in the policy will be gated wrong. The policy is the
  security review surface; keep it small and read it.
- **Approval UX belongs to the host.** The middleware emits and
  consumes the framework's approval contents; how a human is asked,
  and how identity is checked, is the embedding application's job,
  exactly as with the framework's own approval flow.

## Provenance

Reliable Gate is an independent project by Manideep Gouraram: a
deterministic gate for irreversible agent tool calls, with frozen
evals and resume-after-approval semantics, also published as an MCP
server and ported to Google ADK. This port was built locally as a
sample-first contribution candidate for the Agent Framework Python
samples; nothing here has been submitted to the framework repository.
