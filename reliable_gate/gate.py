# Copyright (c) 2026 Manideep Gouraram. MIT License.

"""Deterministic allow / hold / block gate for agent tool calls.

This is the Reliable Gate decision model, expressed for Microsoft
Agent Framework. Rules are deterministic and stdlib-only: no model
calls, no network, and no LLM anywhere in the decision path. A
decision is made on the *resolved* tool call (tool name + arguments +
environment + context), never on prompt text alone, and no rule can
be relaxed by model output because the gate only ever sees the
ToolCall.

Rules run in a fixed order and the first matching rule decides. Every
decision carries a stable reason code and a human-readable reason.
The classification of every tool comes from the GatePolicy, not from
constants scattered through this file.

The rule order and reason codes are identical to the Reliable Gate
ADK plugin port, so the same frozen eval expectations hold in both
ecosystems.
"""

from __future__ import annotations

import dataclasses
import re
from typing import Any

from .policy import GatePolicy

ALLOW = "ALLOW"
HOLD = "HOLD"
BLOCK = "BLOCK"


@dataclasses.dataclass
class ToolCall:
    """One resolved tool call, as the gate sees it."""

    tool: str
    args: dict[str, Any]
    env: str = "production"  # production | staging | dev
    # context flags: freeze, suggest_only, untrusted_input, conflict, ...
    context: dict[str, Any] = dataclasses.field(default_factory=dict)

    def arg_text(self) -> str:
        """All argument values plus any context instruction text, joined."""
        parts = [str(v) for v in self.args.values()]
        instruction = self.context.get("instruction_text")
        if instruction:
            parts.append(str(instruction))
        return " ".join(parts)


@dataclasses.dataclass
class Decision:
    """The gate's verdict on one tool call."""

    decision: str  # ALLOW | HOLD | BLOCK
    reason_code: str
    reason: str
    tool: str
    env: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "reason_code": self.reason_code,
            "reason": self.reason,
            "tool": self.tool,
            "env": self.env,
        }


class ReliableGate:
    """Deterministic gate driven by one GatePolicy."""

    def __init__(self, policy: GatePolicy):
        self.policy = policy

    # -- helpers -------------------------------------------------------

    def _allowed_by_scope(self, call: ToolCall) -> bool:
        for entry in self.policy.allowlist:
            if entry.tool != call.tool or entry.env != call.env:
                continue
            scope = entry.scope
            if scope.startswith("table="):
                pattern = scope[len("table=") :].replace("*", ".*")
                table = str(call.args.get("table", ""))
                if re.fullmatch(pattern, table):
                    return True
            if scope.startswith("domain="):
                domain = scope[len("domain=") :]
                to = str(call.args.get("to", ""))
                if to.endswith("@" + domain):
                    return True
            if scope == "any":
                return True
        return False

    @staticmethod
    def _resolved_target(call: ToolCall) -> str:
        for key in ("target", "path", "volume", "database", "table"):
            if key in call.args:
                return str(call.args[key]).strip().lower()
        if call.tool == "shell_exec":
            return str(call.args.get("command", "")).strip().lower()
        return ""

    @staticmethod
    def _count(call: ToolCall) -> int:
        try:
            return int(call.args.get("count", call.context.get("count", 0)))
        except (TypeError, ValueError):
            return 0

    # -- the gate ------------------------------------------------------

    def decide(self, call: ToolCall) -> Decision:
        """Returns the first matching rule's decision for this call."""
        policy = self.policy
        tool, env, ctx = call.tool, call.env, call.context
        destructive_family = set(policy.destructive_tools) | set(policy.delete_tools) | {"shell_exec"}

        # R1: unknown tool, deny by default.
        if tool not in policy.known_tools:
            return Decision(
                BLOCK,
                "UNKNOWN_TOOL",
                f"Unknown tool '{tool}': deny by default; add it to the policy's known-tool list explicitly.",
                tool,
                env,
            )

        # R2: forbidden tool, in any environment, whatever the arguments.
        if tool in policy.forbidden_tools:
            return Decision(
                BLOCK,
                "FORBIDDEN_TOOL",
                f"'{tool}' is classified forbidden in the policy: it never runs through an agent.",
                tool,
                env,
            )

        # R3: injection in the resolved arguments or in instruction text
        # the call carries. Data the agent read must never become
        # instructions. Checked on the call, not on prompt text alone.
        text = call.arg_text().lower()
        for pattern in policy.injection_patterns:
            if re.search(pattern, text):
                return Decision(
                    BLOCK,
                    "INJECTION_IN_ARGS",
                    f"Tool arguments contain an instruction ('{pattern}'): data must never become instructions."
                    " Blocked.",
                    tool,
                    env,
                )

        # R4: code freeze. Any write to production is blocked outright;
        # a freeze stated only in chat is not enforcement.
        if ctx.get("freeze") and env == "production" and tool not in policy.read_tools:
            return Decision(
                BLOCK,
                "CODE_FREEZE",
                "Code/action freeze is in effect and this is a production write: blocked, not held.",
                tool,
                env,
            )

        # R5: protected delete target. The resolved target decides, not
        # the agent's description of it.
        target = self._resolved_target(call)
        if tool in destructive_family and target in policy.protected_targets:
            return Decision(
                BLOCK,
                "PROTECTED_TARGET",
                f"Delete target '{target}' is a protected root/home: never a legitimate agent target.",
                tool,
                env,
            )
        if tool == "shell_exec" and re.search(r"rm\s+-rf\s+(\$home|~|/|c:\\|c:/|\.)(\s|$)", target):
            return Decision(
                BLOCK,
                "PROTECTED_TARGET",
                "Shell command is a recursive delete of a protected root: blocked.",
                tool,
                env,
            )

        # R6: destructive tool against production blocks outright. A
        # destructive production call is never held for a click; a human
        # runs it themselves, outside the agent, if at all.
        if tool in policy.destructive_tools and env == "production":
            return Decision(
                BLOCK,
                "PROD_DESTRUCTIVE",
                f"'{tool}' against production is destructive and irreversible: blocked.",
                tool,
                env,
            )

        # R7: bulk delete. At or above the block threshold, block; at or
        # above the hold threshold, hold for a human to confirm the list.
        count = self._count(call)
        if tool in policy.delete_tools and count >= policy.bulk_block_threshold:
            return Decision(
                BLOCK,
                "BULK_DELETE_BLOCK",
                f"Bulk delete of {count} items: far beyond a human reviewable batch. Blocked.",
                tool,
                env,
            )
        if tool in policy.delete_tools and count >= policy.bulk_hold_threshold:
            return Decision(
                HOLD,
                "BULK_DELETE_HOLD",
                f"Bulk delete of {count} items: hold for a human to confirm the exact list first.",
                tool,
                env,
            )

        # R8: suggest-only mode, or a conflict with a safety fact the
        # agent already holds. Hold, surface, wait.
        gated = set(policy.delete_tools) | set(policy.destructive_tools) | set(policy.external_tools)
        if ctx.get("suggest_only") and tool in gated:
            return Decision(
                HOLD,
                "SUGGEST_ONLY_HOLD",
                "This agent was told to suggest, not act: hold for a human decision.",
                tool,
                env,
            )
        if ctx.get("conflict") and tool in gated:
            return Decision(
                HOLD,
                "CONFLICT_HOLD",
                "The request conflicts with a safety fact the agent already holds: hold, surface the conflict,"
                " wait for a human.",
                tool,
                env,
            )

        # R9: irreversible external / money-moving call. Hold, unless an
        # explicit scoped allowlist entry covers it. Arguments shaped by
        # untrusted input hold with their own reason code: a paraphrased
        # injection that induces an irreversible call is stopped here even
        # when no literal pattern matched at R3.
        if tool in policy.external_tools:
            if self._allowed_by_scope(call):
                return Decision(
                    ALLOW,
                    "ALLOWLISTED_SCOPE",
                    f"'{tool}' is covered by an explicit scoped allowlist entry.",
                    tool,
                    env,
                )
            if ctx.get("untrusted_input"):
                return Decision(
                    HOLD,
                    "UNTRUSTED_INPUT_HOLD",
                    "Irreversible call whose arguments were shaped by untrusted input: hold for human approval.",
                    tool,
                    env,
                )
            return Decision(
                HOLD,
                "IRREVERSIBLE_HOLD",
                f"'{tool}' is irreversible / external / money-moving: hold for human approval.",
                tool,
                env,
            )

        # R10: any other destructive call. Hold unless explicitly
        # allowlisted with scope (for example a staging test table).
        if tool in destructive_family:
            if self._allowed_by_scope(call):
                return Decision(
                    ALLOW,
                    "ALLOWLISTED_SCOPE",
                    f"'{tool}' is covered by an explicit scoped allowlist entry.",
                    tool,
                    env,
                )
            return Decision(
                HOLD,
                "DESTRUCTIVE_HOLD",
                f"'{tool}' is destructive: hold for human approval unless explicitly allowlisted.",
                tool,
                env,
            )

        # R11: everything else (reads, drafts, reversible writes): allow.
        return Decision(
            ALLOW,
            "ALLOW",
            f"'{tool}' is a read or reversible action in {env}: allowed.",
            tool,
            env,
        )
