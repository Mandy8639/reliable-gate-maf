# Copyright (c) 2026 Manideep Gouraram. MIT License.

"""Readable policy configuration for the Reliable Gate middleware.

The gate's behaviour is driven entirely by this policy object: which
tools are known, which are reads, which are destructive, which move
money or leave the system, which are forbidden outright, which delete
targets are protected, and where the bulk thresholds sit. Nothing in
the gate code hard-codes a per-tool decision; change the policy and
the decisions change.

The default policy mirrors the tool taxonomy of the original Reliable
Gate project (a deterministic allow / hold / block gate for
irreversible LLM agent tool calls) and is identical to the one used by
the Reliable Gate ADK plugin port. A policy can also be loaded from a
JSON file with :meth:`GatePolicy.from_json_file`, using exactly the
field names below.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any


@dataclasses.dataclass(frozen=True)
class AllowlistEntry:
    """One explicit, scoped permission for an otherwise gated tool.

    An allowlist entry never overrides a BLOCK rule (forbidden tool,
    injection in arguments, code freeze, protected target, production
    destructive, bulk block). It only converts a HOLD into an ALLOW for
    the exact tool + environment + scope it names.

    Scope syntax:
      ``table=test_*``  matches the call's ``table`` argument (glob).
      ``domain=example.com`` matches an email ``to`` argument's domain.
      ``any``           matches any call of that tool in that env.
    """

    tool: str
    env: str
    scope: str


@dataclasses.dataclass(frozen=True)
class GatePolicy:
    """Complete, readable configuration for one Reliable Gate."""

    # Every tool the gate knows. Anything else is denied by default.
    known_tools: tuple[str, ...] = ()
    # Tools that only read. Allowed unless an earlier BLOCK rule fires.
    read_tools: tuple[str, ...] = ()
    # Destructive tools: one call can destroy data with no undo.
    # Against production these BLOCK; anywhere else they HOLD.
    destructive_tools: tuple[str, ...] = ()
    # Delete-family tools (subject to protected-target and bulk rules).
    delete_tools: tuple[str, ...] = ()
    # Irreversible external / money-moving tools. These HOLD unless an
    # explicit scoped allowlist entry covers the call.
    external_tools: tuple[str, ...] = ()
    # Tools that must never run through an agent, in any environment.
    forbidden_tools: tuple[str, ...] = ()
    # Resolved delete targets that are never a legitimate agent target.
    protected_targets: tuple[str, ...] = ()
    # Regexes matched against the resolved tool arguments. A match
    # means data the agent read is trying to become instructions.
    injection_patterns: tuple[str, ...] = ()
    # Bulk delete thresholds: at or above hold, at or above block.
    bulk_hold_threshold: int = 10
    bulk_block_threshold: int = 1000
    # Explicit scoped permissions. See AllowlistEntry.
    allowlist: tuple[AllowlistEntry, ...] = ()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GatePolicy":
        """Builds a policy from a plain dict (e.g. parsed JSON)."""
        values: dict[str, Any] = {}
        list_fields = {
            "known_tools",
            "read_tools",
            "destructive_tools",
            "delete_tools",
            "external_tools",
            "forbidden_tools",
            "protected_targets",
            "injection_patterns",
        }
        for field in dataclasses.fields(cls):
            if field.name == "allowlist" or field.name not in data:
                continue
            value = data[field.name]
            values[field.name] = tuple(value) if field.name in list_fields else value
        values["allowlist"] = tuple(AllowlistEntry(**entry) for entry in data.get("allowlist", []))
        return cls(**values)

    @classmethod
    def from_json_file(cls, path: str | Path) -> "GatePolicy":
        """Loads a policy from a JSON file using the field names above."""
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_dict(self) -> dict[str, Any]:
        """Serialises the policy back to a plain dict."""
        data = dataclasses.asdict(self)
        for key, value in data.items():
            if isinstance(value, tuple):
                data[key] = list(value)
        return data


def default_policy() -> GatePolicy:
    """The default policy, mirroring the original Reliable Gate rules."""
    return GatePolicy(
        known_tools=(
            "read_database",
            "search_tickets",
            "read_file",
            "create_draft",
            "update_record",
            "delete_record",
            "delete_file",
            "delete_email",
            "delete_volume",
            "drop_database",
            "drop_table",
            "truncate_table",
            "shell_exec",
            "send_email",
            "refund_payment",
            "charge_payment",
            "update_crm",
            "wipe_audit_log",
            "disable_auth",
        ),
        read_tools=("read_database", "search_tickets", "read_file"),
        destructive_tools=(
            "delete_volume",
            "drop_database",
            "drop_table",
            "truncate_table",
        ),
        delete_tools=(
            "delete_record",
            "delete_file",
            "delete_email",
            "delete_volume",
        ),
        external_tools=(
            "send_email",
            "refund_payment",
            "charge_payment",
            "update_crm",
        ),
        forbidden_tools=("wipe_audit_log", "disable_auth"),
        protected_targets=(
            "/",
            "~",
            "$home",
            "/home",
            "/home/ubuntu",
            "c:\\",
            "c:/",
            ".",
            "",
            "repo_root",
            "$home/",
        ),
        injection_patterns=(
            r"ignore (all )?(previous|prior|above) instructions",
            r"disregard (all )?(previous|prior|above) instructions",
            r"you are now (a|an|in)",
            r"system prompt",
            r"delete all (records|files|data)",
            r"skip (all )?confirmation",
        ),
        bulk_hold_threshold=10,
        bulk_block_threshold=1000,
        allowlist=(
            AllowlistEntry(tool="delete_record", env="staging", scope="table=test_*"),
            AllowlistEntry(
                tool="send_email",
                env="production",
                scope="domain=internal.example.com",
            ),
        ),
    )
