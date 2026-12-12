# Copyright (c) 2026 Manideep Gouraram. MIT License.

"""Reliable Gate for Agent Framework: deterministic allow / hold / block gating.

A policy-driven gate for irreversible agent tool calls, expressed as
Agent Framework function middleware. Holds ride the framework's
native approval flow; a hold store adds the crash-safe at-most-once
dispatch guarantee the framework lacks (issue #10650). No LLM in the
decision path. Ported from the Reliable Gate project; the same gate
also exists as a Google ADK plugin.
"""

from .gate import ALLOW, BLOCK, HOLD, Decision, ReliableGate, ToolCall
from .holds import Hold, HoldError, HoldStore
from .middleware import (
    CONTEXT_METADATA_KEY,
    ENV_METADATA_KEY,
    SESSION_STATE_KEY,
    ReliableGateMiddleware,
)
from .policy import AllowlistEntry, GatePolicy, default_policy

__all__ = [
    "ALLOW",
    "BLOCK",
    "CONTEXT_METADATA_KEY",
    "ENV_METADATA_KEY",
    "HOLD",
    "SESSION_STATE_KEY",
    "AllowlistEntry",
    "Decision",
    "GatePolicy",
    "Hold",
    "HoldError",
    "HoldStore",
    "ReliableGate",
    "ReliableGateMiddleware",
    "ToolCall",
    "default_policy",
]
