"""Safe factor-expression DSL (never executes LLM-supplied code)."""

from __future__ import annotations

from aqp.features.dsl.evaluator import ExprInfo, evaluate, explain, validate
from aqp.features.dsl.operators import MAX_WINDOW, MIN_WINDOW, describe_operators, op_names
from aqp.features.dsl.parser import (
    MAX_DEPTH,
    MAX_NODES,
    DSLLookAheadError,
    Node,
    parse,
    to_string,
)

__all__ = [
    "MAX_DEPTH",
    "MAX_NODES",
    "MAX_WINDOW",
    "MIN_WINDOW",
    "DSLLookAheadError",
    "ExprInfo",
    "Node",
    "describe_operators",
    "evaluate",
    "explain",
    "op_names",
    "parse",
    "to_string",
    "validate",
]
