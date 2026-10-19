"""Validation, explanation and evaluation of DSL expressions against a PanelData."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from aqp.core.errors import DSLError
from aqp.core.panel import PanelData
from aqp.features.dsl.operators import Context, get_registry
from aqp.features.dsl.parser import (
    ALIASES,
    MAX_DEPTH,
    MAX_NODES,
    Bin,
    Call,
    FieldRef,
    Node,
    Num,
    Unary,
    count_nodes,
    fields_used,
    lookback,
    ops_used,
    parse,
    to_string,
    tree_depth,
)

Value = pd.DataFrame | float


@dataclass(frozen=True)
class ExprInfo:
    expression: str
    fields: tuple[str, ...]
    ops: tuple[str, ...]
    max_lookback: int
    depth: int
    n_nodes: int


def effective_fields(available_fields: Iterable[str]) -> set[str]:
    """Available fields plus derived aliases (``market_cap`` = close * shares_outstanding)."""
    avail = set(available_fields)
    for alias, deps in ALIASES.items():
        if all(d in avail for d in deps):
            avail.add(alias)
    return avail


def _check_fields(node: Node, available_fields: Iterable[str]) -> None:
    avail = effective_fields(available_fields)
    unknown = sorted(f for f in fields_used(node) if f not in avail)
    if unknown:
        raise DSLError(
            f"Unknown field(s): {', '.join(unknown)}. Available fields: "
            f"{', '.join(sorted(avail))}. If you meant an operator, call it with parentheses."
        )


def validate(expr: str, available_fields: Iterable[str]) -> ExprInfo:
    """Parse and check ``expr``; return metadata (raises ``DSLError`` otherwise)."""
    node = parse(expr)
    _check_fields(node, available_fields)
    return _info(node)


def _info(node: Node) -> ExprInfo:
    return ExprInfo(
        expression=to_string(node),
        fields=tuple(sorted(fields_used(node))),
        ops=tuple(sorted(ops_used(node))),
        max_lookback=lookback(node),
        depth=tree_depth(node),
        n_nodes=count_nodes(node),
    )


def explain(expr: str, available_fields: Iterable[str] | None = None) -> str:
    """Human/LLM-readable summary: fields, operators, warm-up, size."""
    node = parse(expr)
    if available_fields is not None:
        _check_fields(node, available_fields)
    i = _info(node)
    reg = get_registry()
    op_lines = [f"  - {reg[o].signature}: {reg[o].doc}" for o in i.ops]
    return "\n".join(
        [
            f"Expression: {i.expression}",
            f"Fields: {', '.join(i.fields) or '(none)'}",
            "Operators:" if op_lines else "Operators: (arithmetic only)",
            *op_lines,
            f"Warm-up: first {i.max_lookback} trading day(s) are NaN (max lookback).",
            f"Size: depth {i.depth}/{MAX_DEPTH}, nodes {i.n_nodes}/{MAX_NODES}.",
            "Look-ahead: none (only rows <= t are used).",
        ]
    )


# ----------------------------------------------------------------- evaluation
def _field(panel: PanelData, name: str) -> pd.DataFrame:
    if panel.has(name):
        return panel.field(name)
    if name == "market_cap":
        return panel.field("close") * panel.field("shares_outstanding")
    raise DSLError(f"Unknown field '{name}'. Available: {panel.available_fields}")


def _as_frame(v: Value, panel: PanelData) -> pd.DataFrame:
    if isinstance(v, pd.DataFrame):
        return v
    return pd.DataFrame(float(v), index=panel.dates, columns=panel.symbols)


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    return df.replace([np.inf, -np.inf], np.nan)


def _binary(op: str, left: Value, right: Value) -> Value:
    if isinstance(left, pd.DataFrame) or isinstance(right, pd.DataFrame):
        if op == "+":
            res = left + right
        elif op == "-":
            res = left - right
        elif op == "*":
            res = left * right
        else:
            res = left / right
        assert isinstance(res, pd.DataFrame)
        return _clean(res)
    a, b = float(left), float(right)
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    return a / b if b != 0 else float("nan")


def _eval(node: Node, ctx: Context, memo: dict[Node, Value]) -> Value:
    if node in memo:
        return memo[node]
    out: Value
    if isinstance(node, Num):
        out = node.value
    elif isinstance(node, FieldRef):
        out = _field(ctx.panel, node.name)
    elif isinstance(node, Unary):
        v = _eval(node.operand, ctx, memo)
        out = -v if node.op == "-" else v
    elif isinstance(node, Bin):
        out = _binary(node.op, _eval(node.left, ctx, memo), _eval(node.right, ctx, memo))
    elif isinstance(node, Call):
        op = get_registry()[node.op]
        args: list[object] = []
        for i, param in enumerate(op.params):
            if i >= len(node.args):
                assert param.default is not None
                args.append(param.default)
                continue
            arg = node.args[i]
            if param.kind == "series":
                args.append(_as_frame(_eval(arg, ctx, memo), ctx.panel))
            elif param.kind == "window":
                assert isinstance(arg, Num)
                args.append(int(arg.value))
            else:
                assert isinstance(arg, Num)
                args.append(float(arg.value))
        out = _clean(op.impl(ctx, *args))
    else:  # pragma: no cover
        raise DSLError(f"unsupported node {node!r}")
    memo[node] = out
    return out


def evaluate(expr: str, panel: PanelData) -> pd.DataFrame:
    """Evaluate ``expr`` on ``panel``; result is masked to the universe, inf -> NaN.

    Time-series ops run on the full (unmasked) fields so that a symbol joining the
    universe has its history available; the final result is masked afterwards.
    """
    node = parse(expr)
    _check_fields(node, panel.available_fields)
    value = _eval(node, Context(panel), {})
    frame = _clean(_as_frame(value, panel))
    return panel.masked(frame).astype(float)
