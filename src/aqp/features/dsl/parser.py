"""Safe parser: Python ``ast`` + strict whitelist -> immutable ``Node`` tree.

We never ``eval``/``exec`` anything. Only the node types below are accepted, so an
LLM-proposed string can at worst be rejected with an actionable message.
"""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass

from aqp.core.errors import DSLError, LookAheadError
from aqp.features.dsl.operators import (
    BINARY_OPS,
    MAX_WINDOW,
    MIN_WINDOW,
    UNARY_OPS,
    Op,
    get_registry,
    op_names,
)

MAX_DEPTH = 12
MAX_NODES = 60
MAX_EXPR_CHARS = 2000

ALIASES: dict[str, tuple[str, ...]] = {"market_cap": ("close", "shares_outstanding")}
DERIVED_LOOKBACK: dict[str, int] = {"ret_1d": 1}


class DSLLookAheadError(DSLError, LookAheadError):
    """A window/lag that would reference future data (e.g. ``delay(x, -1)``)."""


@dataclass(frozen=True)
class Node:
    """Base class of the expression tree."""


@dataclass(frozen=True)
class Num(Node):
    value: float
    is_int: bool


@dataclass(frozen=True)
class FieldRef(Node):
    name: str


@dataclass(frozen=True)
class Unary(Node):
    op: str
    operand: Node


@dataclass(frozen=True)
class Bin(Node):
    op: str
    left: Node
    right: Node


@dataclass(frozen=True)
class Call(Node):
    op: str
    args: tuple[Node, ...]


_FRIENDLY: dict[type, str] = {
    ast.Attribute: "attribute access ('a.b')",
    ast.Subscript: "subscript/indexing ('a[i]')",
    ast.Lambda: "lambda",
    ast.Compare: "comparison operators",
    ast.BoolOp: "boolean operators (and/or)",
    ast.IfExp: "conditional expressions (a if c else b)",
    ast.List: "list literals",
    ast.Tuple: "tuple literals",
    ast.Dict: "dict literals",
    ast.Set: "set literals",
    ast.ListComp: "comprehensions",
    ast.GeneratorExp: "comprehensions",
    ast.SetComp: "comprehensions",
    ast.DictComp: "comprehensions",
    ast.Starred: "starred arguments",
    ast.JoinedStr: "f-strings",
    ast.NamedExpr: "assignment expressions",
    ast.Await: "await",
    ast.Yield: "yield",
}


def _valid_ops_hint() -> str:
    return (
        f"Valid operators: {', '.join(op_names())}. "
        f"Valid arithmetic: {' '.join(BINARY_OPS)} (binary), unary - and +."
    )


def parse(expr: str) -> Node:
    """Parse and structurally validate ``expr``. Field availability is checked later."""
    if not isinstance(expr, str) or not expr.strip():
        raise DSLError("Expression is empty. " + _valid_ops_hint())
    if len(expr) > MAX_EXPR_CHARS:
        raise DSLError(f"Expression too long ({len(expr)} chars; max {MAX_EXPR_CHARS}).")
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as exc:
        raise DSLError(
            f"Syntax error in expression: {exc.msg} (offset {exc.offset}). "
            "Use only function calls like rank(ts_mean(volume, 20)), numbers, fields and "
            "+ - * /. " + _valid_ops_hint()
        ) from exc
    except (RecursionError, MemoryError, ValueError) as exc:
        raise DSLError(f"Expression cannot be parsed or is nested too deeply: {exc}") from exc
    node = _convert(tree.body, 1)
    n = count_nodes(node)
    if n > MAX_NODES:
        raise DSLError(f"Expression has {n} nodes; the maximum is {MAX_NODES}. Simplify it.")
    return node


def _convert(node: ast.AST, depth: int) -> Node:
    if depth > MAX_DEPTH:
        raise DSLError(f"Expression is nested too deeply (max depth {MAX_DEPTH}). Simplify it.")
    if isinstance(node, ast.Constant):
        v = node.value
        if isinstance(v, bool) or not isinstance(v, int | float):
            raise DSLError(
                f"Literal {v!r} is not allowed: only numeric literals are accepted "
                "(no strings, booleans or None)."
            )
        if not math.isfinite(v):
            raise DSLError("Numeric literals must be finite.")
        return Num(float(v), isinstance(v, int))
    if isinstance(node, ast.Name):
        if node.id in get_registry():
            raise DSLError(
                f"'{node.id}' is an operator, not a field; call it like {node.id}(...). "
                f"Signature: {get_registry()[node.id].signature}"
            )
        return FieldRef(node.id)
    if isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, ast.USub | ast.UAdd):
            raise DSLError(f"Unary operator {type(node.op).__name__} is not allowed. "
                           f"Allowed unary operators: {', '.join(UNARY_OPS)}.")
        operand = _convert(node.operand, depth + 1)
        sym = "-" if isinstance(node.op, ast.USub) else "+"
        if isinstance(operand, Num):  # fold literals: -1 is a number, not an expression
            return Num(-operand.value if sym == "-" else operand.value, operand.is_int)
        return Unary(sym, operand)
    if isinstance(node, ast.BinOp):
        sym_map = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}
        bsym = sym_map.get(type(node.op))
        if bsym is None:
            hint = " Use x * x instead of x ** 2." if isinstance(node.op, ast.Pow) else ""
            raise DSLError(
                f"Binary operator {type(node.op).__name__} is not allowed. "
                f"Allowed: {' '.join(BINARY_OPS)}.{hint}"
            )
        return Bin(bsym, _convert(node.left, depth + 1), _convert(node.right, depth + 1))
    if isinstance(node, ast.Call):
        return _convert_call(node, depth)
    friendly = _FRIENDLY.get(type(node), type(node).__name__)
    raise DSLError(
        f"{friendly} is not allowed in factor expressions. "
        "Only numbers, field names, + - * / and calls to whitelisted operators. "
        + _valid_ops_hint()
    )


def _convert_call(node: ast.Call, depth: int) -> Node:
    if not isinstance(node.func, ast.Name):
        raise DSLError(
            "Only calls of the form op(args) are allowed (no method calls or attribute "
            "access). " + _valid_ops_hint()
        )
    name = node.func.id
    registry = get_registry()
    if name not in registry:
        raise DSLError(f"Unknown operator '{name}'. " + _valid_ops_hint())
    if node.keywords:
        raise DSLError(f"{name}: keyword arguments are not supported; pass arguments "
                       f"positionally. Signature: {registry[name].signature}")
    op = registry[name]
    n_args = len(node.args)
    if not (op.min_args <= n_args <= len(op.params)):
        raise DSLError(
            f"{name} takes {_arity_text(op)} argument(s) but got {n_args}. "
            f"Signature: {op.signature} -- {op.doc}"
        )
    args = tuple(_convert(a, depth + 1) for a in node.args)
    for param, arg in zip(op.params, args, strict=False):
        if param.kind == "window":
            _check_window(op, param.name, arg)
        elif param.kind == "number" and not isinstance(arg, Num):
            raise DSLError(f"{name}: argument '{param.name}' must be a numeric literal.")
    return Call(name, args)


def _arity_text(op: Op) -> str:
    lo, hi = op.min_args, len(op.params)
    return str(lo) if lo == hi else f"{lo} to {hi}"


def _check_window(op: Op, pname: str, arg: Node) -> None:
    if not isinstance(arg, Num) or not arg.is_int:
        raise DSLError(
            f"{op.name}: '{pname}' must be an integer literal between {MIN_WINDOW} and "
            f"{MAX_WINDOW} (e.g. {op.name}(..., 20)); expressions or floats are not allowed."
        )
    v = int(arg.value)
    if v < 0:
        raise DSLLookAheadError(
            f"{op.name}: negative '{pname}' ({v}) would reference future data (look-ahead). "
            f"Use a positive integer between {MIN_WINDOW} and {MAX_WINDOW}."
        )
    if not (MIN_WINDOW <= v <= MAX_WINDOW):
        raise DSLError(
            f"{op.name}: '{pname}'={v} is out of range; it must be between "
            f"{MIN_WINDOW} and {MAX_WINDOW}."
        )


# ------------------------------------------------------------------- analysis
def count_nodes(node: Node) -> int:
    if isinstance(node, Unary):
        return 1 + count_nodes(node.operand)
    if isinstance(node, Bin):
        return 1 + count_nodes(node.left) + count_nodes(node.right)
    if isinstance(node, Call):
        return 1 + sum(count_nodes(a) for a in node.args)
    return 1


def tree_depth(node: Node) -> int:
    if isinstance(node, Unary):
        return 1 + tree_depth(node.operand)
    if isinstance(node, Bin):
        return 1 + max(tree_depth(node.left), tree_depth(node.right))
    if isinstance(node, Call):
        return 1 + max((tree_depth(a) for a in node.args), default=0)
    return 1


def to_string(node: Node) -> str:
    """Canonical text form (round-trips through ``parse``)."""
    if isinstance(node, Num):
        return str(int(node.value)) if node.is_int else repr(node.value)
    if isinstance(node, FieldRef):
        return node.name
    if isinstance(node, Unary):
        return f"{node.op}({to_string(node.operand)})"
    if isinstance(node, Bin):
        return f"({to_string(node.left)} {node.op} {to_string(node.right)})"
    if isinstance(node, Call):
        return f"{node.op}({', '.join(to_string(a) for a in node.args)})"
    raise DSLError(f"unknown node {node!r}")  # pragma: no cover


def lookback(node: Node) -> int:
    """Rows of history needed before the first valid value (warm-up)."""
    if isinstance(node, FieldRef):
        return max(
            [DERIVED_LOOKBACK.get(node.name, 0)]
            + [DERIVED_LOOKBACK.get(f, 0) for f in ALIASES.get(node.name, ())]
        )
    if isinstance(node, Unary):
        return lookback(node.operand)
    if isinstance(node, Bin):
        return max(lookback(node.left), lookback(node.right))
    if isinstance(node, Call):
        op = get_registry()[node.op]
        own = 0
        child = 0
        for param, arg in zip(op.params, node.args, strict=False):
            if param.kind == "window" and isinstance(arg, Num):
                own = op.lookback(int(arg.value))
            elif param.kind == "series":
                child = max(child, lookback(arg))
        return own + child
    return 0


def fields_used(node: Node) -> set[str]:
    if isinstance(node, FieldRef):
        return {node.name}
    if isinstance(node, Unary):
        return fields_used(node.operand)
    if isinstance(node, Bin):
        return fields_used(node.left) | fields_used(node.right)
    if isinstance(node, Call):
        out: set[str] = set()
        for a in node.args:
            out |= fields_used(a)
        return out
    return set()


def ops_used(node: Node) -> set[str]:
    if isinstance(node, Unary):
        return ops_used(node.operand)
    if isinstance(node, Bin):
        return ops_used(node.left) | ops_used(node.right)
    if isinstance(node, Call):
        out = {node.op}
        for a in node.args:
            out |= ops_used(a)
        return out
    return set()
