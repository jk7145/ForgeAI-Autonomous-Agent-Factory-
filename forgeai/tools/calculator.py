"""
ForgeAI Tool: Safe Calculator
AST-based math expression evaluator – no eval(), no exec().
Supports: +, -, *, /, //, **, %, parentheses, common math functions.
"""
from __future__ import annotations

import ast
import math
import operator
from typing import Union

# Allowed operators
_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

# Allowed math functions (safe subset)
_SAFE_FUNCS = {
    "abs": abs,
    "round": round,
    "sqrt": math.sqrt,
    "ceil": math.ceil,
    "floor": math.floor,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "pi": math.pi,
    "e": math.e,
    "pow": math.pow,
    "min": min,
    "max": max,
    "sum": sum,
}


def _safe_eval(node):
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    elif isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, complex)):
            return node.value
        raise ValueError(f"Unsupported constant: {node.value!r}")
    elif isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in _OPS:
            raise ValueError(f"Unsupported operator: {op_type.__name__}")
        left = _safe_eval(node.left)
        right = _safe_eval(node.right)
        return _OPS[op_type](left, right)
    elif isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in _OPS:
            raise ValueError(f"Unsupported unary operator: {op_type.__name__}")
        return _OPS[op_type](_safe_eval(node.operand))
    elif isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Only simple function calls are allowed")
        func_name = node.func.id
        if func_name not in _SAFE_FUNCS:
            raise ValueError(f"Function not allowed: {func_name}")
        args = [_safe_eval(a) for a in node.args]
        return _SAFE_FUNCS[func_name](*args)
    elif isinstance(node, ast.Name):
        if node.id in _SAFE_FUNCS:
            return _SAFE_FUNCS[node.id]
        raise ValueError(f"Undefined name: {node.id!r}")
    else:
        raise ValueError(f"Unsupported AST node: {type(node).__name__}")


def calculate(expression: str) -> dict:
    """
    Safely evaluate a mathematical expression.

    Args:
        expression: A math expression string, e.g. "2 * (3 + 4) / sqrt(49)"

    Returns:
        dict with 'expression', 'result', and optionally 'error'
    """
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _safe_eval(tree)
        return {
            "expression": expression,
            "result": result,
            "formatted": f"{expression} = {result}",
        }
    except ZeroDivisionError:
        return {"expression": expression, "error": "Division by zero"}
    except Exception as e:
        return {"expression": expression, "error": str(e)}


TOOL_SCHEMA = {
    "name": "calculator",
    "description": (
        "Safely evaluates a mathematical expression. Use for arithmetic, "
        "unit conversions, pricing calculations, percentages, or any numeric computation. "
        "Supports: +, -, *, /, **, %, sqrt(), abs(), round(), log(), sin(), cos(), etc."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "A mathematical expression to evaluate, e.g. '2 * (3.5 + 1.5)' or 'sqrt(144)'",
            }
        },
        "required": ["expression"],
    },
    "handler": calculate,
}
