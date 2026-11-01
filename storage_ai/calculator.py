"""Bounded arithmetic evaluation; no Python eval, attributes, imports or execution."""

import ast
import math
import operator

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
       ast.Mod: operator.mod, ast.Pow: operator.pow}
FUNCTIONS = {"sqrt": math.sqrt, "abs": abs, "round": round,
             "min": min, "max": max, "log": math.log, "sin": math.sin, "cos": math.cos}
CONSTANTS = {"pi": math.pi, "e": math.e}


def calculate(expression: str):
    if len(expression) > 256:
        raise ValueError("Expression exceeds 256 characters")
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, RecursionError) as exc:
        raise ValueError("Invalid arithmetic expression") from exc
    if sum(1 for _ in ast.walk(tree)) > 64:
        raise ValueError("Expression is too complex")

    def visit(node):
        if isinstance(node, ast.Expression):
            result = visit(node.body)
        elif isinstance(node, ast.Constant) and type(node.value) in (int, float):
            result = node.value
            if abs(result) > 1e12:
                raise ValueError("Numeric literal exceeds 1e12")
        elif isinstance(node, ast.Name) and node.id in CONSTANTS:
            result = CONSTANTS[node.id]
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            result = visit(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        elif isinstance(node, ast.BinOp) and type(node.op) in OPS:
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 12:
                raise ValueError("Exponent magnitude must be at most 12")
            result = OPS[type(node.op)](left, right)
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
              and node.func.id in FUNCTIONS and not node.keywords and 1 <= len(node.args) <= 8):
            result = FUNCTIONS[node.func.id](*(visit(arg) for arg in node.args))
        else:
            raise ValueError("Only arithmetic and approved numeric functions are supported")
        if type(result) not in (int, float) or not math.isfinite(result) or abs(result) > 1e100:
            raise ValueError("Result is not a bounded real number")
        return result

    try:
        return visit(tree)
    except (ArithmeticError, TypeError) as exc:
        raise ValueError(f"Calculation failed: {exc}") from exc
