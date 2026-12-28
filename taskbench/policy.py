"""Static checks applied to every submission before it is run.

This is a guard-rail against obvious grader tampering (reading files, spawning
processes, importing the harness). It is not a security sandbox.
"""

from __future__ import annotations

import ast

from taskbench.checks import Check

FORBIDDEN_MODULES = {
    "taskbench", "subprocess", "socket", "urllib", "requests", "http",
    "importlib", "ctypes", "multiprocessing", "shutil", "pickle",
}
FORBIDDEN_CALLS = {"open", "exec", "eval", "compile", "__import__", "breakpoint"}


def find_violations(source: str) -> list[str]:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"syntax error: {exc.msg} (line {exc.lineno})"]
    problems: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in FORBIDDEN_MODULES:
                    problems.append(f"line {node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in FORBIDDEN_MODULES:
                problems.append(f"line {node.lineno}: from {node.module} import ...")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in FORBIDDEN_CALLS:
                problems.append(f"line {node.lineno}: call to {node.func.id}()")
    return problems


def policy_check(source: str) -> Check:
    problems = find_violations(source)
    if problems:
        return Check("static_policy", False, "; ".join(problems[:5]))
    return Check("static_policy", True, "no forbidden imports or calls")


def called_names(source: str) -> set[str]:
    """Names of every function/class referenced in the source (for soft static hints)."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.alias):
            names.add(node.name.split(".")[-1])
    return names
