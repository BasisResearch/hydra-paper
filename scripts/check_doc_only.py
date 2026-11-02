"""Fail if a Python file's code changed against a git revision, ignoring docstrings and comments.

    uv run python scripts/check_doc_only.py [--rev HEAD] FILE...

Compares the syntax tree with every docstring removed. Comments never reach the tree.
"""

import argparse
import ast
import subprocess
import sys


def _is_string_statement(stmt: ast.stmt) -> bool:
    return isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str)


def code_only(source: str) -> str:
    # every bare string statement is dropped: docstrings, and attribute docstrings after an assignment
    tree = ast.parse(source)
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.stmt):
            node.body = [stmt for stmt in body if not _is_string_statement(stmt)] or [ast.Pass()]
    return ast.dump(tree, include_attributes=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rev", default="HEAD")
    parser.add_argument("files", nargs="+")
    args = parser.parse_args()
    changed = []
    for path in args.files:
        before = subprocess.run(
            ["git", "show", f"{args.rev}:{path}"], capture_output=True, text=True, encoding="utf-8", check=True
        ).stdout
        with open(path, encoding="utf-8") as f:
            after = f.read()
        if code_only(before) != code_only(after):
            changed.append(path)
    for path in changed:
        print(f"code changed: {path}")
    if not changed:
        print(f"{len(args.files)} files: docstrings and comments only")
    return 1 if changed else 0


if __name__ == "__main__":
    sys.exit(main())
