"""Find the repository modules a pipeline script or notebook imports.

The Snakefile declares these files as inputs, so editing a module re-runs only the rules whose
scripts reach it. Paths resolve against the working directory (the repository root under Snakemake).
"""

from __future__ import annotations

import ast
import json
from pathlib import Path


def _source(path: Path) -> str:
    if path.suffix != ".ipynb":
        return path.read_text()
    cells = json.loads(path.read_text())["cells"]
    # Drop IPython magics and shell escapes, which are not Python syntax.
    return "\n".join(
        line
        for cell in cells
        if cell["cell_type"] == "code"
        for line in "".join(cell["source"]).splitlines()
        if not line.lstrip().startswith(("%", "!"))
    )


def _module_files(name: str) -> list[Path]:
    """Return the local files that importing ``name`` executes: each package __init__ and the module."""
    parts = name.split(".")
    bases = [Path(*parts[:depth]) for depth in range(1, len(parts) + 1)]
    return [
        candidate
        for base in bases
        for candidate in (base / "__init__.py", base.with_suffix(".py"))
        if candidate.is_file()
    ]


def _imported_names(path: Path, tree: ast.AST) -> list[str]:
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                package = Path(*path.parent.parts[: len(path.parent.parts) - node.level + 1])
                module = ".".join([*package.parts, *(node.module or "").split(".")]).rstrip(".")
            else:
                module = node.module or ""
            names.append(module)
            # `from package import module` imports a submodule when one exists.
            names.extend(f"{module}.{alias.name}" for alias in node.names)
    return names


def local_imports(*entry_points: str) -> list[str]:
    """Return the sorted repository files the entry points import, directly or transitively.

    The entry points themselves are left out unless one imports another. A missing entry point
    adds nothing: the rule that runs it declares it as an input, so Snakemake reports it there
    instead of failing to parse the whole workflow.
    """
    seen: set[Path] = set()
    pending = [Path(entry) for entry in entry_points if Path(entry).is_file()]
    while pending:
        path = pending.pop()
        for name in _imported_names(path, ast.parse(_source(path), filename=str(path))):
            for module in _module_files(name):
                if module not in seen:
                    seen.add(module)
                    pending.append(module)
    return sorted(str(path) for path in seen)
