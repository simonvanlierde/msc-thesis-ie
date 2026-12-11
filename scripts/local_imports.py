"""Find the repository modules a pipeline script or notebook imports.

The Snakefile declares these files as inputs, so editing a module re-runs only the rules whose
scripts reach it. Paths resolve against the working directory (the repository root under Snakemake).
"""

from __future__ import annotations

import ast
import json
from functools import cache
from pathlib import Path

# Calls that load a module by a runtime name, which a static walk cannot follow.
DYNAMIC_LOADERS = frozenset({"__import__", "import_module", "run_module", "run_path"})


def _source(path: Path) -> str:
    if path.suffix != ".ipynb":
        return path.read_text()
    cells = json.loads(path.read_text())["cells"]
    lines = [line for cell in cells if cell["cell_type"] == "code" for line in "".join(cell["source"]).splitlines()]
    if any(line.lstrip().startswith("%run") for line in lines):
        msg = f"{path}: %run loads a file this walk cannot follow; import it instead"
        raise ValueError(msg)
    # Drop the other IPython magics and shell escapes, which are not Python syntax.
    return "\n".join(line for line in lines if not line.lstrip().startswith(("%", "!")))


def _module_files(root: Path, name: str) -> list[Path]:
    """Return the local files that importing ``name`` executes: each package __init__ and the module."""
    parts = name.split(".")
    bases = [Path(*parts[:depth]) for depth in range(1, len(parts) + 1)]
    return [
        candidate
        for base in bases
        for candidate in (base / "__init__.py", base.with_suffix(".py"))
        if (root / candidate).is_file()
    ]


def _imported_names(path: Path, tree: ast.AST) -> list[str]:
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            function = node.func
            called = function.attr if isinstance(function, ast.Attribute) else getattr(function, "id", None)
            if called in DYNAMIC_LOADERS:
                msg = f"{path}:{node.lineno}: {called}() loads a module this walk cannot follow; import it instead"
                raise ValueError(msg)
        elif isinstance(node, ast.Import):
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


@cache
def _direct_imports(root: Path, path: Path) -> tuple[Path, ...]:
    """Return the local files ``path`` imports itself, resolved against ``root``.

    Cached for the life of the process, which is one workflow parse: cities.smk parses the
    Snakefile once per city, and each rule walks overlapping modules.
    """
    names = _imported_names(path, ast.parse(_source(root / path), filename=str(path)))
    return tuple(module for name in names for module in _module_files(root, name))


def local_imports(*entry_points: str) -> list[str]:
    """Return the sorted repository files the entry points import, directly or transitively.

    The entry points themselves are left out unless one imports another. A missing entry point
    adds nothing: the rule that runs it declares it as an input, so Snakemake reports it there
    instead of failing to parse the whole workflow.
    """
    return list(_closure(Path.cwd(), entry_points))


@cache
def _closure(root: Path, entry_points: tuple[str, ...]) -> tuple[str, ...]:
    entries = [Path(entry) for entry in entry_points if (root / entry).is_file()]
    # Rules run scripts with `python -m`, which also executes each enclosing package's __init__.
    packages = {
        module
        for entry in entries
        if entry.suffix == ".py"
        for module in _module_files(root, ".".join(entry.with_suffix("").parts))
        if module != entry
    }
    seen = set(packages)
    pending = [*entries, *packages]
    while pending:
        for module in _direct_imports(root, pending.pop()):
            if module not in seen:
                seen.add(module)
                pending.append(module)
    return tuple(sorted(str(path) for path in seen))
