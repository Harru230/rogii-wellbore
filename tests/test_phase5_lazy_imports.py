"""Static guard against missing lazy `import torch` in Phase 5 helpers.

`torch`/`timm` are optional on CPU-only hosts, so every module keeps them
inside functions. A helper that uses `torch.sigmoid` without its own import
only fails on the GPU box, inside a long run - exactly how `_focal_bce` broke.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

FILES = (
    "src/window_query_segmenter.py",
    "src/phase5_infer.py",
    "src/phase5_streams.py",
    "scripts/train_phase5_query_inst.py",
    "scripts/infer_phase5_full_well.py",
    "scripts/train_phase5_fusion_ranker.py",
    "scripts/phase5_selftrain.py",
    "scripts/audit_phase5_eval_sub_parity.py",
    "scripts/kaggle_sub_phase5.py",
)
# Names that are (or must be) imported lazily; `torch` missing is the real bug.
WATCHED = {"torch", "timm", "cv2", "pd", "ortools"}


def _imported_names(node: ast.AST) -> set[str]:
    """Imports visible in `node`'s own scope, ignoring nested defs/classes."""
    names: set[str] = set()

    def visit(n: ast.AST) -> None:
        if n is not node and isinstance(
            n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
        ):
            return
        if isinstance(n, ast.Import):
            for a in n.names:
                names.add((a.asname or a.name).split(".")[0])
        elif isinstance(n, ast.ImportFrom):
            for a in n.names:
                names.add(a.asname or a.name)
        for child in ast.iter_child_nodes(n):
            visit(child)

    visit(node)
    return names


def _missing(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    bad: list[str] = []

    def walk(node: ast.AST, outer: set[str]) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                scope = outer | _imported_names(child)
                used = {
                    n.value.id
                    for n in ast.walk(child)
                    if isinstance(n, ast.Attribute)
                    and isinstance(n.value, ast.Name)
                    and n.value.id in WATCHED
                }
                for name in sorted(used - scope):
                    bad.append(f"{path.name}:{child.lineno} {child.name}() uses `{name}` without import")
                walk(child, scope)
            else:
                walk(child, outer)

    walk(tree, _imported_names(tree))
    return bad


@pytest.mark.parametrize("rel", FILES)
def test_phase5_module_imports_are_self_contained(rel: str) -> None:
    path = REPO_ROOT / rel
    if not path.is_file():
        pytest.skip(f"{rel} not present")
    assert _missing(path) == []
