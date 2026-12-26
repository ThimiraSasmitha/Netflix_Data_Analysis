"""
Static checks for notebooks/netflix_analysis.ipynb.

They do not run the notebook (that needs a Jupyter kernel); they make sure it is
valid, that every code cell is syntactically correct, and that everything it
imports from the project still exists, so renaming a function in analysis.py
cannot silently break the notebook.
"""

import ast
import importlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "notebooks" / "netflix_analysis.ipynb"


@pytest.fixture(scope="module")

def notebook() -> dict:
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))

def _source(cell: dict) -> str:
    source = cell["source"]
    return source if isinstance(source, str) else "".join(source)

def _code_cells(notebook: dict) -> list[str]:
    return [_source(cell) for cell in notebook["cells"] if cell["cell_type"] == "code"]

def test_notebook_is_valid_nbformat_4_and_starts_with_a_title(notebook):
    assert notebook["nbformat"] == 4
    assert notebook["cells"][0]["cell_type"] == "markdown"
    assert _source(notebook["cells"][0]).startswith("# ")

def test_every_code_cell_is_valid_python(notebook):
    cells = _code_cells(notebook)
    assert len(cells) >= 15
    for number, source in enumerate(cells, start=1):
        try:
            ast.parse(source)
        except SyntaxError as err:  # pragma: no cover - only on failure
            pytest.fail(f"code cell {number} is not valid Python: {err}\n{source[:200]}")

def test_everything_imported_from_the_project_exists(notebook):
    project_modules = {path.stem for path in ROOT.glob("*.py")}
    checked = 0

    for source in _code_cells(notebook):
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.ImportFrom) and node.module in project_modules:
                module = importlib.import_module(node.module)
                for alias in node.names:
                    assert hasattr(module, alias.name), f"{node.module}.{alias.name} no longer exists"
                    checked += 1

    assert checked >= 15  # the notebook really does reuse the project's code

def test_notebook_does_not_import_the_chart_saving_module(notebook):
    # visualizations.py switches matplotlib to a file-only backend, which would stop charts showing inline
    assert not any("import visualizations" in s or "from visualizations" in s for s in _code_cells(notebook))
