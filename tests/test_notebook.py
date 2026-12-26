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

