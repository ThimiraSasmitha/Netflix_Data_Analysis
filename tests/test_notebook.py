"""
Static checks for notebooks/netflix_analysis.ipynb.

They do not run the notebook (that needs a Jupyter kernel); they make sure it is
valid, that every code cell is syntactically correct, and that everything it
imports from the project still exists, so renaming a function in analysis.py
cannot silently break the notebook.
"""