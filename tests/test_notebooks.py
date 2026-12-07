"""Every code cell of every notebook must at least compile (catches SyntaxErrors before Colab does).

IPython-only lines (`!shell`, `%magic`) are blanked first, because they are not Python.
"""

import json
from pathlib import Path

import pytest

NOTEBOOKS = sorted(Path("notebooks").glob("*.ipynb"))


def code_cells(path: Path):
    nb = json.loads(path.read_text())
    for index, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            lines = cell["source"] if isinstance(cell["source"], list) else cell["source"].splitlines(True)
            yield index, "".join("\n" if line.lstrip().startswith(("!", "%")) else line for line in lines)


@pytest.mark.parametrize("path", NOTEBOOKS, ids=[p.name for p in NOTEBOOKS])
def test_every_code_cell_compiles(path):
    for index, source in code_cells(path):
        try:
            compile(source, f"{path.name} cell {index}", "exec")
        except SyntaxError as err:
            pytest.fail(f"{path.name} cell {index}, line {err.lineno}: {err.msg}")


def test_notebooks_carry_the_disclaimer():
    for path in NOTEBOOKS:
        assert "not a medical device" in path.read_text(), path.name
