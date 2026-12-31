"""
For chapters whose code runs in a notebook (PyTorch, JAX): the same script writes the page AND the notebook,
so that both always show the same code. Every output on the page comes from a real run.

    nb = Notebook("c3-1-tensors-and-autograd", title, intro)
    nb.code(id, title, code, ask)      -> a notebook-code block for the page, and a cell in the notebook
    nb.text(markdown)                  -> only in the notebook
    nb.problem(title, text, starter, solution, check)   -> a cell to fill in, and a cell that prints a check number
    nb.save()
"""
import contextlib
import io
import json
import os

from chapter_kit import ROOT

HELPER = '''def show_result(check):
    """Runs a check. If everything is right, it prints the number that you type on the page."""
    try:
        number = check()
    except Exception as e:
        print("Not yet:", e if isinstance(e, AssertionError) and str(e) else f"{type(e).__name__}: {e}")
    else:
        print("All right! Your check number:", number)'''


class Notebook:
    def __init__(self, name, title, intro, setup):
        self.file, self.cells, self.n, self.names = f"notebooks/{name}.ipynb", [], 0, {}
        self.solved = {}                       # the names after the lesson cells and the solutions
        self.text(f"# {title}\n\n{intro.strip()}")
        self._cell(setup + "\n\n" + HELPER)
        self._run(setup + "\n\n" + HELPER, self.names)

    def _run(self, code, names):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(compile(code, "<notebook>", "exec"), names)
        return buf.getvalue().rstrip("\n")

    def _cell(self, code):
        self.cells.append({"cell_type": "code", "execution_count": None, "id": f"cell-{len(self.cells)}", "metadata": {}, "outputs": [], "source": code.splitlines(True)})

    def text(self, markdown):
        self.cells.append({"cell_type": "markdown", "id": f"cell-{len(self.cells)}", "metadata": {}, "source": markdown.strip().splitlines(True)})

    def code(self, id, title, code, ask):
        """Each lesson cell must also work alone, after the first cell. So it runs in a fresh copy of the names."""
        self.n += 1
        out = self._run(code, dict(self.names))
        assert out, f"{id} prints nothing"
        print(f"--- {id}\n{out}")
        self.text(f"### Cell {self.n}: {title}\n\n{ask} Decide first, and then run the cell.")
        self._cell(code)
        return {"id": id, "type": "notebook-code", "title": title, "data": {"code": code, "output": out, "notebook": self.file, "cell": str(self.n), "ask": ask}}

    def problem(self, title, text, starter, solution, check):
        """`check` is the source of a function check() that returns the check number. Returns that number."""
        names = dict(self.names) | self.solved
        cell = check + "\n\nshow_result(check)"
        self._run(starter, empty := dict(names))
        said = self._run(cell, empty)
        assert said.startswith("Not yet:"), (title, "the starter must not pass", said)
        self._run(solution, names)
        said = self._run(cell, names)
        assert "check number:" in said, (title, said)
        for k, v in names.items():
            if k not in self.names and k != "check":
                self.solved[k] = v
        self.text(f"### {title}\n\n{text.strip()}")
        self._cell(starter)
        self._cell("# Run this cell to check your solution. You don't need to change anything here.\n" + cell)
        number = said.split(": ")[-1]
        print(f"--- {title}: {number}")
        return number

    def save(self):
        out = os.path.join(ROOT, self.file)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        for c in self.cells:
            if c["source"]:
                c["source"][-1] = c["source"][-1].rstrip("\n")
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"cells": self.cells, "metadata": {"colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}, f, indent=1, ensure_ascii=False)
            f.write("\n")
        print("wrote", self.file)


def number_apply(instruction, numbers, titles, file):
    """An Apply stage that is solved in the notebook. The page only asks for the check numbers."""
    import hashlib

    names = [f"check_{i}" for i in range(1, len(numbers) + 1)]
    code = "# Solve the milestones in the notebook. Each one prints a check number at the end.\n# Type the numbers here instead of None, and run the tests.\n" + "\n".join(f"{n} = None" for n in names) + "\n"
    tests = []
    for i, (n, v) in enumerate(zip(names, numbers), 1):
        key = hashlib.sha256(f"{file}-{n}-{v}".encode()).hexdigest()[:16]
        tests.append(f"import hashlib\nassert {n} is not None, 'Solve milestone {i} in the notebook, and type its check number here'\nassert hashlib.sha256(f'{file}-{n}-{{{n}}}'.encode()).hexdigest()[:16] == '{key}', 'That is not the check number of milestone {i}. Is the last line of the check cell \"All right!\"?'")
    solution = "\n".join(f"{n} = {v}" for n, v in zip(names, numbers)) + "\n"
    return {"instruction": instruction.strip(), "initialCode": code, "tests": "\n".join(tests),
            "milestones": [{"id": f"m{i}", "title": a, "description": b, "tests": t} for i, ((a, b), t) in enumerate(zip(titles, tests), 1)]}, solution
