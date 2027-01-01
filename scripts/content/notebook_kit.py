"""
For chapters whose code runs in a notebook (PyTorch, JAX): the same script writes the page AND the notebook,
so that both always show the same code. Every output on the page comes from a real run.

    nb = Notebook("c3-1-tensors-and-autograd", title, intro)
    nb.code(id, title, code, ask)      -> a notebook-code block for the page, and a cell in the notebook
    nb.text(markdown)                  -> only in the notebook
    nb.problem(title, text, starter, solution, check)   -> a cell to fill in, and a cell that prints an output: a
                                                            sentence, a small picture, a result ... The learner pastes it on the page
    nb.save()
"""
import contextlib
import io
import json
import os

from chapter_kit import ROOT

HELPER = '''def show_result(check):
    """Runs the tests. If everything is right, it prints an output. Copy this output to the page."""
    try:
        output = check()
    except Exception as e:
        print("Not yet:", e if isinstance(e, AssertionError) and str(e) else f"{type(e).__name__}: {e}")
    else:
        print("All right! Copy this output to the page:")
        print(output)'''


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
        """`check` is the source of a function check() that returns the output as a text. Returns that text."""
        names = dict(self.names) | self.solved
        cell = check + "\n\nshow_result(check)"
        self._run(starter, empty := dict(names))
        said = self._run(cell, empty)
        assert said.startswith("Not yet:"), (title, "the starter must not pass", said)
        self._run(solution, names)
        said = self._run(cell, names)
        said = said[said.find("All right!"):]          # the check may print something nice before it
        assert said.startswith("All right!"), (title, said)
        for k, v in names.items():
            if k not in self.names and k != "check":
                self.solved[k] = v
        self.text(f"### {title}\n\n{text.strip()}")
        self._cell(starter)
        self._cell("# Run this cell to check your solution. You don't need to change anything here.\n" + cell)
        output = said.split("\n", 1)[1]
        print(f"--- {title}:\n{output}")
        return output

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


CLEAN = "' '.join(str({}).split('to the page:')[-1].lower().split())"


def output_test(name, expected, where):
    """A test that compares a pasted output. Spaces, line breaks and capital letters don't matter."""
    import hashlib

    clean = lambda t: " ".join(t.split("to the page:")[-1].lower().split())
    key = hashlib.sha256(clean(expected).encode()).hexdigest()[:16]
    return (f"import hashlib\n_text = {CLEAN.format(name)}\nassert _text, 'Solve {where} in the notebook, and paste its output between the quotes'\n"
            f"assert hashlib.sha256(_text.encode()).hexdigest()[:16] == '{key}', 'This is not the output of {where}. Copy everything below the line that begins with All right!'")


def output_question(instruction, expected, where, hints):
    """A question for the coding tab: solved in the notebook, and the output is pasted here. For chapter_kit.coding()."""
    form = '# Paste the output of the notebook between the quotes\noutput = """{}"""\nprint(output)'
    return (instruction, form.format(""), form.format("\n" + expected + "\n"), output_test("output", expected, where), hints)


def output_apply(instruction, outputs, titles):
    """An Apply stage that is solved in the notebook. The page compares the pasted outputs."""
    names = [f"output_{i}" for i in range(1, len(outputs) + 1)]
    code = "# Solve the milestones in the notebook. When the tests pass, each one prints an output.\n# Paste the three outputs between the quotes, and run the tests.\n" + "\n\n".join(f'{n} = """\n"""' for n in names) + "\n"
    tests = [output_test(n, v, f"milestone {i}") for i, (n, v) in enumerate(zip(names, outputs), 1)]
    solution = "\n\n".join(f'{n} = """\n{v}\n"""' for n, v in zip(names, outputs)) + "\n"
    return {"instruction": instruction.strip(), "initialCode": code, "tests": "\n".join(tests),
            "milestones": [{"id": f"m{i}", "title": a, "description": b, "tests": t} for i, ((a, b), t) in enumerate(zip(titles, tests), 1)]}, solution
