"""
Adds blocks to a finished chapter without touching the rest of it.
Running a script twice gives the same file: blocks with the same id are replaced.
"""
import glob
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from chapter_kit import *  # noqa: E402,F401,F403
from chapter_kit import ROOT, coding, json, maths, practices, run  # noqa: E402


class Chapter:
    def __init__(self, module, slug):
        self.path = glob.glob(os.path.join(ROOT, "src/content/modules", module, "chapters", slug + ".json"))[0]
        self.data = json.load(open(self.path, encoding="utf-8"))
        s = self.data["stages"]
        self.understand, self.reinforce = s["understand"]["blocks"], s["reinforce"]["blocks"]
        self.tabs, self.quiz, self.apply = s["practice"]["tabs"], s["quiz"]["questions"], s.get("apply")

    def block(self, id):
        return next(b for b in self.understand + self.reinforce if b["id"] == id)

    def after(self, id, *blocks):
        """Puts blocks behind the block `id`. `id` can also be one of the new ones."""
        stage = self.reinforce if id.startswith("r-") else self.understand
        for b in blocks:
            stage[:] = [x for x in stage if x["id"] != b["id"]]
            stage.insert(next(i for i, x in enumerate(stage) if x["id"] == id) + 1, b)
            id = b["id"]

    def remove(self, *ids):
        for stage in (self.understand, self.reinforce):
            stage[:] = [b for b in stage if b["id"] not in ids]

    def label(self, names):
        for id, text in names.items():
            self.block(id)["data"]["label"] = text

    def edit(self, id, old, new):
        """Changes a piece of text in one block. Does nothing if it has already been changed."""
        text = json.dumps(self.block(id), ensure_ascii=False)
        a, b = (json.dumps(t, ensure_ascii=False)[1:-1] for t in (old, new))
        if b and b in text:
            return
        assert text.count(a) == 1, (id, old, text.count(a))
        stage = self.reinforce if id.startswith("r-") else self.understand
        stage[next(i for i, x in enumerate(stage) if x["id"] == id)] = json.loads(text.replace(a, b))

    def _add(self, old, new, prefix, keep):
        old[:] = old[:keep] + [{**q, "id": f"{prefix}{i}"} for i, q in enumerate(new, keep + 1)]

    def practices(self, items, keep):
        self._add(self.data["stages"]["reinforce"]["practices"], practices(items), "r-p", keep)

    def maths(self, items, keep):
        self._add(self.tabs["math"]["questions"], maths(items), "pm-", keep)

    def coding(self, items, keep):
        self._add(self.tabs["coding"]["questions"], coding(items), "pc-", keep)

    def glossary(self, *terms):
        g = self.data["glossary"]
        for t in terms:
            g[:] = [x for x in g if x["term"] != t[0]] + [dict(zip(("term", "definition", "latex"), t))]

    def save(self):
        def prose(o, key=""):
            if isinstance(o, dict):
                return {k: prose(v, k) for k, v in o.items()}
            if isinstance(o, list):
                return [prose(v, key) for v in o]
            if isinstance(o, str) and key not in ("code", "initialCode", "solution", "tests", "expectedOutput", "expected"):
                return o.replace('\\"', '"')
            return o
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(prose(self.data), f, indent=2, ensure_ascii=False)
            f.write("\n")
        print("wrote", os.path.relpath(self.path, ROOT))


def pc(v, digits=0):
    """0.853 -> 85%, for tables"""
    return f"{100 * v:.{digits}f}%"


def tex(v, digits=0):
    """0.853 -> $85\\%$, for running text"""
    return f"${100 * v:.{digits}f}\\%$"
