"""
Shared helpers for the chapter generators (used from B7 on), so that each generator contains only its lesson.
Usage in a generator:  sys.path.insert(0, <scripts/content>); from chapter_kit import *
"""
import contextlib
import io
import json
import math
import os
import warnings

warnings.simplefilter("ignore")
KIT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(KIT, "..", ".."))
PURPLE, ORANGE, GREY, BLUE, DARK = "#7B287D", "#E07A5F", "#94A3B8", "#3B82F6", "#330C2F"


def near(a, b, t=0.006):
    return abs(a - b) < t


def run(code):
    """Runs lesson code in an empty namespace and returns what it prints."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().rstrip("\n")


def build_trace(code, notes):
    ns, trace = {}, []
    for i, (src, note) in enumerate(zip(code.split("\n"), notes, strict=True), start=1):
        exec(src, ns)
        trace.append({"line": i, "note": note, "vars": {k: (v.copy() if isinstance(v, (list, dict)) else v) for k, v in ns.items() if k != "__builtins__"}})
    return trace


def trace_block(id, title, code, notes, predict):
    """`predict` is a list of (step from 0, variable). The answers come from the real run."""
    t = build_trace(code, notes)
    return {"id": id, "type": "code-trace", "title": title, "data": {"code": code, "trace": t, "predict": [{"atStep": s, "variable": v, "answer": str(t[s]["vars"][v])} for s, v in predict]}}


def runnable(id, title, code, packages=("numpy",)):
    out = run(code)
    print(f"--- {id}\n{out}")
    return {"id": id, "type": "runnable-code", "title": title, "data": {"code": code, "editable": True, "packages": list(packages), "expectedOutput": out}}


def story(title, content):
    return {"id": "u-story", "type": "story", "title": title, "content": content.strip()}


def callout(id, variant, label, body):
    return {"id": id, "type": "callout", "data": {"variant": variant, "label": label, "body": body.strip()}}


def worked(id, title, steps, insight, problem=None):
    """`problem` is the question, shown above the steps. Always give one in new chapters."""
    block = {"id": id, "type": "worked-example", "title": title, "data": [{"label": a, "content": b} for a, b in steps], "meta": {"insight": insight}}
    return {**block, "content": problem.strip()} if problem else block


def compare(id, title, headers, items):
    return {"id": id, "type": "comparison", "title": title, "data": {"headers": headers, "items": items}}


def viz(id, title, lens, data):
    return {"id": id, "type": "visualizer", "title": title, "data": {"lens": lens, "visualizerData": data}}


def predict(id, content, options, right, explanation):
    return {"id": id, "type": "prediction-prompt", "content": content, "data": {"options": options, "answer": options[right] + ".", "explanation": explanation}}


def quick(id, question, answer, explanation, tolerance=0.001):
    return {"id": id, "type": "quick-check", "data": {"question": question, "format": "numeric", "answer": answer, "tolerance": tolerance, "explanation": explanation}}


def fill(id, title, steps, explanation):
    """Each step is a text, or a pair (prompt, numeric answer)."""
    return {"id": id, "type": "fill-step", "title": title, "data": {"explanation": explanation, "steps": [
        {"content": s} if isinstance(s, str) else {"blank": True, "prompt": s[0], "format": "numeric", "answer": s[1]} for s in steps]}}


def pitfall(id, wrong, right):
    return {"id": id, "type": "pitfall", "meta": {"misconception": wrong, "correction": right}}


def counter(id, title, wrong, right):
    return {"id": id, "type": "counterexample", "title": title, "meta": {"misconception": wrong, "correction": right}}


def deeper(id, title, content):
    return {"id": id, "type": "go-deeper", "title": title, "data": {"level": "advanced"}, "content": content.strip()}


def case_study(content):
    return {"id": "u-ml", "type": "case-study", "title": "Why this matters in machine learning", "content": content.strip()}


def summary(points, formulas):
    return {"id": "u-summary", "type": "summary", "data": {"points": points, "formulas": formulas}}


def spot(title, lines, error, explanation, mode="math"):
    return {"id": "r-spot", "type": "spot-the-error", "title": title, "data": {"mode": mode, "lines": lines, "errorLine": error, "explanation": explanation}}


def matching(title, pairs, explanation):
    return {"id": "r-matching", "type": "matching", "title": title, "data": {"left": [a for a, _ in pairs], "right": [b for _, b in pairs], "correctPairs": [[i, i] for i in range(len(pairs))], "explanation": explanation}}


def cards(pairs):
    return {"id": "r-cards", "type": "flip-cards", "title": "Quick recall", "data": {"shuffle": True, "cards": [{"front": a, "back": b} for a, b in pairs]}}


def explain(prompt, model, rubric):
    return {"id": "r-explain", "type": "explain-back", "title": "Explain it back", "data": {"prompt": prompt, "minChars": 100, "modelAnswer": model, "rubric": rubric}}


def practices(items):
    """Each item: (icon, instruction, solution). By convention, the last one is an open problem."""
    return [{"id": f"r-p{i}", "iconName": icon, "instruction": a, "solution": b.strip()} for i, (icon, a, b) in enumerate(items, 1)]


def maths(items):
    """Each item: (question, answer, tolerance, hint)."""
    return [{"id": f"pm-{i}", "type": "math-numerical", "question": q, "answer": a, "tolerance": t, "hint": h} for i, (q, a, t, h) in enumerate(items, 1)]


def coding(items):
    """Each item: (instruction, starter, solution, tests, hints). `expected` is what the solution prints."""
    for _, starter, solution, tests, _ in items:
        run(starter)
        run(solution + "\n" + tests)
    return [{"id": f"pc-{i}", "type": "code-completion", "instruction": a, "initialCode": b, "solution": c, "expected": run(c), "tests": d, "hints": e} for i, (a, b, c, d, e) in enumerate(items, 1)]


def concepts(items):
    """Each item: (question, options, index of the right one, explanation)."""
    return [{"id": f"pcon-{i}", "question": q, "options": o, "correctAnswer": c, "explanation": e} for i, (q, o, c, e) in enumerate(items, 1)]


def quiz(items):
    """Each item: (type, dimension, question, right answer, explanation, extra fields)."""
    return [{"id": f"q{i}", "type": t, "dimension": d, "question": q, "correctAnswer": a, "explanation": e, **x} for i, (t, d, q, a, e, x) in enumerate(items, 1)]


def apply_stage(module, slug, instruction, starter, milestones):
    """Each milestone: (title, description, tests). Checks all of them with the reference solution, and that the starter runs."""
    solution = open(os.path.join(KIT, module, "solutions", slug + ".apply.py"), encoding="utf-8").read()
    for _, _, tests in milestones:
        run(solution + "\n" + tests)
    run(starter)
    demo = starter.split("# ---- the demo ----\n")
    if len(demo) == 2:
        print("--- the demo with the reference solution\n" + run(solution + "\n" + demo[1]))
    return {"instruction": instruction.strip(), "initialCode": starter, "tests": "\n".join(t for _, _, t in milestones),
            "milestones": [{"id": f"m{i}", "title": a, "description": b, "tests": c} for i, (a, b, c) in enumerate(milestones, 1)]}


def write_chapter(module, id, slug, title, glossary, understand, reinforce, practice, quiz_items, apply):
    chapter = {"id": id, "slug": slug, "title": title, "glossary": [dict(zip(("term", "definition", "latex"), g)) for g in glossary],
               "stages": {"understand": {"blocks": understand}, "reinforce": {"blocks": reinforce[0], "practices": reinforce[1]},
                          "practice": {"tabs": {k: {"questions": v} for k, v in zip(("math", "coding", "concept"), practice)}},
                          "quiz": {"questions": quiz_items}, "apply": apply}}

    def prose(o, key=""):
        """In raw strings, \\" leaves a stray backslash in the text. Remove it everywhere except in code."""
        if isinstance(o, dict):
            return {k: prose(v, k) for k, v in o.items()}
        if isinstance(o, list):
            return [prose(v, key) for v in o]
        if isinstance(o, str) and key not in ("code", "initialCode", "solution", "tests", "expectedOutput", "expected"):
            return o.replace('\\"', '"')
        return o

    chapter = prose(chapter)
    out = os.path.join(ROOT, "src", "content", "modules", module, "chapters", slug + ".json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(chapter, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print("wrote", os.path.relpath(out, ROOT))
