"""
Checks the *correctness* of a chapter, beyond what the schema validator can see.

    python3 scripts/content/verify_chapter.py src/content/modules/<module>/chapters/<file>.json

It checks that:
  - every practice coding `solution` passes its `tests`, and the `initialCode` does NOT;
  - the Apply reference solution (scripts/content/<module>/solutions/<chapter>.apply.py)
    passes every milestone and the full `tests`, and the `initialCode` fails milestone 1;
  - every `runnable-code` block prints its `expectedOutput`;
  - every code-trace `predict` answer matches the trace;
  - every choice-style answer index is inside its options;
  - every id in the chapter is unique;
  - every [[glossary link]] names a term defined in some chapter's glossary. Only text
    starting with a letter is a link; [[1, 2], [3, 4]] (a matrix) is shown literally.
Exit code 1 if anything fails. Requires numpy (the same packages the lesson uses).
"""
import contextlib
import io
import glob
import json
import os
import re
import sys


class _Main:
    """Stands in for the __main__ module, so that classes defined in a chapter can be pickled, as in the browser."""


def run(code, ns=None):
    ns = {} if ns is None else ns
    ns.setdefault("__name__", "__main__")
    main_module, before, buf = _Main(), sys.modules["__main__"], io.StringIO()
    main_module.__dict__ = ns
    sys.modules["__main__"] = main_module
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(code, "<chapter>", "exec"), ns)
    finally:
        sys.modules["__main__"] = before
    return ns, buf.getvalue()


def main(path):
    ch = json.load(open(path, encoding="utf-8"))
    st = ch["stages"]
    fails = []

    def check(name, ok, detail=""):
        print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail and not ok else ""))
        if not ok:
            fails.append(name)

    # ids
    ids = []
    for stage in ("understand", "reinforce"):
        for b in st.get(stage, {}).get("blocks", []):
            ids.append(b["id"])
            for nb in (b.get("data") or {}).get("blocks", []) if isinstance(b.get("data"), dict) else []:
                ids.append(nb["id"])
    ids += [p["id"] for p in st.get("reinforce", {}).get("practices", [])]
    for tab in st.get("practice", {}).get("tabs", {}).values():
        ids += [q["id"] for q in tab.get("questions", [])]
    ids += [q["id"] for q in st.get("quiz", {}).get("questions", [])]
    if "apply" in st:
        ids += [m["id"] for m in st["apply"].get("milestones", [])]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    check(f"{len(ids)} ids unique", not dupes, f"duplicates: {dupes}")

    # glossary links: [[term]] starting with a letter must be a defined term (outside inline code).
    # Anything else, e.g. a matrix [[1, 2], [3, 4]], is literal text for the renderer.
    modules_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(path))))
    known = set()
    for f in glob.glob(os.path.join(modules_dir, "*", "chapters", "*.json")):
        for g in json.load(open(f, encoding="utf-8")).get("glossary", []):
            known.add(g["term"].strip().lower())
    not_rich = {"code", "initialCode", "solution", "tests", "trace", "expected", "expectedOutput", "visualizerData"}
    bad_links = []

    def scan(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k not in not_rich:
                    scan(v)
        elif isinstance(o, list):
            for v in o:
                scan(v)
        elif isinstance(o, str):
            for m in re.finditer(r"\[\[(.+?)\]\]", re.sub(r"`[^`]*`", "", o)):
                term = m.group(1).strip()
                if re.match(r"[A-Za-z]", term) and term.lower() not in known:
                    bad_links.append(term)

    scan(ch)
    check("glossary links are defined terms", not bad_links, f"bad: {bad_links[:5]}")

    # blocks
    for stage in ("understand", "reinforce"):
        for b in st.get(stage, {}).get("blocks", []):
            d = b.get("data") or {}
            if b["type"] == "runnable-code" and d.get("expectedOutput") is not None:
                try:
                    _, out = run(d["code"])
                    check(f"{b['id']} prints expectedOutput", out.strip() == d["expectedOutput"].strip(),
                          f"got {out.strip()!r}")
                except Exception as e:  # noqa: BLE001
                    check(f"{b['id']} runs", False, repr(e))
            if b["type"] == "code-trace":
                for p in d.get("predict", []):
                    actual = d["trace"][p["atStep"]]["vars"].get(p["variable"])
                    check(f"{b['id']} predict step {p['atStep']} {p['variable']}", str(actual) == str(p["answer"]),
                          f"trace says {actual}")
            if b["type"] == "quick-check" and d.get("format") in ("choice", "multi"):
                ans = d["answer"] if isinstance(d["answer"], list) else [d["answer"]]
                check(f"{b['id']} answer within options", all(0 <= int(a) < len(d["options"]) for a in ans))
            if b["type"] == "spot-the-error":
                check(f"{b['id']} errorLine within lines", 0 <= d["errorLine"] < len(d["lines"]))
            if b["type"] == "drag-order":
                check(f"{b['id']} correctOrder is a permutation", sorted(d["correctOrder"]) == list(range(len(d["items"]))))

    # practice coding
    for q in st.get("practice", {}).get("tabs", {}).get("coding", {}).get("questions", []):
        try:
            ns, _ = run(q["solution"])
            run(q["tests"], ns)
            check(f"{q['id']} solution passes tests", True)
        except Exception as e:  # noqa: BLE001
            check(f"{q['id']} solution passes tests", False, repr(e))
        try:
            ns, _ = run(q["initialCode"])
            run(q["tests"], ns)
            check(f"{q['id']} starter code fails tests", False, "starter passed")
        except Exception:  # noqa: BLE001
            check(f"{q['id']} starter code fails tests", True)

    # the right answer mustn't stand out by its length (only a note: many older questions still do)
    try:
        import prose
        name = {v: k for k, v in prose.HINT_MODULES.items()}[os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(path))))]
        code = f"{name}.{int(os.path.basename(path)[:2])}"
        bad = [c[0] for c in prose.choices_of(path)[1] if prose.stands_out(c[2]["options"], c[2]["correctAnswer"])]
        if bad:
            print(f"NOTE the right answer stands out by its length in {', '.join(bad)}: python3 scripts/content/prose.py export-options {code}")
    except (KeyError, ValueError):
        pass                                                             # not a chapter of the course, such as the test lab

    # concept + quiz answer indices
    for q in st.get("practice", {}).get("tabs", {}).get("concept", {}).get("questions", []):
        check(f"{q['id']} answer within options", 0 <= q["correctAnswer"] < len(q["options"]))
    for q in st.get("quiz", {}).get("questions", []):
        t = q["type"]
        if t in ("mcq", "true-false", "debugging", "interpretation", "model-selection", "image-analysis"):
            check(f"{q['id']} answer within options", 0 <= q["correctAnswer"] < len(q["options"]))
        elif t == "multi-select":
            check(f"{q['id']} answers within options", all(0 <= a < len(q["options"]) for a in q["correctAnswer"]))
        elif t == "ordering":
            check(f"{q['id']} order is a permutation", sorted(q["correctAnswer"]) == list(range(len(q["items"]))))
        elif t == "matrix":
            m = q["correctAnswer"]
            check(f"{q['id']} matrix shape", len(m) == q["rows"] and all(len(r) == q["cols"] for r in m))

    # apply
    if "apply" in st:
        ap = st["apply"]
        here = os.path.dirname(os.path.abspath(__file__))
        module = os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(path))))
        chapter_file = os.path.splitext(os.path.basename(path))[0]
        ref_path = os.path.join(here, module, "solutions", chapter_file + ".apply.py")
        if not os.path.exists(ref_path):
            check("apply reference solution exists", False, ref_path)
        else:
            ref = open(ref_path, encoding="utf-8").read()
            for m in ap["milestones"]:
                try:
                    ns, _ = run(ref)
                    run(m["tests"], ns)
                    check(f"apply {m['id']} passes with reference", True)
                except Exception as e:  # noqa: BLE001
                    check(f"apply {m['id']} passes with reference", False, repr(e))
            try:
                ns, _ = run(ref)
                run(ap["tests"], ns)
                check("apply full tests pass with reference", True)
            except Exception as e:  # noqa: BLE001
                check("apply full tests pass with reference", False, repr(e))
            if ap.get("initialCode"):
                try:
                    ns, _ = run(ap["initialCode"])
                    run(ap["milestones"][0]["tests"], ns)
                    check("apply starter fails milestone 1", False, "starter passed")
                except Exception:  # noqa: BLE001
                    check("apply starter fails milestone 1", True)

    print(f"\n{'ALL CHECKS PASSED' if not fails else str(len(fails)) + ' CHECK(S) FAILED'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
