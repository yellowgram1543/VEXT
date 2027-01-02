"""
Polish the English of a finished chapter without opening its JSON.

    python3 scripts/content/prose.py list                 # every chapter, the choppiest first
    python3 scripts/content/prose.py export B2.5          # writes .prose/B2.5.txt: only the texts that need work
    python3 scripts/content/prose.py apply B2.5           # reads .prose/B2.5.new.txt, checks it, writes the JSON

The new file holds only the texts that were changed, in the same format:

    @@1240
    The new text. It may have several lines.

`apply` refuses a text if a formula, a number, a piece of code, a [[term]] or a list item has been lost, added
or changed. The accepted texts are written, and the refused ones are listed with the reason. Everything else
in the JSON stays exactly as it was.
"""
import collections
import glob
import json
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
MODULES = {
    "A1": "linear-algebra", "A2": "analytic-geometry", "A3": "matrix-decompositions", "A4": "vector-calculus", "A5": "probability", "A6": "optimization", "A7": "math-for-ai",
    "B1": "ml-foundations", "B2": "linear-models", "B3": "classification", "B4": "ensembles", "B5": "unsupervised", "B6": "practical-ml", "B7": "applied-ml",
    "C1": "neural-networks", "C2": "training-deep-nets", "C3": "pytorch-practice"}
# Which texts of a block are prose. Stories and quotes may be choppy: people talk like that.
FIELDS = {
    "worked-example": ("content", "data/*/content", "meta/insight"), "callout": ("data/body", "data/proof"), "text": ("content",), "case-study": ("content",), "go-deeper": ("content", "data/blocks/*/content"),
    "pitfall": ("meta/correction",), "counterexample": ("meta/correction",), "fill-step": ("data/explanation",), "quick-check": ("data/explanation",), "prediction-prompt": ("data/explanation",),
    "formula-intuition": ("meta/insight",), "analogy": ("content",), "mental-model": ("content",)}
STRING = re.compile(r'"(?:[^"\\]|\\.)*"')
MATH = re.compile(r"\$\$.*?\$\$|\$[^$]*\$", re.S)
CODE = re.compile(r"```.*?```|`[^`]*`", re.S)


def path_of(code):
    module, number = code.upper().split(".")
    found = glob.glob(os.path.join(ROOT, "src/content/modules", MODULES[module], "chapters", f"{int(number):02d}-*.json"))
    if len(found) != 1:
        sys.exit(f"There's no chapter {code}.")
    return found[0]


def load(path):
    """The raw text, and for each string in it (keys, too, in the order of the file) its place in the structure."""
    raw = open(path, encoding="utf-8", newline="").read()               # newline="": Windows line ends stay as they are
    places = []

    def walk(x, where):
        if isinstance(x, dict):
            for k, v in x.items():
                places.append(None)
                walk(v, where + (k,))
        elif isinstance(x, list):
            for i, v in enumerate(x):
                walk(v, where + (i,))
        elif isinstance(x, str):
            places.append((where, x))

    data = json.loads(raw)
    walk(data, ())
    tokens = list(STRING.finditer(raw))
    assert len(tokens) == len(places), f"{path}: can't be read safely"
    for t, p in zip(tokens, places):
        assert p is None or json.loads(t[0]) == p[1], path
    return raw, data, tokens, places


def sentences(text):
    """Word counts of the sentences that have no formula and no code in them."""
    text = CODE.sub("\x00", MATH.sub("\x00", text))
    text = re.sub(r"[*_#>]|\[\[|\]\]", "", text)
    parts = [s for s in re.split(r'(?<=[.!?])["”]?\s+|\n+', text) if re.search(r"[A-Za-z]{2}", s)]
    return [None if "\x00" in s else len(re.findall(r"[\w'’]+", s)) for s in parts]


def choppiness(texts):
    """(short sentences, all sentences): short means up to five words, and no formula."""
    counts = [c for t in texts for c in sentences(t)]
    return sum(c is not None and c <= 5 for c in counts), len(counts)


def blocks_of(data, places):
    """For each block of Understand: (type, title, [(number of the string, label, text)], number of the title)."""
    out = []
    for i, block in enumerate(data["stages"]["understand"]["blocks"]):
        fields = [f.split("/") for f in FIELDS.get(block["type"], ())]
        texts, title = [], None
        for n, place in enumerate(places):
            if place is None or place[0][:4] != ("stages", "understand", "blocks", i):
                continue
            rest = place[0][4:]
            if rest == ("title",):
                title = n
            if any(len(f) == len(rest) and all(a in ("*", b) for a, b in zip(f, rest)) for f in fields):
                label = ""
                if block["type"] == "worked-example" and rest[0] == "data":
                    label = block["data"][rest[1]].get("label", "")
                texts.append((n, label or str(rest[-1]), place[1]))
        name = block.get("title") or (block["data"].get("label") if isinstance(block.get("data"), dict) else "") or ""
        out.append((block["type"], name, texts, title))
    return out


def needs_problem(block):
    return block[0] == "worked-example" and block[3] is not None and not any(label == "content" for _, label, _ in block[2])


def is_choppy(texts):
    short, total = choppiness(texts)
    return short >= 2 and short / total >= 0.25


def show_list():
    rows = []
    for code, module in MODULES.items():
        for path in sorted(glob.glob(os.path.join(ROOT, "src/content/modules", module, "chapters", "*.json"))):
            _, data, _, places = load(path)
            blocks = blocks_of(data, places)
            short, total = choppiness([t for b in blocks for _, _, t in b[2]])
            rows.append((100 * short / max(1, total), f"{code}.{int(os.path.basename(path)[:2])}", data["title"], sum(map(needs_problem, blocks))))
    print("short sentences | worked examples without a problem | chapter")
    for share, code, title, missing in sorted(rows, reverse=True):
        print(f"{share:4.0f}%  {missing:3}  {code:6}{title}")


def export(code, everything):
    path = path_of(code)
    _, data, _, places = load(path)
    lines, used = [f"# {code.upper()} {data['title']}"], 0
    for block in blocks_of(data, places):
        kind, title, texts, title_number = block
        problem = needs_problem(block)
        choppy = everything or is_choppy([t for _, _, t in texts])
        if not texts or not (choppy or problem):
            continue
        used += 1
        lines.append(f"\n## {kind}: {title}")
        if problem:
            lines.append(f"@@{title_number}p (PROBLEM IS MISSING: say in one or two sentences what is given and what is asked)")
        for n, label, text in texts:
            lines.append(f"@@{n} ({label})\n{text}")
    os.makedirs(os.path.join(ROOT, ".prose"), exist_ok=True)
    out = os.path.join(ROOT, ".prose", code.upper() + ".txt")
    text = "\n".join(lines) + "\n"
    open(out, "w", encoding="utf-8").write(text)
    print(f"{os.path.relpath(out, ROOT)}: {used} blocks, {len(text) // 4:,} tokens (the whole JSON: {os.path.getsize(path) // 4:,})")


def signature(text):
    """What must not change."""
    plain = CODE.sub(" ", MATH.sub(" ", text))
    return {
        "formula": collections.Counter(re.sub(r"\s+", "", m) for m in MATH.findall(CODE.sub(" ", text))),
        "code": collections.Counter(CODE.findall(text)),
        "term": collections.Counter(re.findall(r"\[\[.*?\]\]", plain)),
        "number": collections.Counter(re.findall(r"\d+(?:[.,]\d+)*", re.sub(r"(?m)^\s*\d+\. ", "", plain))),
        "link": collections.Counter(re.findall(r"\]\((.*?)\)", plain)),
        "list item": collections.Counter({"item": len(re.findall(r"(?m)^\s*(?:[-*]|\d+\.) ", text))}),
    }


def complaints(old, new):
    out = []
    before, after = signature(old), signature(new)
    for what in before:
        lost, added = before[what] - after[what], after[what] - before[what]
        if lost:
            out.append(f"{what} lost: " + ", ".join(f"{k}" if what != "list item" else str(v) for k, v in lost.items()))
        if added:
            out.append(f"{what} added: " + ", ".join(f"{k}" if what != "list item" else str(v) for k, v in added.items()))
    if CODE.sub("", new).count("**") % 2:
        out.append("an opening or closing ** is missing")
    words = lambda t: len(re.findall(r"[A-Za-z]{2,}", t))
    if words(new) > 1.6 * words(old) + 12 or words(new) < 0.6 * words(old) - 3:
        out.append(f"too different in length: {words(old)} words became {words(new)}")
    return out


def apply(code):
    path = path_of(code)
    raw, data, tokens, places = load(path)
    source = os.path.join(ROOT, ".prose", code.upper() + ".new.txt")
    if not os.path.exists(source):
        sys.exit(f"Write the new texts to {os.path.relpath(source, ROOT)} first.")
    pieces = re.split(r"(?m)^@@(\d+p?)\b[^\n]*\n", open(source, encoding="utf-8").read())
    blocks = blocks_of(data, places)
    known = {str(n): (t, b) for b in blocks for n, _, t in b[2]}
    missing = {f"{b[3]}p": b for b in blocks if needs_problem(b)}
    changes, refused = [], []
    for key, new in zip(pieces[1::2], pieces[2::2]):
        new = re.sub(r"(?m)^##? .*\n?", "", new).strip() if key not in known or "\n## " not in "\n" + known[key][0] else new.strip()
        if key in known:
            old = known[key][0]
            problems = [] if new else ["the text is empty"]
            problems = problems or complaints(old, new)
            token = tokens[int(key)]
            if not problems and new != old:
                changes.append((token.start(), token.end(), json.dumps(new, ensure_ascii=False)))
        elif key in missing:
            allowed = set().union(*(signature(t)["number"] for _, _, t in missing[key][2])) | set(re.findall(r"\d+(?:[.,]\d+)*", " ".join(t for _, _, t in missing[key][2]) + missing[key][1]))
            strange = set(re.findall(r"\d+(?:[.,]\d+)*", new)) - allowed
            problems = [f"numbers that don't occur in this example: {', '.join(sorted(strange))}"] if strange else ([] if new else ["the text is empty"])
            if not problems:
                token = tokens[int(key[:-1])]
                indent = re.search(r"[ \t]*$", raw[:raw.rindex('"title"', 0, token.start())])[0]
                changes.append((token.end(), token.end(), "," + ("\r\n" if "\r\n" in raw else "\n") + indent + '"content": ' + json.dumps(new, ensure_ascii=False)))
        else:
            problems = ["unknown number (has the chapter changed since the export?)"]
        if problems:
            refused.append(f"@@{key}: " + "; ".join(problems))
    before = choppiness([t for b in blocks for _, _, t in b[2]])
    for start, end, text in sorted(changes, reverse=True):
        raw = raw[:start] + text + raw[end:]
    json.loads(raw)
    open(path, "w", encoding="utf-8", newline="").write(raw)
    _, data, _, places = load(path)
    after = choppiness([t for b in blocks_of(data, places) for _, _, t in b[2]])
    print(f"{code.upper()}: {len(changes)} texts written, {len(refused)} refused. Short sentences: {100 * before[0] / before[1]:.0f}% -> {100 * after[0] / after[1]:.0f}%")
    if refused:
        print("\n".join(refused))
    if changes:
        print("The numbers after @@ may have moved. Export again before the next change.")
    return 1 if refused else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    args = [a for a in sys.argv[1:] if a != "--all"]
    if args == ["list"]:
        show_list()
    elif len(args) == 2 and args[0] == "export":
        export(args[1], "--all" in sys.argv)
    elif len(args) == 2 and args[0] == "apply":
        sys.exit(apply(args[1]))
    else:
        sys.exit(__doc__)
