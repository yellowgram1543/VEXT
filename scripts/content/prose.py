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

The same for hints of the calculations in Practice that give the solution away. One file holds a whole module:

    python3 scripts/content/prose.py hints                # how many there are, module by module
    python3 scripts/content/prose.py export-hints C2      # writes .prose/C2-hints.txt (a single chapter works, too: C2.3)
    python3 scripts/content/prose.py apply-hints C2       # reads .prose/C2-hints.new.txt

And for questions whose right answer stands out because it's the longest (quiz and concept tab):

    python3 scripts/content/prose.py options              # how many there are, module by module
    python3 scripts/content/prose.py options D2.1         # checks one chapter or module; exit code 1 if there are any
    python3 scripts/content/prose.py export-options B5    # writes .prose/B5-options.txt
    python3 scripts/content/prose.py apply-options B5     # reads .prose/B5-options.new.txt

The new file has this form. X says briefly why each wrong option is wrong; it's only for the person who checks
the work, and isn't written into the JSON. E is the new explanation, if it has to change:

    @@B5.1-q7
    1. first option
    2. second option
    3. third option
    X: 1: why it's wrong; 3: why it's wrong
    E: the explanation
"""
import collections
import glob
import hashlib
import json
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
MODULES = {
    "A1": "linear-algebra", "A2": "analytic-geometry", "A3": "matrix-decompositions", "A4": "vector-calculus", "A5": "probability", "A6": "optimization", "A7": "math-for-ai",
    "B1": "ml-foundations", "B2": "linear-models", "B3": "classification", "B4": "ensembles", "B5": "unsupervised", "B6": "practical-ml", "B7": "applied-ml",
    "C1": "neural-networks", "C2": "training-deep-nets", "C3": "pytorch-practice"}
HINT_MODULES = {**MODULES, "D1": "text-and-words"}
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
    found = glob.glob(os.path.join(ROOT, "src/content/modules", HINT_MODULES.get(module, "?"), "chapters", f"{int(number):02d}-*.json"))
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


# ---------------------------------------------------------------------------
# Hints
# ---------------------------------------------------------------------------

def is_calculation(formula):
    """True for pure arithmetic, such as 0.9 \\cdot 2 + 0.1 \\cdot 12 or \\ln 20. Formulas with variables are fine."""
    for side in re.split(r"=|\\approx|\\to|\\Rightarrow|\\leq?|\\geq?|<|>|,(?!\d{3})", formula.strip("$")):
        side = re.sub(r"\\(?:text|operatorname|mathrm)\{[^}]*\}", " x ", side)
        operators = re.findall(r"\\(?:frac|tfrac|dfrac|cdot|times|sqrt|ln|log|exp|sin|cos|div)|[+*/^]|(?<=[\d})])\s*-", side)
        letters = re.sub(r"\\[a-zA-Z]+", lambda m: "" if re.match(r"\\(?:frac|tfrac|dfrac|cdot|times|sqrt|ln|log|exp|sin|cos|div|left|right|big|Big|pi|quad|,|;)", m[0]) else "x", side)
        if operators and re.search(r"\d", side) and not re.search(r"[A-Za-df-z]", letters):
            return True
    return False


def spoils(hint, answer):
    """Why this hint gives the solution away, or an empty string."""
    for m in MATH.findall(hint):
        if is_calculation(m):
            return f"it contains the calculation {m}"
    plain = str(answer).replace(",", "")
    if re.fullmatch(r"-?\d+(\.\d+)?", plain) and plain not in ("0", "1", "2", "-1"):
        if plain.lstrip("-") in re.findall(r"\d+(?:\.\d+)?", hint.replace("{,}", "").replace(",", "")):
            return f"it contains the answer {plain}"
    return ""


def chapters_of(code):
    code = code.upper()
    if "." in code:
        return [(code, path_of(code))]
    paths = sorted(glob.glob(os.path.join(ROOT, "src/content/modules", HINT_MODULES.get(code, "?"), "chapters", "*.json")))
    if not paths:
        sys.exit(f"There's no module {code}.")
    return [(f"{code}.{int(os.path.basename(p)[:2])}", p) for p in paths]


def hints_of(path):
    """(raw, [(number of the question, question, answer, hint, position in the file)], all the questions)"""
    raw, data, tokens, places = load(path)
    questions = data["stages"]["practice"]["tabs"]["math"]["questions"]
    out = []
    for t, place in zip(tokens, places):
        if place and place[0][:5] == ("stages", "practice", "tabs", "math", "questions") and len(place[0]) == 7 and place[0][6] == "hint":
            q = questions[place[0][5]]
            out.append((place[0][5], q["question"], q.get("answer"), place[1], t))
    return raw, out, questions


def hint_list():
    print("hints that give the solution away | all | module")
    for module in HINT_MODULES:
        every = [h for _, p in chapters_of(module) for h in hints_of(p)[1]]
        print(f"{sum(bool(spoils(h[3], h[2])) for h in every):4} {len(every):4}  {module}")


def export_hints(code):
    lines = []
    for chapter, path in chapters_of(code):
        _, hints, questions = hints_of(path)
        for i, question, answer, hint, _ in hints:
            if spoils(hint, answer):
                lines.append(f"@@{chapter}-{i + 1}")
                if i and re.search(r"\b(same|this|that|these|those|it|its|now)\b|^And\b|\.\.\.", question, re.I):
                    lines.append(f"(question before: {questions[i - 1]['question']})")
                lines.append(f"Q: {question}\nA: {answer}\nHint now: {hint}\n")
    os.makedirs(os.path.join(ROOT, ".prose"), exist_ok=True)
    out, text = os.path.join(ROOT, ".prose", code.upper() + "-hints.txt"), "\n".join(lines)
    open(out, "w", encoding="utf-8").write(text)
    print(f"{os.path.relpath(out, ROOT)}: {text.count('Hint now:')} hints, {len(text) // 4:,} tokens")


def apply_hints(code):
    source = os.path.join(ROOT, ".prose", code.upper() + "-hints.new.txt")
    if not os.path.exists(source):
        sys.exit(f"Write the new hints to {os.path.relpath(source, ROOT)} first.")
    pieces = re.split(r"(?m)^@@([A-Z]\d\.\d+-\d+)\b[^\n]*\n", open(source, encoding="utf-8").read())
    new = {k: v.strip() for k, v in zip(pieces[1::2], pieces[2::2])}
    written, refused = 0, []
    for chapter, path in chapters_of(code):
        raw, hints, _ = hints_of(path)
        changes = []
        for i, _, answer, hint, token in hints:
            text = new.pop(f"{chapter}-{i + 1}", None)
            if text is None or text == hint:
                continue
            problem = "it's empty" if not text else spoils(text, answer)
            if not problem and re.match(r"(Q|A|Hint now|Hint):", text):
                problem = "write only the new hint, without Q:, A: or Hint:"
            if not problem and len(text.split()) > 45:
                problem = "it's longer than 45 words"
            if not problem and (text.count("$") % 2 or any(m.count("{") != m.count("}") for m in MATH.findall(text))):
                problem = "a $ or a bracket in a formula is missing"
            if problem:
                refused.append(f"@@{chapter}-{i + 1}: {problem}")
            else:
                changes.append((token.start(), token.end(), json.dumps(text, ensure_ascii=False)))
        for start, end, text in sorted(changes, reverse=True):
            raw = raw[:start] + text + raw[end:]
        if changes:
            json.loads(raw)
            open(path, "w", encoding="utf-8", newline="").write(raw)
            written += len(changes)
    refused += [f"@@{k}: there's no such hint" for k in new]
    left = sum(bool(spoils(h[3], h[2])) for _, p in chapters_of(code) for h in hints_of(p)[1])
    print(f"{code.upper()}: {written} hints written, {len(refused)} refused. {left} still give the solution away.")
    print("\n".join(refused))
    return 1 if refused else 0


# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------

CHOICE = ("mcq", "debugging", "interpretation", "model-selection", "image-analysis")
RANKS = ("longest", "second longest", "third longest", "fourth longest", "fifth longest")
PLACE = re.compile(r"\b(?:option|answer|choice)s? (?:[A-E]|[1-5])\b|\b(?:first|second|third|fourth|last) (?:option|answer|choice)\b|\b(?:all|none|both|any) of the above\b", re.I)


def visible(text):
    """Roughly how long a text looks on the page: commands and brackets of a formula don't count."""
    return len(re.sub(r"\\[a-zA-Z]+|[{}$\\*`]", "", text).strip())


def stands_out(options, right):
    """Why the length gives the right answer away, or an empty string."""
    length = [visible(o) for o in options]
    wrong = length[:right] + length[right + 1:]
    if length[right] > 1.15 * max(wrong) + 3:
        return f"the right answer is still clearly the longest ({length[right]} characters, the others have at most {max(wrong)})"
    if 1.3 * length[right] + 5 < min(wrong):
        return f"now the right answer is clearly the shortest ({length[right]} characters, the others have at least {min(wrong)})"
    return ""


def choices_of(path):
    """(raw, [(id, kind, question, tokens of the options, token of the explanation)]) for all single-choice questions."""
    raw, data, tokens, places = load(path)
    where = {place[0]: t for t, place in zip(tokens, places) if place}
    out = []
    for root in (("stages", "quiz", "questions"), ("stages", "practice", "tabs", "concept", "questions")):
        questions = data
        for key in root:
            questions = questions.get(key, {})
        for i, q in enumerate(questions or []):
            if isinstance(q.get("correctAnswer"), int) and len(q.get("options", [])) > 2 and (root[1] == "practice" or q["type"] in CHOICE):
                spots = [where.get(root + (i, "options", k)) for k in range(len(q["options"]))]
                if all(spots):
                    out.append((q["id"], q.get("type", "concept") if root[1] == "quiz" else "concept", q, spots, where.get(root + (i, "explanation"))))
    return raw, out


def option_list(code):
    """Without a code: all the modules. With a code: the questions of this module or chapter."""
    if not code:
        print("right answer stands out | it's the longest | all | module")
    found = 0
    for module in [code] if code else HINT_MODULES:
        rows = [(chapter, c) for chapter, p in chapters_of(module) for c in choices_of(p)[1]]
        bad = [(chapter, c) for chapter, c in rows if stands_out(c[2]["options"], c[2]["correctAnswer"])]
        longest = sum(visible(c[2]["options"][c[2]["correctAnswer"]]) > max(visible(o) for k, o in enumerate(c[2]["options"]) if k != c[2]["correctAnswer"]) for _, c in rows)
        found += len(bad)
        print(f"{len(bad):4}  {100 * longest / max(1, len(rows)):3.0f}% {len(rows):4}  {module.upper()}")
        if code:
            print("\n".join(f"  {chapter}-{c[0]} ({c[1]})" for chapter, c in bad))
    return 1 if code and found else 0


def export_options(code):
    lines = []
    for chapter, path in chapters_of(code):
        for name, kind, q, _, _ in choices_of(path)[1]:
            if not stands_out(q["options"], q["correctAnswer"]):
                continue
            key = f"{chapter}-{name}"
            # A fixed but mixed goal for each question. Otherwise, "never the longest" would be the next pattern.
            goal = RANKS[int(hashlib.sha256(key.encode()).hexdigest(), 16) % len(q["options"])]
            lines.append(f"@@{key} ({kind}) | right: {q['correctAnswer'] + 1} | length of the right answer: {goal}\nQ: {q['question']}")
            if q.get("code"):
                lines.append(f"Code:\n{q['code']}")
            lines += [f"{i + 1}. {o}" for i, o in enumerate(q["options"])]
            lines.append(f"E: {q.get('explanation', '')}\n")
    os.makedirs(os.path.join(ROOT, ".prose"), exist_ok=True)
    out, text = os.path.join(ROOT, ".prose", code.upper() + "-options.txt"), "\n".join(lines)
    open(out, "w", encoding="utf-8").write(text)
    print(f"{os.path.relpath(out, ROOT)}: {text.count('| right: ')} questions, {len(text) // 4:,} tokens")


def facts(text):
    """The numbers, formulas and pieces of code in a text."""
    return set(re.findall(r"\d+(?:[.,]\d+)*", text)), {re.sub(r"\s+", "", m) for m in MATH.findall(CODE.sub(" ", text))} | set(CODE.findall(text))


def option_problems(q, options, reasons, explanation):
    """Everything a program can see. It can't see whether a new wrong option is really wrong, so a person has to read them."""
    right, old = q["correctAnswer"], q["options"]
    if len(options) != len(old):
        return [f"{len(options)} options instead of {len(old)}"]
    out = []
    new_explanation = q.get("explanation", "") if explanation is None else explanation
    for text in options + [new_explanation]:
        if not text:
            out.append("a text is empty")
        elif CODE.sub("", text).count("$") % 2 or text.count("`") % 2 or any(m.count("{") != m.count("}") for m in MATH.findall(text)):
            out.append(f"a $, a ` or a bracket is missing: {text[:60]}")
        elif PLACE.search(text):
            out.append(f"the options are shuffled on the page, so don't mention their place: {PLACE.search(text)[0]}")
    if len({re.sub(r"\W+", "", o).lower() or o for o in options}) < len(options):
        out.append("two options are the same")
    problem = stands_out(options, right)
    if problem:
        out.append(problem)
    known = " ".join([q["question"], q.get("code") or "", old[right], q.get("explanation", "")])
    if facts(options[right])[0] - facts(known)[0]:
        out.append("the right answer contains a new number: " + ", ".join(sorted(facts(options[right])[0] - facts(known)[0])))
    if explanation is not None:
        numbers, formulas = facts(q.get("explanation", ""))
        lost = [x for x in sorted(numbers | formulas) if x not in facts(explanation)[0] | facts(explanation)[1]]
        if lost:
            out.append("the explanation has lost: " + ", ".join(lost))
        strange = facts(explanation)[0] - facts(known + " ".join(old))[0]
        if strange:
            out.append("the explanation contains a new number: " + ", ".join(sorted(strange)))
    elif visible(options[right]) < 0.6 * visible(old[right]):
        out.append("the right answer has lost its reason, so write an explanation (E:) that contains it")
    changed = [i + 1 for i, (a, b) in enumerate(zip(old, options)) if a != b and i != right]
    missing = [str(i) for i in changed if not re.search(rf"(?:^|[;,.]\s*){i}\s*[:)–-]", reasons or "")]
    if missing:
        out.append(f"X: doesn't say why option {', '.join(missing)} is wrong")
    return out


def apply_options(code):
    source = os.path.join(ROOT, ".prose", code.upper() + "-options.new.txt")
    if not os.path.exists(source):
        sys.exit(f"Write the new options to {os.path.relpath(source, ROOT)} first.")
    pieces = re.split(r"(?m)^@@([A-Z]\d\.\d+-[\w-]+)[^\n]*\n", open(source, encoding="utf-8").read())
    new = dict(zip(pieces[1::2], pieces[2::2]))
    written, refused = 0, []
    for chapter, path in chapters_of(code):
        raw, questions = choices_of(path)
        changes = []
        for name, _, q, spots, explained in questions:
            text = new.pop(f"{chapter}-{name}", None)
            if text is None:
                continue
            parts = re.split(r"(?m)^(\d+\.|X:|E:)[ \t]*", text)
            found = list(zip(parts[1::2], (t.strip() for t in parts[2::2])))
            options = [t for k, t in found if k[0].isdigit()]
            rest = dict((k, t) for k, t in found if not k[0].isdigit())
            problems = [] if [k for k, _ in found if k[0].isdigit()] == [f"{i + 1}." for i in range(len(options))] else ["number the options 1., 2., 3. in the old order"]
            problems = problems or option_problems(q, options, rest.get("X:"), rest.get("E:"))
            if rest.get("E:") is not None and explained is None:
                problems.append("this question has no explanation that could be replaced")
            if problems:
                refused.append(f"@@{chapter}-{name}: " + "; ".join(problems))
                continue
            pairs = list(zip(spots, options, q["options"])) + ([(explained, rest["E:"], q["explanation"])] if rest.get("E:") else [])
            edits = [(t.start(), t.end(), json.dumps(a, ensure_ascii=False)) for t, a, b in pairs if a != b]
            changes += edits
            written += bool(edits)
        for start, end, text in sorted(changes, reverse=True):
            raw = raw[:start] + text + raw[end:]
        if changes:
            json.loads(raw)
            open(path, "w", encoding="utf-8", newline="").write(raw)
    refused += [f"@@{k}: there's no such question" for k in new]
    rows = [c for _, p in chapters_of(code) for c in choices_of(p)[1]]
    left = sum(bool(stands_out(c[2]["options"], c[2]["correctAnswer"])) for c in rows)
    longest = sum(visible(c[2]["options"][c[2]["correctAnswer"]]) > max(visible(o) for k, o in enumerate(c[2]["options"]) if k != c[2]["correctAnswer"]) for c in rows)
    print(f"{code.upper()}: {written} questions written, {len(refused)} refused. In {left} of {len(rows)}, the right answer still stands out. It's the longest in {100 * longest / max(1, len(rows)):.0f}% (a good share is 20% to 35%).")
    print("\n".join(refused))
    return 1 if refused else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    args = [a for a in sys.argv[1:] if a != "--all"]
    if args == ["list"]:
        show_list()
    elif args == ["hints"]:
        hint_list()
    elif len(args) == 2 and args[0] == "export-hints":
        export_hints(args[1])
    elif len(args) == 2 and args[0] == "apply-hints":
        sys.exit(apply_hints(args[1]))
    elif args[:1] == ["options"] and len(args) < 3:
        sys.exit(option_list("".join(args[1:])))
    elif len(args) == 2 and args[0] == "export-options":
        export_options(args[1])
    elif len(args) == 2 and args[0] == "apply-options":
        sys.exit(apply_options(args[1]))
    elif len(args) == 2 and args[0] == "export":
        export(args[1], "--all" in sys.argv)
    elif len(args) == 2 and args[0] == "apply":
        sys.exit(apply(args[1]))
    else:
        sys.exit(__doc__)
