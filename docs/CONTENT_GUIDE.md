# VEXT Content Authoring Guide

This guide is the single authoritative reference for writing modules and chapters as local JSON files for VEXT. Every rule here is enforced by `src/content/validation.ts` and `npm run validate:content`.

---

## 1. Folder Layout & Module Config

Modules are discovered automatically from `src/content/modules/*/config.json` and sorted by `order` (ascending).

```text
src/content/modules/
  <module-folder>/
    config.json
    chapters/
      01-<chapter-slug>.json
      02-<chapter-slug>.json
```

### `config.json` Fields

| Field | Type | Required | Description |
|---|---|---|---|
| `id` | `string` | Yes | Unique module identifier (e.g. `"linear-algebra"`). |
| `slug` | `string` | Yes | URL slug for the module. |
| `order` | `integer` | Yes | Sidebar and homepage display order (smaller numbers appear first). |
| `title` | `string` | Yes | Display title shown in the sidebar and dashboard. |
| `description` | `string` | No | Short summary of the module. |
| `devOnly` | `boolean` | No | When `true`, hidden in `NODE_ENV=production` unless `NEXT_PUBLIC_SHOW_TEST_CONTENT=true`. |
| `chapters` | `Array<{ id, slug, title }>` | Yes | Ordered list of chapters. Chapter *n* locks until chapter *n − 1* is completed. |

**Consistency rules enforced by the validator:**
- Every entry in `chapters[]` must have a matching file at `chapters/<slug>.json`.
- Inside `chapters/<slug>.json`, the top-level `"id"` and `"slug"` **must exactly match** the entry in `config.json`.
- Every `.json` file inside `chapters/` **must** be listed in `config.json` (no orphan files).

---

## 2. The 5 Learning Stages

Every chapter JSON has top-level `id`, `slug`, `title`, and `stages`:

```json
{
  "id": "my-chapter-id",
  "slug": "01-my-chapter",
  "title": "My Chapter Title",
  "stages": {
    "understand": { "blocks": [ ... ] },
    "reinforce": { "blocks": [ ... ], "practices": [ ... ] },
    "practice": {
      "tabs": {
        "math": { "questions": [ ... ] },
        "coding": { "questions": [ ... ] },
        "concept": { "questions": [ ... ] }
      }
    },
    "quiz": { "questions": [ ... ] },
    "apply": {
      "instruction": "...",
      "initialCode": "...",
      "tests": "...",
      "milestones": [ ... ]
    }
  }
}
```

| Stage | Pedagogical Role | Server Gate |
|---|---|---|
| **Understand** | First-principles explanations, interactive visualizers, and intuition anchors. | Learner checks reflection box and advances. |
| **Reinforce** | Guided worked prompts and mental models to solidify intuition before solo work. | Learner finishes review and advances. |
| **Practice** | Hands-on Math, Coding (Pyodide), and Concept exercises. | Server requires **every** math, coding, and concept exercise in the chapter to have at least one passing `Submission`. |
| **Test (Quiz)** | Multi-dimensional cognitive assessment graded on the server. | Server requires score **>= 80%** (`0.8`) across all quiz questions to unlock Apply and update `UserMastery`. |
| **Apply** | Design doc, Python implementation, automated Pyodide milestone gauntlet, and postmortem reflection. | Server requires **all** milestones passed and a reflection of **>= 50 characters** to mark the chapter completed. |

---

## 3. Block Registry (`understand.blocks` & `reinforce.blocks`)

Every block requires a unique `id` and a `type` from `BLOCK_TYPES` (`src/content/registry-keys.ts`).

| Type | Purpose | Key Fields | Minimal Example |
|---|---|---|---|
| `text` | Rich narrative prose via PortableText | `content` (PortableText blocks array) | `{"id":"b1","type":"text","content":[{"_type":"block","_key":"k1","style":"normal","markDefs":[],"children":[{"_type":"span","_key":"s1","text":"A vector has magnitude and direction.","marks":[]}]}]}` |
| `story` | Historical or motivating narrative | `title`, `content` | `{"id":"b2","type":"story","title":"Navigation","content":"A robot walks east then north."}` |
| `case-study` | Real-world industry application | `title`, `content` | `{"id":"b3","type":"case-study","title":"Search Ranking","content":"Embeddings score documents by dot product."}` |
| `analogy` | Everyday comparison to anchor intuition | `title`, `content` | `{"id":"b4","type":"analogy","title":"Scaling a Recipe","content":"Multiplying a vector by 2 doubles every ingredient."}` |
| `mental-model` | High-contrast takeaway card | `meta.anchor`, `content` | `{"id":"b5","type":"mental-model","meta":{"anchor":"Stretch, don't bend"},"content":"Positive scalars scale length without changing direction."}` |
| `formula-intuition` | Display LaTeX formula + plain-English intuition | `data.formula`, `content`, `meta.insight` | `{"id":"b6","type":"formula-intuition","data":{"formula":"c\\mathbf{v} = (cv_1, cv_2)"},"content":"Scalar multiplication","meta":{"insight":"Every coordinate multiplies by the same scalar $c$."}}` |
| `worked-example` | Numbered step-by-step derivation | `title`, `data` (`{label, content}[]`), `meta.insight` | `{"id":"b7","type":"worked-example","title":"Scale (2, 3) by 4","data":[{"label":"Step 1","content":"$4 \\cdot 2 = 8$"},{"label":"Step 2","content":"$4 \\cdot 3 = 12$"}],"meta":{"insight":"Result is $(8, 12)$."}}` |
| `pitfall` | Common mistake vs. correction | `meta.misconception`, `meta.correction` | `{"id":"b8","type":"pitfall","meta":{"misconception":"Negative scalars leave direction unchanged.","correction":"Negative scalars reverse the vector's direction."}}` |
| `counterexample` | High-contrast disproof of a false rule | `title`, `content`, `meta.misconception`, `meta.correction` | `{"id":"b9","type":"counterexample","title":"Zero scalar","content":"$0 \\cdot (3, 4) = (0, 0)$","meta":{"misconception":"Scaling preserves direction.","correction":"Multiplying by 0 collapses any vector to the origin."}}` |
| `socratic-prompt` | Self-check question with collapsible hint | `content`, `meta.insight` | `{"id":"b10","type":"socratic-prompt","content":"What is $-1 \\cdot (2, -5)$?","meta":{"insight":"$(-2, 5)$ — both signs flip."}}` |
| `prediction-prompt` | Type-before-reveal prediction card (non-graded) | `content`, `data.answer`, `data.explanation` | `{"id":"b11","type":"prediction-prompt","content":"What happens when $c = 0.5$?","data":{"answer":"The vector shrinks to half its length.","explanation":"Each component is halved."}}` |
| `think-aloud` | Expert reasoning speech bubble | `content` | `{"id":"b12","type":"think-aloud","content":"First I check the sign of the scalar, then its magnitude."}` |
| `comparison` | Structured comparison table | `data.headers`, `data.items` (`string[][]`) | `{"id":"b13","type":"comparison","data":{"headers":["Scalar","Effect"],"items":[["$c > 1$","Stretch"],["$0 < c < 1$","Shrink"]]}}` |
| `visualizer` | Embeds any registered visualizer lens | `title`, `data.lens`, `data.visualizerData` | `{"id":"b14","type":"visualizer","title":"Vector Scaling","data":{"lens":"geometry","visualizerData":{"vectors":[{"x":1,"y":2,"label":"v","color":"#7B287D"}]}}}` |
| `pipeline` | Shortcut to the `pipeline` visualizer | `title`, `data` (`nodes`/`steps`, `edges`) | `{"id":"b15","type":"pipeline","title":"Scaling Pipeline","data":{"nodes":[{"id":"v","label":"v","type":"input"},{"id":"out","label":"cv","type":"output"}]}}` |
| `comparator` | Shortcut to side-by-side `comparator` lens | `data.left`, `data.right`, `data.layout` | `{"id":"b16","type":"comparator","data":{"left":{"lens":"geometry","data":{"vectors":[{"x":1,"y":1}]}},"right":{"lens":"geometry","data":{"vectors":[{"x":2,"y":2}]}}}}` |
| `concept-map` | Structural diagram (defaults to `pipeline` lens) | `title`, `data.lens?`, `data.visualizerData` | `{"id":"b17","type":"concept-map","title":"Map","data":{"nodes":[{"id":"a","label":"Scalar","type":"input"},{"id":"b","label":"Vector","type":"output"}]}}` |
| `diagram` | Visual schematic (defaults to `graph` lens) | `title`, `data.lens?`, `data.visualizerData` | `{"id":"b18","type":"diagram","title":"Graph","data":{"nodes":[{"id":"n1","x":80,"y":120,"label":"x"},{"id":"n2","x":240,"y":120,"label":"cx"}],"edges":[{"from":"n1","to":"n2","label":"*c"}]}}` |
| `simulation` | Frame-by-frame animated `simulator` lens | `title`, `data.lens`, `data.frames`, `data.fps` | `{"id":"b19","type":"simulation","title":"Grow Vector","data":{"lens":"geometry","fps":2,"frames":[{"vectors":[{"x":1,"y":1}]},{"vectors":[{"x":2,"y":2}]}]}}` |

---

## 4. Visualizer Lenses (`VisualizerRegistry`)

When using `"type": "visualizer"`, set `data.lens` to one of the 13 keys below and provide the matching `data.visualizerData` shape:

| Lens | `visualizerData` Shape |
|---|---|
| `geometry` | `{ vectors?: [{ x, y, label?, color?, width? }], points?: [{ x, y, label?, color?, radius? }], lines?: [{ m, c, label?, color?, width?, dashed? }], gridSize?, showGrid?, xAxisLabel?, yAxisLabel? }` |
| `graph` | `{ nodes: [{ id, x, y, label?, color?, type?: 'circle'\|'rect', size?, value? }], edges: [{ from, to, label?, color?, width?, opacity? }], layout?: 'manual'\|'neural'\|'tree', viewBox?: { x, y, width, height } }` |
| `grid` | `{ rows: number, cols: number, cells: Array<Array<{ value: number, label?, color?, highlight? }>>, showLabels?, colorScale?: { min, max, startColor, endColor } }` |
| `pipeline` | `{ steps?: [{ id, label, type: 'data'\|'transform'\|'model'\|'eval'\|'deploy', description?, status? }], nodes?: [...], dataShapes?: Record<stepId, { label, color? }>, orientation?: 'horizontal'\|'vertical' }` |
| `interpreter` | `{ type: 'importance'\|'force'\|'saliency', items?: [{ feature, value, impact: 'positive'\|'negative'\|'neutral', description? }], baseValue?, prediction?, grid?: number[][] }` |
| `comparator` | `{ left: { lens, data, title? }, right: { lens, data, title? }, layout?: 'horizontal'\|'vertical', insight? }` |
| `simulator` | `{ lens: string, frames: Array<LensData>, fps?: number, loop?: boolean, autoPlay?: boolean, title? }` |
| `playground` | `{ lens: string, controls: [{ id, label, type: 'slider'\|'toggle'\|'select', min?, max?, step?, options?, default, description? }], initialData: LensData, mapping: Record<controlId, dotPath>, title? }` |
| `sandbox` | `{ initialCode?: string, language?: 'python' }` |
| `probability` | `{}` (interactive Gaussian slider visualizer; controls mean and standard deviation internally) |
| `loss` | Chart.js line/curve data `{ labels?: string[], values?: number[], datasets?: [...] }` rendered via `MLVisualizer` |
| `distribution` | Chart.js bar/histogram data `{ labels?: string[], values?: number[], datasets?: [...] }` rendered via `MLVisualizer` |
| `boundary` | Chart.js scatter/decision-boundary data `{ points?: [...], datasets?: [...] }` rendered via `MLVisualizer` |

---

## 5. Quiz Question Types (`stages.quiz.questions`)

Every chapter must have **at least 1 quiz question**. Every question requires `id`, `type`, `question`, `correctAnswer`, and `explanation`. Optional fields: `dimension`, `hint`, `code`, `image`.

| `type` | Required Extra Fields | `correctAnswer` Meaning | Grading Rule |
|---|---|---|---|
| `mcq`, `true-false`, `debugging`, `interpretation`, `model-selection`, `image-analysis` | `options: string[]` (min 2) | 0-based integer index into `options` | Exact integer equality |
| `numerical` | `tolerance?: number` (optional, >= 0) | Number or numeric string (e.g. `"5"`, `"0.67"`) | Parses signed decimals and simple fractions (`2/3`); passes when `|given - expected| <= tolerance` (default `1e-9`) |
| `interview`, `scenario` | — | `string[]` (min 2 rubric points) | Self-assessment checklist; passes when learner ticks >= 70% of the rubric points. Sent to browser as `rubric`. |
| `ordering` | `items: string[]` (min 2) | `number[]` permutation of `0..items.length - 1` | Exact array order match |

### Mastery Dimensions (`dimension`)

Set `dimension` to one of: `"Theory"`, `"Numerical"`, `"Coding"`, `"Practical"`, `"Intuition"`, `"Arch"`. When a learner passes a quiz (`>= 80%`), each dimension's accuracy increments the corresponding column in `UserMastery` (`theoryScore`, `numericalScore`, `codingScore`, `practicalScore`, `intuitionScore`, `architectureScore`).

---

## 6. Practice & Apply `tests`

### Practice Tabs (`stages.practice.tabs`)

- **Math** (`tabs.math.questions[]`): `{ id, type?, question, answer, hint?, tolerance? }`. Plain numbers/fractions use `tolerance` (default `1e-9`); symbolic expressions (e.g. `2x`) use `mathjs` simplification.
- **Coding** (`tabs.coding.questions[]`): `{ id, type?, instruction, initialCode, solution, tests, expected?, hints? }`.
- **Concept** (`tabs.concept.questions[]`): `{ id, question, options, correctAnswer, explanation?, hint? }`.

### Apply Stage (`stages.apply`)

Requires `instruction`, `tests` (full assert snippet), and `milestones[]` (min 1). Optional: `initialCode` and per-milestone `tests`.

### Writing Python `tests`

- `tests` is a Python snippet of `assert` statements (or `try/except` blocks for expected exceptions).
- At runtime in Pyodide, the learner's code executes first, and then `tests` runs **in the same `__main__` namespace**.
- A test passes if no exception is raised. Include descriptive messages on assertions when helpful.
- Never put `tests`, `solution`, `answer`, or `correctAnswer` into display text — `toPublicChapter()` strips those fields before sending props to the browser.

---

## 7. Authoring Rules

1. **Globally unique IDs per chapter:** every block, reinforce practice, practice question, quiz question, and apply milestone inside one chapter must have a distinct `id`.
2. **Escape LaTeX backslashes in JSON:** write `"$\\frac{1}{2}$"` as `"$\\frac{1}{2}$"` in prose -> `"$\\\\frac{1}{2}$"` inside a raw `.json` file (every `\` in LaTeX must be doubled as `\\` in JSON!).
3. **Keep explanations concise:** 1–3 clear sentences explaining *why* the answer is right.
4. **Images:** use stable HTTPS URLs or paths under `/public/...` (e.g. `"/images/..."`).
5. **Security:** never assume client code hides answers; rely on `correctAnswer`/`answer`/`solution`/`tests` fields so `toPublicChapter()` strips them cleanly.

---

## 8. Checking a New Chapter

1. Validate schema, IDs, lenses, block types, and module references:
   ```bash
   npm run validate:content
   ```
2. Preview all chapters without unlocking prerequisites sequentially:
   ```bash
   NEXT_PUBLIC_UNLOCK_ALL=true npm run dev
   ```
3. Open `http://localhost:3000/chapters/<your-slug>` and verify:
   - No red "Content error" dev banner appears.
   - Every stage renders cleanly and passes using the **Reset chapter (dev)** button in the footer.

---

## 9. AI Chapter Authoring Prompt Template

Copy and paste the prompt below along with a textbook section to generate a valid VEXT chapter JSON:

```text
You are authoring a VEXT learning chapter JSON from the textbook section below.

Output ONLY valid JSON matching these exact rules:
1. Top-level fields: "id", "slug", "title", "stages".
2. Every id across understand.blocks, reinforce.blocks, reinforce.practices, practice questions, quiz questions, and apply milestones MUST be unique within this chapter.
3. Double-escape all LaTeX backslashes in JSON strings (e.g., "\\\\mathbf{v}", "\\\\frac{1}{2}").
4. stages.understand.blocks: 6–12 blocks using ONLY valid BlockRegistry types:
   text, story, analogy, mental-model, formula-intuition, visualizer, worked-example, pitfall, socratic-prompt, prediction-prompt, comparison, counterexample, think-aloud, case-study, pipeline, comparator, concept-map, diagram, simulation.
   For type "visualizer", data.lens MUST be one of:
   geometry, boundary, graph, grid, simulator, interpreter, pipeline, comparator, playground, sandbox, probability, loss, distribution.
5. stages.reinforce: at least 1 mental-model block and 1 practice reflection item ({ id, instruction, solution, iconName }).
6. stages.practice.tabs:
   - math.questions: at least 1 item ({ id, type: "math-numerical", question, answer, hint, tolerance? }).
   - coding.questions: at least 1 item ({ id, type: "code-completion", instruction, initialCode, solution, tests, hints }). `tests` must be valid Python assert statements using NumPy that pass when `solution` is run first in the same namespace and fail on `initialCode`.
   - concept.questions: at least 1 item ({ id, question, options (min 2), correctAnswer (0-based int), explanation }).
7. stages.quiz.questions: 5 questions across varied types (mcq, true-false, numerical with optional tolerance, debugging with `code`, interview with 3-point `correctAnswer` array). Every question requires id, type, question, correctAnswer, explanation, and dimension (Theory | Numerical | Coding | Practical | Intuition | Arch).
8. stages.apply: instruction, initialCode, tests (Python asserts), and 3 milestones, each with { id, title, description, tests }.

Textbook section:
<PASTE TEXTBOOK SECTION HERE>
```
