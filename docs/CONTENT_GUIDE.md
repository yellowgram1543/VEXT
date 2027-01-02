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

Every chapter JSON has top-level `id`, `slug`, `title`, and `stages` (`apply` is **optional** — leaving it out gives a 4-stage chapter that completes when the Test is passed):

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
| `text` | Rich narrative prose (markdown string via `RichText`, or legacy PortableText array) | `content` (markdown string with `$...$` / `$$...$$`, `**bold**`, `` `code` ``, lists, links; or PortableText array) | `{"id":"b1","type":"text","content":"A **norm** measures size.\n\nFor example $\\|(3,4)\\|_2 = 5$."}` |
| `story` | Historical or motivating narrative | `title`, `content` | `{"id":"b2","type":"story","title":"Navigation","content":"A robot walks east then north."}` |
| `case-study` | Real-world industry application | `title`, `content` | `{"id":"b3","type":"case-study","title":"Search Ranking","content":"Embeddings score documents by dot product."}` |
| `analogy` | Everyday comparison to anchor intuition | `title`, `content` | `{"id":"b4","type":"analogy","title":"Scaling a Recipe","content":"Multiplying a vector by 2 doubles every ingredient."}` |
| `mental-model` | High-contrast takeaway card | `meta.anchor`, `content` | `{"id":"b5","type":"mental-model","meta":{"anchor":"Stretch, don't bend"},"content":"Positive scalars scale length without changing direction."}` |
| `formula-intuition` | Display LaTeX formula + optional symbol legend + intuition | `data.formula`, `data.symbols?` (`[{symbol, meaning}]`), `content`, `meta.insight` | `{"id":"b6","type":"formula-intuition","data":{"formula":"c\\mathbf{v} = (cv_1, cv_2)","symbols":[{"symbol":"c","meaning":"scalar multiplier"}]},"content":"Scalar multiplication","meta":{"insight":"Every coordinate multiplies by $c$."}}` |
| `worked-example` | Step-by-step derivation (reveals one step at a time) | `title`, `data` (`{label, content}[]`), `meta.insight` | `{"id":"b7","type":"worked-example","title":"Scale (2, 3) by 4","data":[{"label":"Step 1","content":"$4 \\cdot 2 = 8$"},{"label":"Step 2","content":"$4 \\cdot 3 = 12$"}],"meta":{"insight":"Result is $(8, 12)$."}}` |
| `pitfall` | Common mistake vs. correction | `meta.misconception`, `meta.correction` | `{"id":"b8","type":"pitfall","meta":{"misconception":"Negative scalars leave direction unchanged.","correction":"Negative scalars reverse the vector's direction."}}` |
| `counterexample` | High-contrast disproof of a false rule | `title`, `content`, `meta.misconception`, `meta.correction` | `{"id":"b9","type":"counterexample","title":"Zero scalar","content":"$0 \\cdot (3, 4) = (0, 0)$","meta":{"misconception":"Scaling preserves direction.","correction":"Multiplying by 0 collapses any vector to the origin."}}` |
| `socratic-prompt` | Reflection box + revealable insight (non-graded) | `content`, `meta.insight` | `{"id":"b10","type":"socratic-prompt","content":"What is $-1 \\cdot (2, -5)$?","meta":{"insight":"$(-2, 5)$ — both signs flip."}}` |
| `prediction-prompt` | Type or pick-an-option prediction before reveal (non-graded, recorded as block Submission) | `content`, `data.options?` (`string[]`), `data.answer`, `data.explanation` | `{"id":"b11","type":"prediction-prompt","content":"What happens when $c = 0.5$?","data":{"options":["Shrinks by half","Doubles"],"answer":"The vector shrinks to half its length.","explanation":"Each component is halved."}}` |
| `think-aloud` | Expert reasoning speech bubble | `content` | `{"id":"b12","type":"think-aloud","content":"First I check the sign of the scalar, then its magnitude."}` |
| `comparison` | Horizontally scrollable comparison table with sticky first column | `data.headers`, `data.items` (`string[][]`) | `{"id":"b13","type":"comparison","data":{"headers":["Scalar","Effect"],"items":[["$c > 1$","Stretch"],["$0 < c < 1$","Shrink"]]}}` |
| `visualizer` | Embeds any registered visualizer lens | `title`, `data.lens`, `data.visualizerData` | `{"id":"b14","type":"visualizer","title":"Vector Scaling","data":{"lens":"geometry","visualizerData":{"vectors":[{"x":1,"y":2,"label":"v","color":"#7B287D"}]}}}` |
| `pipeline` | Shortcut to the `pipeline` visualizer | `title`, `data` (`nodes`/`steps`, `edges`) | `{"id":"b15","type":"pipeline","title":"Scaling Pipeline","data":{"nodes":[{"id":"v","label":"v","type":"input"},{"id":"out","label":"cv","type":"output"}]}}` |
| `comparator` | Shortcut to side-by-side `comparator` lens | `data.left`, `data.right`, `data.layout` | `{"id":"b16","type":"comparator","data":{"left":{"lens":"geometry","data":{"vectors":[{"x":1,"y":1}]}},"right":{"lens":"geometry","data":{"vectors":[{"x":2,"y":2}]}}}}` |
| `concept-map` | Structural diagram (defaults to `pipeline` lens) | `title`, `data.lens?`, `data.visualizerData` | `{"id":"b17","type":"concept-map","title":"Map","data":{"nodes":[{"id":"a","label":"Scalar","type":"input"},{"id":"b","label":"Vector","type":"output"}]}}` |
| `diagram` | Visual schematic (defaults to `graph` lens) | `title`, `data.lens?`, `data.visualizerData` | `{"id":"b18","type":"diagram","title":"Graph","data":{"nodes":[{"id":"n1","x":80,"y":120,"label":"x"},{"id":"n2","x":240,"y":120,"label":"cx"}],"edges":[{"from":"n1","to":"n2","label":"*c"}]}}` |
| `simulation` | Frame-by-frame animated `simulator` lens | `title`, `data.lens`, `data.frames`, `data.fps` | `{"id":"b19","type":"simulation","title":"Grow Vector","data":{"lens":"geometry","fps":2,"frames":[{"vectors":[{"x":1,"y":1}]},{"vectors":[{"x":2,"y":2}]}]}}` |
| `callout` | Formal statement card (`definition`\|`theorem`\|`lemma`\|`example`\|`note`\|`warning`\|`key-idea`) with optional collapsible `proof` | `data.variant`, `data.label`, `data.body`, `data.proof?` | `{"id":"b20","type":"callout","data":{"variant":"definition","label":"Definition 1","body":"A **norm** measures vector size."}}` |
| `figure` | Local image/SVG from `public/content/<module>/` with click-to-zoom lightbox (no external URLs) | `data.src`, `data.alt`, `data.caption?`, `data.credit?`, `data.maxWidth?` | `{"id":"b21","type":"figure","data":{"src":"/content/test-lab/unit-balls-sample.svg","alt":"Unit balls","caption":"L1, L2, L-inf unit balls."}}` |
| `go-deeper` | Collapsed optional/advanced aside (supports 1 level of nested `data.blocks`) | `title`, `content?`, `data.level` (`optional`\|`advanced`), `data.blocks?` | `{"id":"b22","type":"go-deeper","title":"General p-norm","content":"For $p \\ge 1$...","data":{"level":"optional"}}` |
| `summary` | Key takeaways + display LaTeX formula grid | `title?`, `data.points`, `data.formulas?` | `{"id":"b23","type":"summary","data":{"points":["Homogeneity, triangle inequality, positive definiteness."],"formulas":["\\|\\mathbf{x}\\|_2 = \\sqrt{\\sum_i x_i^2}"]}}` |
| `quick-check` | Non-gating inline graded question (`numeric`\|`choice`\|`multi`\|`matrix`) via `/api/check-answer` | `data.question`, `data.format`, `data.answer` (secret), `data.options?`, `data.rows?`, `data.cols?`, `data.tolerance?`, `data.explanation?` | `{"id":"b24","type":"quick-check","data":{"question":"What is $\\|(-2,5)\\|_1$?","format":"numeric","answer":"7","explanation":"$|-2|+|5|=7$."}}` |
| `runnable-code` | In-browser Pyodide Python demo with package preloading and matplotlib PNG capture | `title?`, `data.code`, `data.editable?`, `data.packages?`, `data.expectedOutput?` | `{"id":"b25","type":"runnable-code","title":"Try it","data":{"code":"import numpy as np\nprint(np.linalg.norm([3,4]))","packages":["numpy"],"expectedOutput":"5.0"}}` |
| `fill-step` | Step-by-step derivation with gated blank step(s) | `title?`, `data.steps[]`, `data.explanation?` | `{"id":"b26","type":"fill-step","data":{"steps":[{"content":"$3^2+4^2$"},{"blank":true,"prompt":"$=$ ?","format":"numeric","answer":"25"}]}}` |
| `spot-the-error` | Clickable math or code lines with 1 erroneous line (`errorLine` 0-based, secret) | `title?`, `data.mode` (`math`\|`code`), `data.lines[]`, `data.errorLine`, `data.explanation` | `{"id":"b27","type":"spot-the-error","data":{"mode":"math","lines":["$2^2=4$","$2^2=2$"],"errorLine":1,"explanation":"$2^2=4$, not 2."}}` |
| `flip-cards` | Tap/keyboard/swipe flashcards with "Got it / Review again" | `title?`, `data.cards[{front, back}]`, `data.shuffle?` | `{"id":"b28","type":"flip-cards","data":{"cards":[{"front":"$\\ell_1$","back":"Sum of absolute values"}],"shuffle":true}}` |
| `drag-order` | Drag/tap/keyboard ordering exercise (public copy shuffled; `correctOrder` secret) | `title?`, `data.items[]`, `data.correctOrder[]`, `data.explanation?` | `{"id":"b29","type":"drag-order","data":{"items":["First","Second"],"correctOrder":[0,1]}}` |
| `matching` | Pair left and right columns (right column shuffled; `correctPairs` secret) | `title?`, `data.left[]`, `data.right[]`, `data.correctPairs`, `data.explanation?` | `{"id":"b30","type":"matching","data":{"left":["MSE","MAE"],"right":["Robust","Squared"],"correctPairs":[[0,1],[1,0]]}}` |
| `code-trace` | Deterministic line-by-line code stepper with changed-variable table and optional `predict` checks (`answer` secret) | `title?`, `data.code`, `data.trace[{line, vars, note?}]`, `data.predict?` | `{"id":"b31","type":"code-trace","data":{"code":"x=2\nx=x*3","trace":[{"line":1,"vars":{"x":2}},{"line":2,"vars":{"x":6}}]}}` |
| `explain-back` | Free-text explanation (`minChars`) revealing hidden `modelAnswer` + self-check `rubric` | `title?`, `data.prompt`, `data.minChars?`, `data.modelAnswer` (secret), `data.rubric[]` | `{"id":"b32","type":"explain-back","data":{"prompt":"Explain L1 sparsity.","minChars":40,"modelAnswer":"...","rubric":["Diamond ball"]}}` |

---

## 4. Existing lenses (`VisualizerRegistry`)

When using `"type": "visualizer"`, set `data.lens` to one of the 13 registered lenses below and provide a `data.visualizerData` object matching its validated Zod schema in `src/content/validation.ts`:

### `geometry`
2D coordinate plane with arrows, points, infinite lines, finite segments, polygons, and circles.
```json
{
  "gridSize": 5,
  "range": { "x": [-4, 6], "y": [-4, 6] },
  "showGrid": true,
  "xAxisLabel": "x1",
  "yAxisLabel": "x2",
  "vectors": [{ "x": 3, "y": 4, "label": "v", "color": "#7B287D", "width": 3 }],
  "points": [{ "x": 3, "y": 4, "label": "(3,4)", "color": "#330C2F", "radius": 4 }],
  "lines": [{ "m": 0.5, "c": 1, "label": "y = 0.5x + 1", "color": "#330C2F", "dashed": true }],
  "segments": [{ "from": [0, 0], "to": [3, 0], "color": "#E07A5F", "dashed": true, "label": "3" }],
  "polygons": [{ "points": [[1, 0], [0, 1], [-1, 0], [0, -1]], "color": "#7B287D", "fill": "rgba(123,40,125,0.12)", "label": "L1 ball" }],
  "circles": [{ "center": [0, 0], "radius": 1, "color": "#330C2F", "dashed": true, "label": "L2 ball" }]
}
```
All keys are optional. When `range` is omitted, both axes default to `[-gridSize, gridSize]` (`gridSize` defaults to `10`).

### `grid`
2D cell matrix / heatmap grid.
```json
{
  "rows": 2,
  "cols": 2,
  "showLabels": true,
  "colorScale": { "min": 0, "max": 1, "startColor": "#ffffff", "endColor": "#F1D6FF" },
  "cells": [
    [{ "value": 1, "label": "1", "highlight": true }, { "value": 0, "label": "0" }],
    [{ "value": 0, "label": "0" }, { "value": 1, "label": "1", "highlight": true }]
  ]
}
```

### `graph`
Directed node-and-edge diagram in SVG coordinates.
```json
{
  "layout": "manual",
  "viewBox": { "x": 0, "y": 0, "width": 400, "height": 220 },
  "nodes": [
    { "id": "x", "x": 80, "y": 110, "label": "x", "type": "circle", "size": 36, "color": "#7B287D" },
    { "id": "y", "x": 300, "y": 110, "label": "y", "type": "rect", "size": 40, "color": "#330C2F" }
  ],
  "edges": [
    { "from": "x", "to": "y", "label": "W", "color": "#330C2F", "width": 2, "opacity": 0.7 }
  ]
}
```

### `pipeline`
Sequential multi-step ML pipeline (`steps` or `nodes`, optional `edges`, `dataShapes`, `orientation`).
```json
{
  "orientation": "horizontal",
  "steps": [
    { "id": "in", "label": "Input", "type": "data", "status": "completed", "description": "Raw features" },
    { "id": "tr", "label": "Normalize", "type": "transform", "status": "active" },
    { "id": "out", "label": "Predict", "type": "model", "status": "pending" }
  ],
  "dataShapes": { "in": { "label": "(N, d)" } }
}
```
Valid step `type` values: `data`, `input`, `transform`, `process`, `model`, `eval`, `deploy`, `output`.

### `comparator`
Side-by-side comparison of any two registered lenses (`left`/`right`, or aliases `itemA`/`itemB`).
```json
{
  "layout": "horizontal",
  "insight": "Compare unit balls side by side.",
  "left": { "lens": "geometry", "title": "L1", "data": { "gridSize": 2, "polygons": [{ "points": [[1,0],[0,1],[-1,0],[0,-1]] }] } },
  "right": { "lens": "geometry", "title": "L2", "data": { "gridSize": 2, "circles": [{ "center": [0,0], "radius": 1 }] } }
}
```

### `simulator`
Frame-by-frame playback wrapping any registered lens.
```json
{
  "lens": "geometry",
  "title": "Vector Scaling",
  "fps": 2,
  "loop": true,
  "autoPlay": false,
  "frames": [
    { "gridSize": 5, "vectors": [{ "x": 1, "y": 1, "label": "1v" }] },
    { "gridSize": 5, "vectors": [{ "x": 2, "y": 2, "label": "2v" }] }
  ]
}
```

### `playground`
Interactive controls (`slider` | `toggle` | `select`) mapped via dot-paths onto any registered lens's `initialData`.
```json
{
  "lens": "geometry",
  "title": "Line Slope Lab",
  "controls": [
    { "id": "slope", "label": "Slope m", "type": "slider", "min": -3, "max": 3, "step": 0.5, "default": 1 }
  ],
  "initialData": { "gridSize": 5, "lines": [{ "m": 1, "c": 0, "color": "#7B287D" }] },
  "mapping": { "slope": "lines[0].m" }
}
```

### `sandbox`
Interactive in-browser Python (Pyodide) code playground.
```json
{ "language": "python", "initialCode": "import numpy as np\nprint(np.linalg.norm([3, 4]))" }
```

### `probability`
Interactive Gaussian density plot with mean (`mean`, default `0`) and standard deviation (`stdDev`, default `1`) sliders.
```json
{ "mean": 0, "stdDev": 1 }
```

### `boundary`
2D scatter plot with two classes and a decision boundary (Chart.js via `MLVisualizer`). Deterministic fallback uses `seed` (default `42`).
```json
{
  "xAxisLabel": "x1",
  "yAxisLabel": "x2",
  "classA": [{ "x": 0.2, "y": 0.3 }, { "x": 0.3, "y": 0.2 }],
  "classB": [{ "x": 0.7, "y": 0.8 }, { "x": 0.8, "y": 0.7 }],
  "boundary": [{ "x": 0, "y": 1 }, { "x": 1, "y": 0 }]
}
```

### `loss`
Training and optional validation loss curves (Chart.js via `MLVisualizer`).
```json
{
  "labels": ["E1", "E2", "E3", "E4"],
  "trainLoss": [0.9, 0.5, 0.25, 0.12],
  "valLoss": [0.95, 0.58, 0.35, 0.38],
  "xAxisLabel": "Epoch",
  "yAxisLabel": "Loss"
}
```

### `distribution`
Bar histogram / frequency chart (Chart.js via `MLVisualizer`).
```json
{
  "labels": ["-2", "-1", "0", "1", "2"],
  "values": [2, 8, 16, 8, 2],
  "xAxisLabel": "Bin",
  "yAxisLabel": "Count"
}
```

### `interpreter`
Model explanation view (`type`: `importance` | `force` | `saliency`).
```json
{
  "type": "importance",
  "items": [
    { "feature": "Income", "value": 0.45, "impact": "positive" },
    { "feature": "Debt ratio", "value": 0.3, "impact": "negative" }
  ]
}
```
For `type: "force"`, pass `baseValue` (0–1) and `prediction` (0–1). For `type: "saliency"`, pass `grid: number[][]`.

### `matrix-transform` (Tier 1)
Interactive 2×2 linear transformation of the grid, unit square, basis vectors, and optional vectors, with determinant readout, interpolation slider ($I \to A$), and presets.
```json
{
  "matrix": [[1, 1], [0, 1]],
  "editable": true,
  "show": ["grid", "basis", "unit-square", "determinant"],
  "vectors": [{ "x": 1, "y": 2, "label": "v", "color": "#7B287D" }],
  "animate": true,
  "presets": [
    { "label": "Shear", "matrix": [[1, 1], [0, 1]] },
    { "label": "Rotate 90°", "matrix": [[0, -1], [1, 0]] },
    { "label": "Singular", "matrix": [[1, 2], [2, 4]] }
  ]
}
```

### `row-reduction` (Tier 1)
Step-by-step Gaussian elimination with exact rational (`mathjs` fraction) arithmetic, pivot highlighting, and REF/RREF detection.
```json
{
  "matrix": [[2, 1, -1, 8], [-3, -1, 2, -11], [-2, 1, 2, -3]],
  "augmented": true,
  "mode": "guided",
  "steps": [
    { "op": "scale", "row": 0, "factor": "1/2" },
    { "op": "add", "target": 1, "source": 0, "factor": "3" },
    { "op": "swap", "a": 1, "b": 2 }
  ]
}
```
Set `"mode": "free"` to let learners pick row operations themselves.

### `unit-ball` (Tier 1)
Interactive $\ell_p$ unit ball explorer with $p$-slider ($0.5 \to \infty$, flagging $p < 1$ as non-convex), draggable vector with live $\ell_1$/$\ell_2$/$\ell_\infty$/$\ell_p$ readouts, and optional concentric contours.
```json
{
  "norms": ["1", "2", "inf"],
  "pSlider": true,
  "vector": { "x": 0.6, "y": 0.8, "draggable": true },
  "showContours": false
}
```

### `eigen-explorer` (Tier 2)
Drag unit vector $\mathbf{v}$ around the unit circle while $A\mathbf{v}$ updates live; flashes `"Eigenvector! λ = ..."` within 2° of alignment, or notes rotation when eigenvalues are complex.
```json
{
  "matrix": [[2, 1], [1, 2]],
  "editable": true,
  "showEigenvectors": "on-request"
}
```

### `function-plot` (Tier 2)
Formula-driven 2D function plotter using safe `mathjs` evaluation, parameter sliders, hover coordinates, discontinuity breaks, optional `taylor` approximation slider, and optional `shadeBetween`.
```json
{
  "x": { "min": -3, "max": 3, "label": "x" },
  "y": { "min": -2, "max": 10, "label": "f(x)" },
  "params": [{ "name": "a", "min": -3, "max": 3, "step": 0.1, "value": 1, "label": "a" }],
  "functions": [
    { "expr": "x^2", "label": "$f(x) = x^2$", "color": "#7B287D" },
    { "expr": "2*a*(x - a) + a^2", "label": "tangent at $a$", "color": "#E07A5F", "dashed": true }
  ],
  "points": [{ "x": "a", "y": "a^2", "label": "$(a, a^2)$" }]
}
```

### `gradient-field` (Tier 2)
2D level-set contours and gradient vector field for a mathjs expression `expr`, with a draggable probe showing $f(x,y)$, $+\nabla f$, $\|\nabla f\|_2$, and steepest descent $-\nabla f / \|\nabla f\|$.
```json
{
  "expr": "x^2 + 3*y^2",
  "range": { "x": [-3, 3], "y": [-3, 3] },
  "show": ["contours", "arrows"],
  "probe": { "x": 1.5, "y": 1, "draggable": true }
}
```

### `computation-graph` (Tier 2)
Auto-laid-out DAG with forward and reverse-mode autodiff (`input`, `add`, `sub`, `mul`, `div`, `pow`, `exp`, `log`, `sin`, `cos`, `relu`, `sigmoid`, `tanh`, `square`), editable input values, and local derivatives on edges.
```json
{
  "nodes": [
    { "id": "x", "op": "input", "value": 2 },
    { "id": "y", "op": "input", "value": 3 },
    { "id": "m", "op": "mul", "inputs": ["x", "y"] },
    { "id": "s", "op": "sin", "inputs": ["m"] },
    { "id": "out", "op": "add", "inputs": ["s", "x"] }
  ],
  "mode": "forward-then-backward"
}
```

### `bayes-box` (Tier 3)
Unit square split by `prior` and conditional likelihoods (`likelihood`, `falsePositive`), showing natural frequencies out of `population`, sliders for each probability, and the live posterior formula $P(H \mid E)$.
```json
{
  "hypothesis": "Has disease",
  "evidence": "Test positive",
  "prior": 0.01,
  "likelihood": 0.95,
  "falsePositive": 0.05,
  "editable": true,
  "population": 1000
}
```

### `distribution-lab` (Tier 3)
Interactive probability distribution lab (`bernoulli`, `binomial`, `uniform`, `normal`, `exponential`, `poisson`, `beta`, `normal2d`) with parameter sliders, deterministic seeded sampling & histogram converging to the PDF/PMF, optional CDF chart, and optional `"clt": true` mode.
```json
{
  "distribution": "normal",
  "params": { "mu": 0, "sigma": 1 },
  "editable": ["mu", "sigma"],
  "sample": { "enabled": true, "maxN": 2000, "seed": 42 },
  "show": ["pdf", "cdf", "histogram", "mean"]
}
```

### `constraint-plot` (Tier 3)
Constrained optimization visualizer showing contours of `objective` $f(x, y)$, the curve `constraint` $g(x, y) = 0$, a draggable (and slider-operable) point locked onto $g = 0$, and live $\nabla f$ / $\nabla g$ arrows highlighting the Lagrange condition $\nabla f \parallel \nabla g$.
```json
{
  "objective": "x*y",
  "constraint": "2*x + 2*y - 20",
  "range": { "x": [0, 10], "y": [0, 10] },
  "showGradients": true
}
```

### `optimizer-race` (Tier 3)
Animated 2D optimization comparison on `bowl`, `elongated`, `rosenbrock`, `saddle`, `himmelblau`, or a custom mathjs `expr`, supporting `gd`, `momentum`, and `adam`, optional `sgdNoise`, play/pause/step controls, editable learning rates, and a live loss-vs-step chart.
```json
{
  "surface": "rosenbrock",
  "start": [-1.5, 2],
  "optimizers": [
    { "type": "gd", "lr": 0.001, "label": "GD" },
    { "type": "momentum", "lr": 0.001, "beta": 0.9, "label": "Momentum" },
    { "type": "adam", "lr": 0.05, "label": "Adam" }
  ],
  "steps": 500,
  "editable": ["lr"]
}
```

### `scatter-fit` (Tier 4)
Least-squares linear regression scatter plot with draggable points, vertical residuals, live MSE & $R^2$, and optional `manualLine` sliders ($w, b$) to race against OLS.
```json
{
  "points": [[1, 2.1], [2, 3.9], [3, 6.2]],
  "fit": "linear",
  "showResiduals": true,
  "draggablePoints": true,
  "manualLine": { "enabled": true, "w": 1, "b": 0 }
}
```

### `fit-lab` (Tier 4)
Seeded polynomial regression + optional Ridge ($\lambda$ log slider) lab with degree slider and side train-vs-validation MSE U-curve.
```json
{
  "trueFunction": "sin(2*x)",
  "noise": 0.2,
  "n": 20,
  "seed": 7,
  "degree": { "min": 1, "max": 15, "value": 3 },
  "regularization": { "enabled": true, "type": "ridge", "lambda": 0 },
  "showErrorCurve": true
}
```

### `threshold-slider` (Tier 4)
Binary score histogram (raw arrays or `{ "generate": { "nPos", "nNeg", "separation", "seed" } }`) with threshold slider, live confusion matrix, Precision/Recall/F1/Accuracy, and ROC curve with AUC.
```json
{
  "scores": { "positive": [0.9, 0.8, 0.75, 0.4], "negative": [0.6, 0.3, 0.2, 0.1, 0.05] },
  "threshold": 0.5,
  "show": ["histogram", "confusion", "metrics", "roc"]
}
```

### `boundary-painter` (Tier 4)
2D classification canvas (`blobs`, `moons`, `circles`, `xor`, or `custom` `points`) with click-to-add points and live in-browser TS classifiers (`logistic`, `knn`, `svm-rbf`, `tree`), parameter sliders, and train accuracy.
```json
{
  "dataset": "moons",
  "seed": 1,
  "models": ["logistic", "knn", "svm-rbf", "tree"],
  "params": { "knn": { "k": 5 }, "svm-rbf": { "C": 1, "gamma": 1 }, "tree": { "maxDepth": 3 } },
  "allowDrawing": true
}
```

### `tree-viewer` (Tier 4)
Top-down collapsible decision tree diagram with optional `predict` input vector that highlights and animates the root-to-leaf decision path.
```json
{
  "tree": {
    "feature": "petal_length", "threshold": 2.45, "gini": 0.667, "samples": 150,
    "left": { "leaf": true, "class": "setosa", "samples": 50, "gini": 0 },
    "right": { "leaf": true, "class": "other", "samples": 100 }
  },
  "predict": { "petal_length": 5.1 }
}
```

### `cluster-animator` (Tier 4)
Step-by-step `kmeans` (`random` / `kmeans++`) and `gmm-em` (covariance ellipses + soft responsibility colors) clustering animator with Play/Step/Re-seed controls and Inertia / Log-Likelihood chart.
```json
{
  "algorithm": "kmeans",
  "k": 3,
  "dataset": "blobs",
  "seed": 4,
  "init": "random",
  "showInertia": true
}
```

### `nn-playground` (Tier 5)
Small in-browser TypeScript neural network playground (`circles`, `moons`, `blobs`, `xor`) with editable hidden layers, activation (`tanh`, `relu`, `sigmoid`), learning rate, weight-colored edges, hidden-neuron mini heat-maps, output decision region, and train/test loss curves.
```json
{
  "dataset": "circles",
  "hiddenLayers": [4, 2],
  "activation": "tanh",
  "learningRate": 0.03,
  "editable": ["hiddenLayers", "activation", "learningRate"],
  "seed": 0
}
```

### `conv-stepper` (Tier 5)
Interactive 2D convolution stepper over a numeric `input` grid (or grayscale `image`), showing the sliding kernel, element-wise products and sum, live output-size formula $\lfloor (n + 2p - k)/s \rfloor + 1$, stride/padding toggles, and filter presets (`edge-vertical`, `edge-horizontal`, `blur`, `sharpen`).
```json
{
  "input": [[0,0,0,0,0],[0,1,1,1,0],[0,1,0,1,0],[0,1,1,1,0],[0,0,0,0,0]],
  "kernel": [[1,0,-1],[1,0,-1],[1,0,-1]],
  "stride": 1,
  "padding": 0,
  "editable": ["kernel", "stride", "padding"],
  "presets": ["edge-vertical", "edge-horizontal", "blur", "sharpen"]
}
```

### `unroll-viewer` (Tier 5)
Folded and unrolled `rnn` / `lstm` / `gru` sequence visualizer showing internal gates, LSTM cell-state highway, and optional `showGradients` BPTT backward pass with gradient-clipping toggle.
```json
{
  "cell": "rnn",
  "sequence": ["the", "cat", "sat"],
  "showGradients": true
}
```

### `attention-viewer` (Tier 5)
Self-attention matrix heat-map and BertViz-style token-to-token lines view, with optional multi-head `heads` tabs and `causalMask` toggle. Every row must sum to `1.0` (±0.02, enforced by validator).
```json
{
  "tokens": ["The", "cat", "sat"],
  "weights": [[0.6, 0.3, 0.1], [0.2, 0.6, 0.2], [0.1, 0.3, 0.6]],
  "heads": null,
  "causalMask": false
}
```

### `tensor-shape` (Tier 5)
Scaled stacked tensor-shape pipeline visualizer with optional server-graded `quiz` steps (`answer` is stripped by `toPublicChapter()` and checked via `POST /api/check-answer`).
```json
{
  "steps": [
    { "label": "Input batch", "shape": [32, 3, 28, 28] },
    { "label": "Conv 3→16, k=3, p=1", "shape": [32, 16, 28, 28] },
    { "label": "MaxPool 2", "shape": [32, 16, 14, 14] },
    { "label": "Flatten", "shape": [32, 3136] }
  ],
  "quiz": [{ "atStep": 2, "answer": [32, 16, 14, 14] }]
}
```

---

## 5. Quiz Question Types (`stages.quiz.questions`)

Every chapter must have **at least 1 quiz question**. Every question requires `id`, `type`, `question`, `correctAnswer`, and `explanation`. Optional fields: `dimension`, `hint`, `code`, `image`.

| `type` | Required Extra Fields | `correctAnswer` Meaning | Grading Rule |
|---|---|---|---|
| `mcq`, `true-false`, `debugging`, `interpretation`, `model-selection`, `image-analysis` | `options: string[]` (min 2) | 0-based integer index into `options` | Exact integer equality |
| `multi-select` | `options: string[]` (min 2) | `number[]` (0-based indices of all correct options) | Exact set equality (order does not matter) |
| `numerical` | `tolerance?: number` (optional, >= 0) | Number, numeric string (e.g. `"5"`, `"0.67"`), or a range (`"0.85..0.95"`) | Within `tolerance`, or inside the range. See [Number Answers](#number-answers-ranges-and-rounding) |
| `matrix` | `rows: int`, `cols: int`, `tolerance?: number` | 2D numeric/string array (`rows × cols`) | Same shape and every entry within `tolerance` (accepts fractions like `1/2`) |
| `interview`, `scenario` | — | `string[]` (min 2 rubric points) | Self-assessment checklist; passes when learner ticks >= 70% of the rubric points. Sent to browser as `rubric`. |
| `ordering` | `items: string[]` (min 2) | `number[]` permutation of `0..items.length - 1` | Drag/tap/keyboard reorder UI (displayed shuffled); exact array order match |

### The Options Are Shuffled

The server shuffles the options of single-choice questions when it loads a chapter (`src/lib/option-shuffle.ts`): in the quiz, in the concept tab of Practice, and in prediction prompts. `correctAnswer` moves along, so in the JSON it stays the index into `options` as you wrote them. The order is the same on every visit.

So **never refer to an option by its place** (*the third one*, *option B*) in a question or an explanation. Say what's in it. An option such as *None of them* or *Neither* stays at the end if you put it there. True/false and multi-select questions aren't shuffled.

### Good Options: The Right Answer Doesn't Stand Out

In January 2027, the right answer was the longest option in about 80% of all single-choice questions, so a reader could pass a quiz without reading it. When you write options:

- **The right answer contains only the answer.** The reason belongs in `explanation`. Not *When group `j` is empty: the mean of nothing isn't defined; keep the old centre*, but *When no example belongs to group `j`*.
- **A wrong option is a mistake that somebody really makes:** a mixed-up term, a forgotten condition, a true sentence that doesn't answer the question. *When `k` is odd* fools nobody.
- **A wrong option is certainly wrong.** If an expert could defend it, take another one.
- **All the options look alike:** about the same length, the same kind of sentence, and the same amount of detail. The right one is the longest in about a quarter of the questions, not always and not never.

`python3 scripts/content/prose.py options D2.1` checks a chapter, and `verify_chapter.py` prints a note. The program only sees the length. Whether a wrong option is really wrong has to be checked by a person.

### Number Answers: Ranges and Rounding

The same rules hold wherever a learner types a number: quiz, practice (`math-numerical`), quick checks, fill-in steps, code traces, and every cell of a matrix. The code is `compareNumericWithTolerance` in `src/lib/quiz-grading.ts`.

**What the author writes as the expected answer:**

| You write | Accepted |
|---|---|
| `"0.85..0.95"` | Everything from 0.85 to 0.95, both ends included. Use this when the result varies from run to run (accuracy, loss, time). |
| `"0.67"` with `"tolerance": 0.01` | Everything closer to 0.67 than 0.01, such as `0.666` or `0.675`. Don't rely on the exact edge (`0.66`); use a range if it matters |
| `"0.33"` without a tolerance | Everything that rounds to it, such as `0.333` or `1/3` (only for strings with two or more decimals) |
| `"5"` or `"0.5"` without a tolerance | Only this number (`1e-9`) |

A `tolerance` next to a range widens it at both ends, so normally leave it out.

**What the learner may type:** `0.9`, `-3`, `2/3`, `1,200`, `1e-5`, and `97%` (counts as 97 and as 0.97).

**In Apply,** the tests are Python, so write the range there: `assert 0.9 <= accuracy <= 1`. For output pasted from a notebook, use `output_test(..., allow={0: (0.9, 1.0)})` from `scripts/content/notebook_kit.py`.

Use a range only for results that really vary. Something that can be calculated by hand keeps its exact answer, and the question says how many decimals to give.

### Mastery Dimensions (`dimension`)

Set `dimension` to one of: `"Theory"`, `"Numerical"`, `"Coding"`, `"Practical"`, `"Intuition"`, `"Arch"`. When a learner passes a quiz (`>= 80%`), each dimension's accuracy increments the corresponding column in `UserMastery` (`theoryScore`, `numericalScore`, `codingScore`, `practicalScore`, `intuitionScore`, `architectureScore`).

---

## 6. Practice & Apply `tests`

### Practice Tabs (`stages.practice.tabs`)

- **Math** (`tabs.math.questions[]`):
  - Numerical: `{ id, type: "math-numerical", question, answer, hint?, tolerance? }`. `answer` may be a range such as `"0.85..0.95"` ([rules](#number-answers-ranges-and-rounding)).
  - Matrix: `{ id, type: "math-matrix", question, rows, cols, answer, hint?, tolerance? }`.
  - Symbolic expression (Q4): `{ id, type: "math-expression", question, answer, variables: ["x"], hint?, tolerance? }` — live KaTeX preview, compared at 5 seeded points (default tolerance `1e-6`), and syntax errors don't mark the learner wrong.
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
   UNLOCK_ALL=true npm run dev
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
   - math.questions: at least 1 item ({ id, type: "math-numerical", question, answer, hint, tolerance? }). If a result varies from run to run, answer may be a range: "0.85..0.95".
   - coding.questions: at least 1 item ({ id, type: "code-completion", instruction, initialCode, solution, tests, hints }). `tests` must be valid Python assert statements using NumPy that pass when `solution` is run first in the same namespace and fail on `initialCode`.
   - concept.questions: at least 1 item ({ id, question, options (min 2), correctAnswer (0-based int), explanation }).
7. stages.quiz.questions: 5 questions across varied types (mcq, true-false, numerical with optional tolerance, debugging with `code`, interview with 3-point `correctAnswer` array). Every question requires id, type, question, correctAnswer, explanation, and dimension (Theory | Numerical | Coding | Practical | Intuition | Arch).
8. stages.apply: instruction, initialCode, tests (Python asserts), and 3 milestones, each with { id, title, description, tests }.

Textbook section:
<PASTE TEXTBOOK SECTION HERE>
```
