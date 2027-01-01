# VEXT Component Specification

**Audience:** Antigravity (builds the components) and the lesson writer (Claude, who writes every chapter JSON in `docs/CURRICULUM.md`).
**Purpose:** a fixed contract between the two. Every component here has an exact JSON format. Antigravity builds the component to accept exactly that JSON. The lesson writer only uses components whose status is ✅ in the table in section 2.

Read with:
- `docs/PHASE_1_PLATFORM_READINESS.md`: platform tasks. **All of T1–T17 are done** (PR #2 merged; PR #3 with T10–T17 on branch `phase-1`). This spec builds on that.
- `docs/CONTENT_GUIDE.md`: the authoring reference written in T17. Each component, once ✅, gets an entry there.
- `docs/PHASE_1_NOTES.md`: decisions made during Phase 1.
- `docs/CURRICULUM.md`: which chapter needs which component first.
- `src/content/modules/analytic-geometry/chapters/01-norms.json`: a complete real chapter.

---

## 0. Rules for every component (read first)

1. **Content-driven, no hardcoded content.** A component renders only what its JSON gives it. No demo data inside components. If a field is missing, render a small grey "missing: `fieldName`" note in development and nothing in production. Never crash the page.
2. **Two kinds of entry in a stage:**
   - **Block:** `{ "id", "type", "title"?, "content"?, "data"?, "meta"? }`, registered in `BlockRegistry` (`src/components/blocks/index.tsx`).
   - **Visualizer:** a block with `"type": "visualizer"` and `"data": { "lens": "<name>", "visualizerData": { ... } }`, registered in `VisualizerRegistry` (`src/components/visualizers/index.tsx`).

   Follow these envelopes exactly. All per-component fields go inside `data` (or `data.visualizerData` for visualizers).
3. **Rich text everywhere.** Every human-readable string field (`content`, `title`, `question`, option text, `explanation`, labels, captions) is rendered with **`RichText`** (component C0.1). This means the lesson writer can always use `$inline$` / `$$block$$` LaTeX, `**bold**`, `*italic*`, `` `code` `` and simple lists in any text field.
4. **Answers stay on the server.** Any field named `answer`, `answers`, `correctAnswer`, `correctOrder`, `correctPairs`, `solution`, `expected`, `tests`, `errorLine` or `modelAnswer` is a **secret field**.
   - `toPublicChapter()` (`src/lib/public-chapter.ts`) already strips these from Practice, Quiz and Apply. **It does not yet look inside Understand/Reinforce blocks**; that is task C0.7.
   - Interactive blocks check answers through `POST /api/check-answer` with `kind: "block"` and the block's `id` (also added in C0.7). This records a `Submission`.
   - Exceptions, as decided in `PHASE_1_NOTES.md`: the interview/scenario rubric (sent as `rubric`), and `prediction-prompt` answers (not graded, so left public).
5. **Understand/Reinforce interactions don't gate progress.** Interactive blocks in those stages give feedback and are recorded (for the mistake log, F5), but never block "continue". Only Practice, Test and Apply gate (Phase 1 tasks T7/T8).
6. **Safe maths evaluation.** Any formula in content (e.g. `"y": "a*sin(b*x)"`) is evaluated with `mathjs` `compile()` in a limited scope (the variables listed in the JSON plus standard functions). **Never** use `eval`, `new Function` or `dangerouslySetInnerHTML` with content strings.
7. **Design system.** Use the Neo-Brutalist classes already in the codebase (`border-3 border-brand-dark rounded-neo shadow-[6px_6px_0px_0px_#330C2F]`, brand colours `#330C2F`, `#7B287D`, `#A7C7E7`, `#F1D6FF`). No new fonts or colour palettes.
8. **Mobile first.** Every component must work at 375 px wide and with touch (drag interactions need a tap-based fallback).
9. **Accessibility.** Keyboard operable (Tab, Enter, arrows for sliders and ordering), visible focus, `aria-label`s on icon buttons, colour never the only signal (add ✓ / ✗ icons).
10. **Visualizers are deterministic.** Any randomness (sampling, initial cluster centres) uses a `seed` from the JSON (default `42`), so the lesson text can describe exactly what the learner sees.

### Definition of done (for every component)

A component counts as done (✅) only when all of these are true:

- [ ] Registered under the exact `type` / `lens` key given here.
- [ ] A Zod schema for its `data` is added to `src/content/validation.ts`, so `npm run validate:content` checks it.
- [ ] Its key is added to `BLOCK_TYPES` or `VISUALIZER_LENSES` in `src/content/registry-keys.ts`.
- [ ] The example JSON from this file appears in the **component gallery chapter** `src/content/modules/test-lab/chapters/02-component-gallery.json` and renders correctly.
- [ ] Graded components have a unit test for their checking function (in `src/lib/`, shared by client and server).
- [ ] Rules 0.1–0.10 hold.
- [ ] Its status in section 2 is updated to ✅ in the same commit.
- [ ] `docs/CONTENT_GUIDE.md` (Phase 1 task T17) gets a short entry copied from this file.

---

## 1. Build order (tiers)

Build tiers in order. Inside a tier, any order works. Lesson writing for a module starts only when every component that module needs is ✅.

| Tier | Build before writing | Components |
|------|----------------------|------------|
| **0: Foundation fixes** | any new chapter | C0.1–C0.7 |
| **1: Core lesson blocks** | A1 Linear Algebra, A2 Analytic Geometry | B1–B10, Q1–Q3, V1–V3 |
| **2** | A3 Matrix Decompositions, A4 Vector Calculus | B11–B13, V4–V7 |
| **3** | A5 Probability, A6 Optimization | V8–V11 |
| **4** | Part B (Classical ML) | V12–V17, Q4 |
| **5** | Parts C–D (Deep Learning) | V18–V22 |
| **App** | after Phase 2 (needs real per-user accounts) | F1–F8 |

---

## 2. Status table (Antigravity updates this; the lesson writer reads it)

Status: ✅ ready to use in lessons · 🔧 exists but needs the fix in this file · ⬜ not built.

| ID | Key | Kind | Tier | Status |
|----|-----|------|------|--------|
| C0.1 | `RichText` (shared renderer) | infra | 0 | ✅ (`src/components/RichText.tsx` + markdown `text` block) |
| C0.2 | quiz single-choice types | quiz | 0 | ✅ (`CHOICE_TYPES` + `image-analysis` `alt` + gallery example) |
| C0.3 | quiz `ordering` grading | quiz | 0 | ✅ (fixed in Phase 1 T5); drag UI in Q1 |
| C0.4 | existing block cleanup | blocks | 0 | ✅ (step-by-step `worked-example`, `prediction-prompt` options/submission, `socratic-prompt` thoughts, sticky `comparison`, `formula-intuition` symbols, dev-only unknown/missing notes) |
| C0.5 | existing visualizer contracts | visualizers | 0 | ✅ (all 13 lens Zod schemas, `geometry` polygons/segments/circles/range, `docs/CONTENT_GUIDE.md`) |
| C0.6 | component gallery chapter + `/debug/components` | infra | 0 | ✅ (`02-component-gallery.json`, `/debug/components`, Playwright console-error check) |
| C0.7 | answer hiding + checking for blocks | infra | 0 | ✅ (`toPublicChapter()` block sanitization + seeded shuffle, `src/lib/block-grading.ts`, `POST /api/check-answer` `kind: "block"`) |
| B1 | `callout` | block | 1 | ✅ (`CalloutBlock` — 7 variants + collapsible proof) |
| B2 | `figure` | block | 1 | ✅ (`FigureBlock` — local `/content/...` check + zoom modal) |
| B3 | `go-deeper` | block | 1 | ✅ (`GoDeeperBlock` — collapsible optional/advanced + 1-level nested blocks) |
| B4 | `summary` | block | 1 | ✅ (`SummaryBlock` — points + display formulas) |
| B5 | `quick-check` | block (graded, non-gating) | 1 | ✅ (`QuickCheckBlock` — numeric/choice/multi/matrix via `/api/check-answer`) |
| B6 | `runnable-code` | block | 1 | ✅ (`RunnableCodeBlock` — Pyodide packages + matplotlib PNG capture) |
| B7 | `fill-step` | block (graded, non-gating) | 1 | ✅ (`FillStepBlock` — gated blanks + 2-try reveal) |
| B8 | `spot-the-error` | block (graded, non-gating) | 1 | ✅ (`SpotTheErrorBlock` — math/code clickable lines) |
| B9 | `flip-cards` | block | 1 | ✅ (`FlipCardsBlock` — tap/keyboard/swipe flip + Got it/Review again) |
| B10 | `drag-order` | block (graded, non-gating) | 1 | ✅ (`DragOrderBlock` — shared `ReorderableList` drag/tap/keyboard) |
| B11 | `matching` | block (graded, non-gating) | 2 | ✅ (`MatchingBlock` — shuffled right column + `/api/check-answer`) |
| B12 | `code-trace` | block | 2 | ✅ (`CodeTraceBlock` — highlighted code + changed-var table + `predict` gate) |
| B13 | `explain-back` | block | 2 | ✅ (`ExplainBackBlock` — `minChars` + hidden `modelAnswer` reveal + rubric self-check) |
| Q1 | `ordering` drag UI | quiz type | 1 | ✅ (`ReorderableList` in `QuizCell`, seeded shuffle display) |
| Q2 | `multi-select` | quiz type | 1 | ✅ (checkbox UI, exact set equality grading, Zod schema) |
| Q3 | `matrix` answers (quiz + practice) | answer type | 1 | ✅ (`MatrixInput` grid + fraction/tolerance grading in Quiz, Practice, B5/B7) |
| Q4 | `expression` answers | answer type | 4 | ✅ (`compareExpression` 5-point sampling + `ExpressionInput` live KaTeX preview + non-penalizing syntax error) |
| V1 | `matrix-transform` | visualizer | 1 | ✅ (`MatrixTransformVisualizer` — editable 2×2, $t$-animation, det warnings, presets) |
| V2 | `row-reduction` | visualizer | 1 | ✅ (`RowReductionVisualizer` — exact `mathjs` fractions, guided + free modes, REF/RREF) |
| V3 | `unit-ball` | visualizer | 1 | ✅ (`UnitBallVisualizer` — $p$-slider 0.5..$\infty$, draggable vector, contours; upgraded `01-norms`) |
| V4 | `eigen-explorer` | visualizer | 2 | ✅ (`EigenExplorerVisualizer` — unit-circle drag, <2° eigenvector flash, rotation detection) |
| V5 | `function-plot` | visualizer | 2 | ✅ (`FunctionPlotVisualizer` — safe mathjs plotter, sliders, Taylor polynomials, discontinuity breaks) |
| V6 | `gradient-field` | visualizer | 2 | ✅ (`GradientFieldVisualizer` — marching-squares contours, gradient arrows, draggable probe) |
| V7 | `computation-graph` | visualizer | 2 | ✅ (`ComputationGraphVisualizer` — 14 ops, auto depth layout, forward/backward autodiff) |
| V8 | `bayes-box` | visualizer | 3 | ✅ (`BayesBoxVisualizer` — unit-square prior/likelihood split, natural frequencies, live posterior) |
| V9 | `distribution-lab` | visualizer | 3 | ✅ (`DistributionLabVisualizer` — 8 distributions incl. `normal2d`, seeded sampling, CDF, CLT mode) |
| V10 | `constraint-plot` | visualizer | 3 | ✅ (`ConstraintPlotVisualizer` — objective contours, `g=0` constraint drag/slider, `∇f ∥ ∇g` Lagrange indicator) |
| V11 | `optimizer-race` | visualizer | 3 | ✅ (`OptimizerRaceVisualizer` — 5 built-in surfaces + custom `expr`, GD/Momentum/Adam, loss chart, `sgdNoise`) |
| V12 | `scatter-fit` | visualizer | 4 | ✅ (`ScatterFitVisualizer` — OLS fit, draggable points, residuals, manual $w,b$ race vs optimal MSE) |
| V13 | `fit-lab` | visualizer | 4 | ✅ (`FitLabVisualizer` — seeded train/val polynomial fit, degree slider, Ridge $\lambda$ log slider, U-curve) |
| V14 | `threshold-slider` | visualizer | 4 | ✅ (`ThresholdSliderVisualizer` — score histogram, live confusion matrix, Precision/Recall/F1, ROC + AUC) |
| V15 | `boundary-painter` | visualizer | 4 | ✅ (`BoundaryPainterVisualizer` — 5 datasets, point drawing, live TS Logistic/kNN/RBF-SVM/CART classifiers) |
| V16 | `tree-viewer` | visualizer | 4 | ✅ (`TreeViewerVisualizer` — top-down collapsible decision tree + animated `predict` path) |
| V17 | `cluster-animator` | visualizer | 4 | ✅ (`ClusterAnimatorVisualizer` — K-Means & GMM-EM step/play animator, ellipses, Re-seed, Inertia/LL chart) |
| V18 | `nn-playground` | visualizer | 5 | ✅ (`NnPlaygroundVisualizer` — plain-TS MLP, weight-colored edges, neuron mini heat-maps, train/test loss) |
| V19 | `conv-stepper` | visualizer | 5 | ✅ (`ConvStepperVisualizer` — sliding kernel, element-wise products/sum, formula readout, presets, image mode) |
| V20 | `unroll-viewer` | visualizer | 5 | ✅ (`UnrollViewerVisualizer` — folded/unrolled RNN/LSTM/GRU with gates & vanishing/clipped BPTT gradients) |
| V21 | `attention-viewer` | visualizer | 5 | ✅ (`AttentionViewerVisualizer` — heat-map + lines view, multi-head tabs, causalMask, row-sum validator) |
| V22 | `tensor-shape` | visualizer | 5 | ✅ (`TensorShapeVisualizer` — scaled stacked tensor boxes + server-graded `quiz` via `/api/check-answer`) |
| F1–F7 | app features | app | App | ✅ (`F1` `/review` SM-2-lite, `F2` `/glossary` + `/formulas` + `[[term]]` popover, `F3` `NotesDrawer` + `/notes`, `F4` `/map`, `F5` `/mistakes`, `F6` `ChapterOutline`, `F7` `/search` `minisearch`) |
| F8 | ask-a-tutor | app | App | ⬜ (optional, deferred until LLM budget/key decision) |

---

## 3. Tier 0: Foundation fixes

### C0.1 `RichText`: one renderer for all text

**Problem:** `MathRenderer` handles `$...$` LaTeX but not markdown, so `**bold**` and `` `np.abs` `` show up as raw symbols. The `text` block also needs PortableText arrays, which are awkward to write by hand.

**Build `src/components/RichText.tsx`:**
- Props: `{ text: string; block?: boolean; className?: string }`.
- Supports: `$inline$` and `$$display$$` KaTeX; `**bold**`, `*italic*`, `` `inline code` `` (monospace chip); fenced code blocks (render read-only with the existing Monaco or a `<pre>`); `-` / `1.` lists; `[link](https://...)` (opens in a new tab, `rel="noopener"`); paragraphs separated by a blank line.
- Use `react-markdown` + `remark-math` + `rehype-katex` (no raw HTML: do not enable `rehype-raw`), or extend MathRenderer. Either way the output must match the current KaTeX styling.
- A KaTeX error shows the raw LaTeX in red monospace instead of crashing.
- Replace `MathRenderer` usage in every block, cell and visualizer label with `RichText`. Keep `MathRenderer` as a thin wrapper for old imports.

**Text block change:** `text` accepts `content` as **either** a PortableText array (old content) **or** a markdown string (new content). The lesson writer will use strings:

```json
{ "id": "intro", "type": "text", "content": "A **norm** measures size.\n\nFor example $\\|(3,4)\\|_2 = 5$." }
```

**Done when** every string field in the Norms chapter renders bold, code and LaTeX correctly, and the PortableText test-lab block still renders.

### C0.2 Quiz single-choice types: **done (Phase 1 T5)**

`true-false`, `debugging`, `interpretation`, `model-selection` and `image-analysis` share the option-button UI through `CHOICE_TYPES` in `QuizCell.tsx`. Each requires `options` and an integer `correctAnswer`.

Remaining work: `image-analysis` must show `image` (URL) above the options with `alt` = the question text. Verify with a gallery example.

### C0.3 Quiz `ordering`: grading **done (Phase 1 T5)**; UI in Q1

The grader compares the order element by element. Content uses `items` plus `correctAnswer` (a permutation of indices). The UI is upgraded in Q1.

### C0.4 Existing block cleanup

1. Remove `console.log('Rendering TeachingBlock:'...)` and other render-time logs in `blocks/index.tsx`, `TopicFlow.tsx` and the stage cells.
2. Unknown block `type`: show a dev-only red box "Unknown block type `x`" (production: render nothing). The validator (T3) should make this unreachable.
3. `worked-example`: steps should reveal **one at a time** with a "Next step" button and a "Show all" link. Learners should predict each step before seeing it.
4. `prediction-prompt`: the learner must type or pick a prediction **before** the reveal button is enabled. Add optional `data.options: string[]` (then it renders as buttons). The prediction isn't graded; it's stored as a block `Submission`.
5. `socratic-prompt`: add a text box ("your thoughts") before "reveal insight". Not graded.
6. `comparison`: horizontal scroll on mobile; the first column sticky.
7. `formula-intuition`: optional `data.symbols: [{ "symbol": "\\lambda", "meaning": "scaling factor" }]`, rendered as a small legend under the formula. **Needed for maths-heavy chapters.**

### C0.5 Document and validate the existing visualizer contracts

The existing lenses (`geometry`, `grid`, `graph`, `pipeline`, `comparator`, `simulator`, `playground`, `sandbox`, `probability`, `boundary`, `loss`, `distribution`, `interpreter`) accept loosely shaped data. For each:

1. Read the component and write down the exact `visualizerData` shape it reads.
2. Add a Zod schema.
3. Add a minimal working example to the gallery chapter.
4. Add a section "Existing lenses" to `docs/CONTENT_GUIDE.md`.
5. **`geometry` additions** (needed by A1–A2):
   - `polygons: [{ "points": [[x,y],...], "color", "fill", "label" }]`
   - `segments: [{ "from": [x,y], "to": [x,y], "color", "dashed", "label" }]`. These are finite; today `lines` are infinite.
   - `circles: [{ "center": [x,y], "radius", "color", "dashed" }]`
   - `range: { "x": [min,max], "y": [min,max] }`, instead of only a square `gridSize`.

### C0.6 Component gallery

- **Chapter:** `src/content/modules/test-lab/chapters/02-component-gallery.json` contains one example of **every** component in this file, using the exact example JSON shown here. It is the visual regression check.
- **Page:** `/debug/components` (dev only) renders the gallery chapter's blocks in a single scrolling page, with each block's `type` printed above it. This is faster to review than stepping through stages.
- A Playwright test (Phase 1 task T14) opens `/debug/components` and fails on any console error.

### C0.7 Answer hiding and checking for interactive blocks

Phase 1 T5 hides answers in Practice, Quiz and Apply, but blocks in Understand/Reinforce are sent as they are. Before any graded block (B5, B7, B8, B10, B11, B12 `predict`, B13, V22 `quiz`) is used:

1. Extend `toPublicChapter()` to walk every block (including `go-deeper` nested blocks and `visualizerData`) and remove the secret fields from rule 0.4. Keep `prediction-prompt` as it is (PHASE_1_NOTES decision).
2. For `drag-order` and `matching`, the public copy sends the items **shuffled** (seed = block id) and no answer mapping.
3. Add `kind: "block"` to `POST /api/check-answer`. The body is `{ chapterId, kind: "block", questionId: <block id>, value }`. It loads the block from the server copy and checks it with `checkBlockAnswer(block, value)` from a new `src/lib/block-grading.ts` (shared with the client, no server imports). It records a `Submission` with stage `UNDERSTAND` or `REINFORCE`, and returns `{ correct, explanation?, reveal? }`, where `reveal` (the answer) is returned only after 2 wrong tries for this user and block.
4. Block checks never unlock anything (rule 0.5).
5. Tests: the leak check from Phase 1 section 4 step 12 extended to blocks, plus unit tests for each `checkBlockAnswer` format.

---

## 4. Tier 1–2: Teaching blocks

Graded, non-gating blocks call `POST /api/check-answer` with `{ chapterId, kind: "block", questionId: <block id>, value }`. The server loads the block from content, checks it with the shared function named in each spec, and returns `{ correct, explanation?, reveal? }`.

### B1 `callout`: definitions, theorems, notes, warnings

Maths chapters need formal statements that stand out.

```json
{
  "id": "def-norm",
  "type": "callout",
  "data": {
    "variant": "definition",
    "label": "Definition 3.1 (Norm)",
    "body": "A **norm** on $\\mathbb{R}^n$ is a function $\\|\\cdot\\|$ such that for all $\\mathbf{x},\\mathbf{y}$ and $\\lambda$: ...",
    "proof": "Optional. Collapsed by default; shown with a 'Show proof' toggle."
  }
}
```

- `variant`: `definition` | `theorem` | `lemma` | `example` | `note` | `warning` | `key-idea`. Each has a distinct icon and colour.
- `proof` is optional and renders collapsed.

### B2 `figure`: static image or SVG with caption

```json
{
  "id": "fig-unit-balls",
  "type": "figure",
  "data": {
    "src": "/content/analytic-geometry/unit-balls.svg",
    "alt": "Unit balls of the L1, L2 and L-infinity norms",
    "caption": "The unit balls: diamond ($\\ell_1$), circle ($\\ell_2$), square ($\\ell_\\infty$).",
    "credit": "Optional source credit",
    "maxWidth": 480
  }
}
```

- Images live in `public/content/<module-id>/`. The validator checks the file exists.
- `alt` is required. Images can be zoomed (click → full-screen overlay).
- External URLs are not allowed (keeps content self-contained and avoids copyright issues).

### B3 `go-deeper`: optional depth, collapsed

For extra rigour or side topics that most learners can skip.

```json
{
  "id": "deeper-pnorm",
  "type": "go-deeper",
  "title": "The general p-norm",
  "content": "For any $p \\ge 1$: $\\|\\mathbf{x}\\|_p = (\\sum |x_i|^p)^{1/p}$. L1, L2 and L-infinity are the cases $p = 1, 2, \\infty$.",
  "data": { "level": "optional" }
}
```

- `level`: `optional` | `advanced`. Show a badge with it. Collapsed by default.
- It may contain nested blocks: `data.blocks: Block[]`, rendered with the normal `TeachingBlock`. Only one level of nesting is allowed.

### B4 `summary`: key takeaways (end of Understand)

```json
{
  "id": "summary",
  "type": "summary",
  "data": {
    "points": [
      "A norm is a size function with 3 rules: homogeneity, triangle inequality, positive definiteness.",
      "$\\ell_1$ = sum of absolute values, $\\ell_2$ = Pythagoras, $\\ell_\\infty$ = largest absolute value."
    ],
    "formulas": ["\\|\\mathbf{x}\\|_1 = \\sum_i |x_i|", "\\|\\mathbf{x}\\|_2 = \\sqrt{\\sum_i x_i^2}"]
  }
}
```

- `formulas` are LaTeX without `$`, rendered as display maths.
- Summary formulas also feed the formula sheet (F2).

### B5 `quick-check`: one inline question mid-lesson

```json
{
  "id": "qc-l1",
  "type": "quick-check",
  "data": {
    "question": "What is $\\|(-2, 5)\\|_1$?",
    "format": "numeric",
    "answer": "7",
    "tolerance": 0,
    "explanation": "$|-2| + |5| = 7$."
  }
}
```

- `format`: `numeric` (text box; checked with the numerical rule, T6) | `choice` (`options: string[]` and `answer` = index) | `multi` (`options`, and `answer` = array of indices) | `matrix` (see Q3).
- Unlimited tries. After 2 wrong tries, a "Show answer" link appears. Recorded as a block `Submission`.
- Shared checker: `checkBlockAnswer(block, value)` in `src/lib/block-grading.ts`.

### B6 `runnable-code`: code the learner can run in Understand

```json
{
  "id": "demo-norms",
  "type": "runnable-code",
  "title": "Try it",
  "data": {
    "code": "import numpy as np\nx = np.array([3, -4, 12])\nprint(np.linalg.norm(x, 1), np.linalg.norm(x), np.linalg.norm(x, np.inf))",
    "editable": true,
    "packages": ["numpy"],
    "expectedOutput": "19.0 13.0 12.0"
  }
}
```

- Runs in Pyodide (`usePyodide`), with Run, Reset and an output panel showing stdout/stderr.
- `editable: false` makes it a read-only demo with only a Run button.
- `expectedOutput` is **not** secret (it's a demo). If it's present and the output differs, show "Your output differs from the original. That's fine, you're experimenting."
- `packages`: preloaded before the first run. Allowed: `numpy`, `scipy`, `scikit-learn`, `pandas`, `matplotlib`.
- **matplotlib:** if the code calls `plt.show()`, capture the figure as PNG (`io.BytesIO` → base64) and display it under the output. Many lessons will plot.

### B7 `fill-step`: complete the missing step of a derivation

```json
{
  "id": "fs-l2",
  "type": "fill-step",
  "title": "Finish the calculation",
  "data": {
    "steps": [
      { "content": "$\\|(2, -3, 6)\\|_2 = \\sqrt{2^2 + (-3)^2 + 6^2}$" },
      { "content": "$= \\sqrt{4 + 9 + 36}$" },
      { "blank": true, "prompt": "$= \\sqrt{\\;?\\;}$", "format": "numeric", "answer": "49" },
      { "content": "$= 7$" }
    ],
    "explanation": "$4 + 9 + 36 = 49$, and $\\sqrt{49} = 7$."
  }
}
```

- Steps show in order. A `blank` step shows its `prompt` with an input.
- Formats: `numeric`, `choice` (needs `options`), `expression` (see Q4), `matrix` (see Q3).
- Steps after a blank stay hidden until the blank is answered, or revealed after 2 wrong tries.
- More than one blank per block is allowed. Each blank is checked separately; `value` is `{ stepIndex: answer }`.

### B8 `spot-the-error`: click the wrong line

```json
{
  "id": "ste-squared",
  "type": "spot-the-error",
  "title": "Find the mistake",
  "data": {
    "mode": "math",
    "lines": [
      "$\\|2\\mathbf{x}\\|_2^2 = (2x_1)^2 + (2x_2)^2$",
      "$= 4x_1^2 + 4x_2^2$",
      "$= 4\\|\\mathbf{x}\\|_2^2$",
      "$= 2\\|\\mathbf{x}\\|_2^2$, so the squared norm is homogeneous"
    ],
    "errorLine": 3,
    "explanation": "Line 4 claims $4 = 2$. The squared L2 norm scales by $|\\lambda|^2$, so it is **not** a norm."
  }
}
```

- `mode`: `math` (lines are RichText) | `code` (lines are code, shown monospace with Python highlighting and line numbers).
- `errorLine` is 0-based. One error per block. After a correct click, or 2 wrong ones, highlight the error line and show the explanation.

### B9 `flip-cards`: quick recall

```json
{
  "id": "fc-norms",
  "type": "flip-cards",
  "data": {
    "cards": [
      { "front": "$\\|\\mathbf{x}\\|_1$", "back": "Sum of absolute values" },
      { "front": "Unit ball of $\\ell_\\infty$", "back": "A square aligned with the axes" }
    ],
    "shuffle": true
  }
}
```

- Tap to flip. Arrows or swipe to move between cards. After the last card: "Got it / Review again" for each card.
- Not graded. "Review again" cards are added to the review queue (F1) once that exists.

### B10 `drag-order`: put steps in order

```json
{
  "id": "do-gram-schmidt",
  "type": "drag-order",
  "title": "Order the Gram–Schmidt steps",
  "data": {
    "items": [
      "Normalize $\\mathbf{u}_1 = \\mathbf{v}_1 / \\|\\mathbf{v}_1\\|$",
      "Subtract the projection of $\\mathbf{v}_2$ onto $\\mathbf{u}_1$",
      "Normalize the result to get $\\mathbf{u}_2$",
      "Repeat for $\\mathbf{v}_3$, subtracting projections onto $\\mathbf{u}_1$ and $\\mathbf{u}_2$"
    ],
    "correctOrder": [0, 1, 2, 3],
    "explanation": "Each new vector is made orthogonal to all previous ones, then normalized."
  }
}
```

- `items` are written in the JSON in any order, and `correctOrder` lists their indices in the right order (the same convention as the quiz `ordering` type). The public copy sends the items shuffled (C0.7) and no `correctOrder`.
- Drag with mouse or touch. Fallback: tap an item, then tap a position. Keyboard: Space to pick up, arrows to move.
- Check button; misplaced items are outlined. Unlimited tries.
- Uses the same checker as the quiz `ordering` type.

### B11 `matching`: match pairs

```json
{
  "id": "m-losses",
  "type": "matching",
  "data": {
    "left": ["MSE", "MAE", "Cross-entropy"],
    "right": ["Classification", "Regression, robust to outliers", "Regression, punishes big errors"],
    "correctPairs": [[0, 2], [1, 1], [2, 0]],
    "explanation": "..."
  }
}
```

- Click left then right, or drag lines between columns. Right items are shown shuffled.
- Check highlights correct pairs green and wrong ones red.

### B12 `code-trace`: step through code with a variable table

```json
{
  "id": "ct-gd",
  "type": "code-trace",
  "title": "Gradient descent, step by step",
  "data": {
    "code": "x = 4.0\nlr = 0.25\nfor step in range(3):\n    grad = 2 * x\n    x = x - lr * grad",
    "trace": [
      { "line": 1, "vars": { "x": 4.0 } },
      { "line": 2, "vars": { "x": 4.0, "lr": 0.25 } },
      { "line": 4, "vars": { "x": 4.0, "lr": 0.25, "step": 0, "grad": 8.0 } },
      { "line": 5, "vars": { "x": 2.0, "lr": 0.25, "step": 0, "grad": 8.0 }, "note": "x halves each step" }
    ],
    "predict": [{ "atStep": 3, "variable": "x", "answer": "2" }]
  }
}
```

- `trace` is written by the lesson writer, not computed live. This makes it deterministic and lets the lesson annotate steps.
- **Lesson-writer rule:** generate the trace by actually running the code, and check it with a test (like `tests/norms-chapter.test.ts`).
- The current line is highlighted; the variables table shows changed values in bold; `note` shows under the table.
- Optional `predict`: at that step, the learner must type the variable's next value before continuing. Checked like `numeric`; `answer` is secret.

### B13 `explain-back`: write it in your own words

```json
{
  "id": "eb-sparsity",
  "type": "explain-back",
  "data": {
    "prompt": "In 2–3 sentences, explain why Lasso produces exactly-zero weights.",
    "minChars": 80,
    "modelAnswer": "The L1 constraint region is a diamond with corners on the axes...",
    "rubric": ["Mentions the diamond-shaped L1 ball", "Says the optimum often lands on a corner", "Links a corner to a zero coordinate"]
  }
}
```

- The learner writes at least `minChars`, then the model answer and rubric are revealed. The learner ticks the rubric points they covered (self-assessment, like the quiz interview type).
- The text is saved as a block `Submission` and appears in the notes drawer (F3).
- `modelAnswer` is secret until the learner submits.

---

## 5. Question and answer types

### Q1 `ordering`: drag UI for the quiz

Today ordering is "click items in sequence", with no way to fix a mistake except clicking again. Replace it with the B10 drag interaction inside `QuizCell`.

The content format stays the same as today's schema: `items: string[]` and `correctAnswer: number[]`, a permutation of item indices. Shuffle the items for display, as in B10.

### Q2 `multi-select`: choose all that apply

```json
{
  "id": "q9", "type": "multi-select", "dimension": "Theory",
  "question": "Which of these are norms on $\\mathbb{R}^2$? (Select all.)",
  "options": ["$|x_1| + |x_2|$", "$x_1^2 + x_2^2$", "$\\max(|x_1|, |x_2|)$", "$|x_1|$"],
  "correctAnswer": [0, 2],
  "explanation": "$x_1^2 + x_2^2$ fails homogeneity; $|x_1|$ is 0 for $(0, 1)$."
}
```

- Correct only if the selected set equals `correctAnswer` exactly (order doesn't matter).
- Add it to `QuestionType`, `checkCorrect`, the Zod schema and the QuizCell UI (checkboxes).

### Q3 `matrix` answers: enter a vector or matrix

Linear algebra needs answers like $\begin{bmatrix}1 & 2\\3 & 4\end{bmatrix}$.

- **Practice math question:** `"type": "math-matrix", "rows": 2, "cols": 2, "answer": [[1, 2], [3, 4]], "tolerance": 0.001`.
- **Quiz:** add a `"matrix"` question type with the same fields (`correctAnswer` instead of `answer`).
- **Blocks:** `format: "matrix"` in B5/B7.
- **UI:** a grid of number inputs sized `rows × cols`, with Tab moving across cells. It accepts fractions like `1/2`. A vector is `cols: 1`.
- **Checker:** same shape, and every cell within `tolerance` (default `1e-9`).

### Q4 `expression` answers: symbolic

For answers like `2x + 3` or `x^T A x`. Uses the existing `compareMath` (mathjs).

- **Practice:** `"type": "math-expression", "answer": "2*x + 3", "variables": ["x"]`.
- **Checker:** parse both expressions, then compare numerically at 5 random points for the listed variables (tolerance `1e-6`). This also accepts equivalent forms like `3 + 2x`.
- **UI:** a text box with a live KaTeX preview of what the learner typed.
- If parsing fails, say "Couldn't read that expression", don't mark it wrong.

---

## 6. Visualizers

All take the visualizer envelope (rule 0.2). Every visualizer:
- has a **Reset** button;
- shows a short "How to use" line (from `visualizerData.instructions`, optional);
- renders on `<svg>` or `<canvas>`, sized responsively (no fixed widths).

### V1 `matrix-transform` (Tier 1; first used in A1.2)

**What it shows:** how a 2×2 matrix warps the plane. It's the most important linear-algebra visual.

```json
{
  "lens": "matrix-transform",
  "visualizerData": {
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
}
```

- Shows the original grid faintly and the transformed grid on top. The basis vectors $\mathbf{e}_1$ and $\mathbf{e}_2$ turn into the matrix columns.
- `editable`: 4 number inputs (or sliders, −3 to 3, step 0.1) for the matrix.
- `animate`: a slider $t$ from 0 to 1 interpolates $I \to A$.
- `determinant`: shows the signed area of the transformed unit square, with a "flipped" warning when $\det < 0$ and a "collapsed to a line" message when $\det = 0$.
- `vectors` are shown before (dashed) and after (solid) the transform.

### V2 `row-reduction` (Tier 1; A1.3)

**What it shows:** Gaussian elimination, one row operation at a time.

```json
{
  "lens": "row-reduction",
  "visualizerData": {
    "matrix": [[2, 1, -1, 8], [-3, -1, 2, -11], [-2, 1, 2, -3]],
    "augmented": true,
    "mode": "guided",
    "steps": [
      { "op": "scale", "row": 0, "factor": "1/2" },
      { "op": "add", "target": 1, "source": 0, "factor": "3" },
      { "op": "swap", "a": 1, "b": 2 }
    ]
  }
}
```

- `mode: "guided"`: plays `steps` with Next/Back, and shows each operation in notation ($R_2 \leftarrow R_2 + 3R_1$). Pivots are highlighted.
- `mode: "free"`: the learner picks operations from dropdowns. It shows "Row echelon form reached" / "Reduced row echelon form reached" when detected.
- Exact arithmetic with fractions (mathjs `fraction`), so values show as `1/2`, not `0.5000001`.
- An augmented column is separated by a vertical line.

### V3 `unit-ball` (Tier 1; A2.1, reused in B2.4)

```json
{
  "lens": "unit-ball",
  "visualizerData": {
    "norms": ["1", "2", "inf"],
    "pSlider": true,
    "vector": { "x": 0.6, "y": 0.8, "draggable": true },
    "showContours": false
  }
}
```

- Draws the unit balls for the listed norms in distinct colours with a legend.
- `pSlider`: a slider for $p$ from 0.5 to 10 plus ∞, drawing the $\ell_p$ ball live (p < 1 is labelled "not a norm: not convex").
- Draggable vector: shows its $\ell_1$, $\ell_2$ and $\ell_\infty$ lengths live.
- `showContours`: concentric balls at 0.5, 1, 1.5 and 2 (used later for regularization).
- **The Norms chapter's `viz-unit-balls` block will switch to this lens once V3 is ✅.**

### V4 `eigen-explorer` (Tier 2; A3.2)

```json
{
  "lens": "eigen-explorer",
  "visualizerData": { "matrix": [[2, 1], [1, 2]], "editable": true, "showEigenvectors": "on-request" }
}
```

- The learner drags a unit vector $\mathbf{v}$ around a circle, and $A\mathbf{v}$ is drawn live.
- When $A\mathbf{v}$ is parallel to $\mathbf{v}$ (angle < 2°), flash "Eigenvector! λ = …".
- `showEigenvectors`: `always` | `on-request` (a button) | `never`. Complex eigenvalues: say "No real eigenvectors: this matrix rotates."

### V5 `function-plot` (Tier 2; A4.1, reused in A5, C1.3 and many others)

One general plotter driven by formulas and sliders. **It will be used in dozens of chapters.**

```json
{
  "lens": "function-plot",
  "visualizerData": {
    "x": { "min": -3, "max": 3, "label": "x" },
    "y": { "min": -2, "max": 10, "label": "f(x)" },
    "params": [
      { "name": "a", "min": -3, "max": 3, "step": 0.1, "value": 1, "label": "a" }
    ],
    "functions": [
      { "expr": "x^2", "label": "$f(x) = x^2$", "color": "#7B287D" },
      { "expr": "2*a*(x - a) + a^2", "label": "tangent at $a$", "color": "#E07A5F", "dashed": true }
    ],
    "points": [{ "x": "a", "y": "a^2", "label": "$(a, a^2)$" }],
    "shadeBetween": null
  }
}
```

- `expr`: mathjs syntax using `x` and the declared `params` only (rule 0.6). Points can use expressions.
- Sliders update the plot live (60 fps target). Hovering shows `(x, f(x))`.
- Optional `taylor: { "expr": "sin(x)", "at": "a", "maxOrder": 7 }`: an order slider draws Taylor polynomials (via mathjs `derivative`).
- Optional `shadeBetween: { "f": 0, "from": -1, "to": 1 }` for areas/probabilities.
- Discontinuities (`1/x`): break the line where $|f|$ jumps beyond the y-range.

### V6 `gradient-field` (Tier 2; A4.4)

```json
{
  "lens": "gradient-field",
  "visualizerData": {
    "expr": "x^2 + 3*y^2",
    "range": { "x": [-3, 3], "y": [-3, 3] },
    "show": ["contours", "arrows"],
    "probe": { "x": 1.5, "y": 1, "draggable": true }
  }
}
```

- Contour lines of $f(x, y)$, plus gradient arrows on a grid (computed with mathjs `derivative`).
- The draggable probe shows $\nabla f$ at that point, its length, and the steepest-descent direction.

### V7 `computation-graph` (Tier 2; A4.7, C1.5, C3.1)

```json
{
  "lens": "computation-graph",
  "visualizerData": {
    "nodes": [
      { "id": "x", "op": "input", "value": 2 },
      { "id": "y", "op": "input", "value": 3 },
      { "id": "m", "op": "mul", "inputs": ["x", "y"] },
      { "id": "s", "op": "sin", "inputs": ["m"] },
      { "id": "out", "op": "add", "inputs": ["s", "x"] }
    ],
    "mode": "forward-then-backward"
  }
}
```

- Ops: `input`, `add`, `sub`, `mul`, `div`, `pow`, `exp`, `log`, `sin`, `cos`, `relu`, `sigmoid`, `tanh`, `square`.
- The **Forward** button fills values node by node. The **Backward** button fills gradients from the output back, showing the local derivative on each edge and the product along the path.
- Values are computed by the component (deterministic). The learner can edit input values.
- Layout: left to right by depth (no manual coordinates needed).

### V8 `bayes-box` (Tier 3; A5.2)

```json
{
  "lens": "bayes-box",
  "visualizerData": {
    "hypothesis": "Has disease",
    "evidence": "Test positive",
    "prior": 0.01,
    "likelihood": 0.95,
    "falsePositive": 0.05,
    "editable": true,
    "population": 1000
  }
}
```

- A unit square split by the prior (columns), then by the likelihoods (rows). It shows the 4 areas as counts out of `population` (natural frequencies) and the posterior as "highlighted area / evidence area".
- Sliders for each probability. The posterior formula updates with numbers.

### V9 `distribution-lab` (Tier 3; A5.3, A5.4, A5.7, B1.4)

```json
{
  "lens": "distribution-lab",
  "visualizerData": {
    "distribution": "normal",
    "params": { "mu": 0, "sigma": 1 },
    "editable": ["mu", "sigma"],
    "sample": { "enabled": true, "maxN": 2000, "seed": 42 },
    "show": ["pdf", "cdf", "histogram", "mean"]
  }
}
```

- Distributions: `bernoulli`, `binomial`, `uniform`, `normal`, `exponential`, `poisson`, `beta`, `normal2d` (with `mu: [a, b]` and `cov: [[..],[..]]`, shown as contours plus a scatter of samples).
- "Sample n" draws samples and builds a histogram that converges to the PDF (law of large numbers).
- Optional `"clt": true`: shows the distribution of sample means for a chosen n.

### V10 `constraint-plot` (Tier 3; A6.4)

```json
{
  "lens": "constraint-plot",
  "visualizerData": {
    "objective": "x*y",
    "constraint": "2*x + 2*y - 20",
    "range": { "x": [0, 10], "y": [0, 10] },
    "showGradients": true
  }
}
```

- Contours of the objective, the constraint curve $g = 0$, and a draggable point on the constraint.
- It shows $\nabla f$ and $\nabla g$ at the point, and highlights where they are parallel (the Lagrange condition).

### V11 `optimizer-race` (Tier 3; A6.1–3, C2.2)

```json
{
  "lens": "optimizer-race",
  "visualizerData": {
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
}
```

- `surface`: `bowl` (`x^2 + y^2`), `elongated` (`x^2 + 10y^2`), `rosenbrock`, `saddle`, `himmelblau`, or a custom `expr`.
- Contour plot with each optimizer's path animated. Play/pause/step. A side chart shows loss vs step.
- Optional `"sgdNoise": 0.3` adds gradient noise, to demo SGD.

### V12 `scatter-fit` (Tier 4; B1, B2)

```json
{
  "lens": "scatter-fit",
  "visualizerData": {
    "points": [[1, 2.1], [2, 3.9], [3, 6.2]],
    "fit": "linear",
    "showResiduals": true,
    "draggablePoints": true,
    "manualLine": { "enabled": true, "w": 1, "b": 0 }
  }
}
```

- Shows data and the least-squares fit, with residuals as vertical segments and the MSE shown live.
- `manualLine`: sliders for $w$ and $b$, so the learner can try to beat least squares and see their MSE vs the optimum.
- Dragging a point refits live (shows outlier sensitivity).

### V13 `fit-lab` (Tier 4; B1.3, B2.3–4)

```json
{
  "lens": "fit-lab",
  "visualizerData": {
    "trueFunction": "sin(2*x)",
    "noise": 0.2,
    "n": 20,
    "seed": 7,
    "degree": { "min": 1, "max": 15, "value": 3 },
    "regularization": { "enabled": true, "type": "ridge", "lambda": 0 },
    "showErrorCurve": true
  }
}
```

- Generates train and validation sets from `trueFunction` plus noise (seeded). A degree slider refits the polynomial.
- A side chart shows train error vs validation error across all degrees (the U-curve), with the current degree marked.
- With `regularization` on, a $\lambda$ slider (log scale) shows the curve smoothing.

### V14 `threshold-slider` (Tier 4; B1.6, B6.4)

```json
{
  "lens": "threshold-slider",
  "visualizerData": {
    "scores": { "positive": [0.9, 0.8, 0.75, 0.4], "negative": [0.6, 0.3, 0.2, 0.1, 0.05] },
    "threshold": 0.5,
    "show": ["histogram", "confusion", "metrics", "roc"]
  }
}
```

- `scores` can instead be `{ "generate": { "nPos": 100, "nNeg": 900, "separation": 1.5, "seed": 3 } }`.
- Moving the threshold updates the confusion matrix, precision, recall, F1 and the current point on the ROC curve. The AUC is shown.

### V15 `boundary-painter` (Tier 4; B2.5, B3, C1.1)

```json
{
  "lens": "boundary-painter",
  "visualizerData": {
    "dataset": "moons",
    "seed": 1,
    "models": ["logistic", "knn", "svm-rbf", "tree"],
    "params": { "knn": { "k": 5 }, "svm-rbf": { "C": 1, "gamma": 1 }, "tree": { "maxDepth": 3 } },
    "allowDrawing": true
  }
}
```

- `dataset`: `blobs` | `moons` | `circles` | `xor` | `custom` (with `points: [[x, y, label], ...]`).
- `allowDrawing`: click to add class-A points, shift-click (or a toggle on mobile) for class B.
- The decision regions are shaded on a grid. Parameter sliders retrain live.
- Models are implemented in TypeScript (simple versions are enough: logistic via GD, kNN, a small SMO SVM or kernel perceptron, a CART tree). Training must run under 300 ms for 300 points; use a Web Worker if needed.
- Shows the train accuracy.

### V16 `tree-viewer` (Tier 4; B3.5, B4)

```json
{
  "lens": "tree-viewer",
  "visualizerData": {
    "tree": {
      "feature": "petal_length", "threshold": 2.45, "gini": 0.667, "samples": 150,
      "left":  { "leaf": true, "class": "setosa", "samples": 50, "gini": 0 },
      "right": { "feature": "petal_width", "threshold": 1.75, "samples": 100, "gini": 0.5,
                 "left": { "leaf": true, "class": "versicolor", "samples": 54 },
                 "right": { "leaf": true, "class": "virginica", "samples": 46 } }
    },
    "predict": { "petal_length": 5.1, "petal_width": 1.9 }
  }
}
```

- Draws the tree top-down. With `predict`, the decision path is animated and highlighted.
- Collapsible nodes for deep trees.
- **Lesson-writer rule:** export trees from sklearn with a script, not by hand.

### V17 `cluster-animator` (Tier 4; B5.1–2)

```json
{
  "lens": "cluster-animator",
  "visualizerData": {
    "algorithm": "kmeans",
    "k": 3,
    "dataset": "blobs",
    "seed": 4,
    "init": "random",
    "showInertia": true
  }
}
```

- `algorithm`: `kmeans` | `gmm-em` (draws covariance ellipses, with soft colours for responsibilities).
- Step / Play buttons go through assign → update. Inertia (or log-likelihood) is charted per iteration.
- "Re-seed" shows how a different initialization gives a different result.

### V18 `nn-playground` (Tier 5; C1.2, C2)

A small, TensorFlow-Playground-style network.

```json
{
  "lens": "nn-playground",
  "visualizerData": {
    "dataset": "circles",
    "hiddenLayers": [4, 2],
    "activation": "tanh",
    "learningRate": 0.03,
    "editable": ["hiddenLayers", "activation", "learningRate"],
    "seed": 0
  }
}
```

- Network diagram with edge thickness and colour showing weights. Each neuron has a mini heat-map.
- Output decision region, plus train/test loss curves. Play/pause/step epoch.
- Implemented in TypeScript (plain arrays). No TensorFlow.js needed at this size.

### V19 `conv-stepper` (Tier 5; D2.1, later computer vision)

```json
{
  "lens": "conv-stepper",
  "visualizerData": {
    "input": [[0,0,0,0,0],[0,1,1,1,0],[0,1,0,1,0],[0,1,1,1,0],[0,0,0,0,0]],
    "kernel": [[1,0,-1],[1,0,-1],[1,0,-1]],
    "stride": 1,
    "padding": 0,
    "editable": ["kernel", "stride", "padding"],
    "presets": ["edge-vertical", "edge-horizontal", "blur", "sharpen"]
  }
}
```

- The kernel slides over the input, showing the element-wise products and their sum for the current position. The output grid fills in.
- Shows the output-size formula $\lfloor (n + 2p - k)/s \rfloor + 1$ with the current numbers.
- Optional `"image": "/content/cnns/digit.png"` (grayscale) instead of a numeric `input`.

### V20 `unroll-viewer` (Tier 5; D2.2–4)

```json
{
  "lens": "unroll-viewer",
  "visualizerData": {
    "cell": "rnn",
    "sequence": ["the", "cat", "sat"],
    "showGradients": false
  }
}
```

- Shows a recurrent cell folded and unrolled over time (toggle). `cell`: `rnn` | `lstm` | `gru`; LSTM/GRU show their gates.
- `showGradients`: a backward animation where the arrow thickness shrinks over time steps (vanishing gradient). Optional "clip" toggle.

### V21 `attention-viewer` (Tier 5; D2.8, E1)

```json
{
  "lens": "attention-viewer",
  "visualizerData": {
    "tokens": ["The", "animal", "didn't", "cross", "because", "it", "was", "tired"],
    "weights": [[...8 numbers...], "...8 rows..."],
    "heads": null,
    "causalMask": false
  }
}
```

- Heat-map (query rows × key columns) plus a "lines" view: hover a token to see its attention as line thickness to the other tokens.
- `heads`: an optional array of weight matrices with head tabs. `causalMask` greys out the upper triangle.
- **Lesson-writer rule:** weights are computed by a script (a real small model or a hand-designed example), and each row sums to 1 (the validator checks this).

### V22 `tensor-shape` (Tier 5; C3, D2.5, E1, E3)

```json
{
  "lens": "tensor-shape",
  "visualizerData": {
    "steps": [
      { "label": "Input batch", "shape": [32, 3, 28, 28] },
      { "label": "Conv 3→16, k=3, p=1", "shape": [32, 16, 28, 28] },
      { "label": "MaxPool 2", "shape": [32, 16, 14, 14] },
      { "label": "Flatten", "shape": [32, 3136] }
    ],
    "quiz": [{ "atStep": 2, "answer": [32, 16, 14, 14] }]
  }
}
```

- Each tensor is drawn as a labelled box/stack scaled by its dimensions, with the shape written beside it. This catches the most common deep-learning bug: shape mismatches.
- Optional `quiz`: the learner enters a shape before it's revealed (`answer` is secret).

---

## 7. App-level features (after Phase 2)

These sit around the chapters and need per-user accounts. Data model changes go in a new Prisma migration each.

| ID | Feature | What to build | Content needed from the lesson writer |
|----|---------|---------------|---------------------------------------|
| **F1** | **Review queue (spaced repetition)** | A `ReviewItem` table (`userId`, `chapterId`, `itemId`, `kind`, `dueAt`, `interval`, `ease`). A missed quiz question, quick-check or "review again" flip card schedules a review: 1 → 3 → 7 → 16 → 35 days (SM-2-lite; a correct answer moves to the next interval, a wrong one resets to 1). A home-page card says "N reviews due", and `/review` shows due items one at a time, reusing the quiz/quick-check components. | Nothing extra; it uses existing questions. |
| **F2** | **Glossary + formula sheet** | Each chapter can declare `"glossary": [{ "term": "norm", "definition": "...", "latex": "\\|\\cdot\\|" }]` at chapter level. `/glossary` lists terms from completed chapters only, and is searchable. **Hover terms:** in RichText, `[[norm]]` renders as a dotted-underlined term with a popover definition. `/formulas` collects `summary.formulas` and `formula-intuition` formulas from completed chapters, grouped by module. | `glossary` array per chapter and `[[term]]` links in text. |
| **F3** | **Notes drawer** | A side drawer on chapter pages with per-chapter markdown notes (a `Note` table), autosaved, plus explain-back answers (B13) listed read-only. `/notes` shows all notes. | — |
| **F4** | **Skill tree map** | `/map`: modules as nodes laid out by the prerequisite arrows in `docs/CURRICULUM.md`. Encode the arrows as `"prerequisites": ["linear-algebra"]` in each module `config.json`. Nodes are coloured locked / available / in progress / done, and clicking opens the module. | `prerequisites` in each module config. |
| **F5** | **Mistake log** | `/mistakes`: wrong answers from quiz and graded blocks, grouped by mastery dimension, each with a link back to the block (`/chapters/<slug>#<blockId>`) and a "retry" button. Needs block anchors: every rendered block gets `id={block.id}`. | Nothing extra. |
| **F6** | **In-chapter outline** | A sticky mini table of contents for the Understand stage, generated from block titles plus `callout` labels. Shows the current position and read-time left (about 200 words per minute, plus 1 minute per visualizer). | Good `title`s on blocks. |
| **F7** | **Search** | `/search`: client-side search over chapter titles, block titles, glossary terms and summary points. Build the index at build time with the `minisearch` package. | — |
| **F8** | **Ask-a-tutor (optional, last)** | A "Ask about this" button on each block opens a chat with the block's content plus the chapter title as context, through a server route calling an LLM API. Needs a cost limit per user per day, a model key in env, and it must never reveal secret fields (send the **public** chapter only). Decide on budget before building. | — |

---

## 8. Contract with the lesson writer

So lessons and components stay in sync:

1. **Use only ✅ components.** If a chapter would be better with a ⬜ component, the writer uses the closest ✅ one now and adds `"_upgrade": "V3 unit-ball"` on that block. The validator ignores keys starting with `_`, and `grep -rn _upgrade src/content` gives the swap list once the component lands.
2. **Generate, don't hand-type, any data that can be computed:** traces (B12), trees (V16), attention weights (V21), eigenvalues, sample statistics. Generator scripts live in `scripts/content/<module-id>/` and are committed with the chapter.
3. **Each chapter gets a test file** (like `tests/norms-chapter.test.ts`) that checks: the schema passes, only known types and lenses are used, quiz answers score 100%, coding solutions pass their `tests`, the starter code fails them, and any computed numbers match.
4. **Per-chapter budget:**
   - **Understand:** 12–20 blocks, including at least 1 interactive block (B5/B7/B8/B10), 1 visualizer and 1 `summary`.
   - **Reinforce:** 2–4 blocks plus 2–3 practices.
   - **Practice:** 3–5 maths, 1–2 coding, 2 concept.
   - **Quiz:** 8–10 questions covering at least 3 dimensions, with at least 1 `debugging` and 1 `interview`.
   - **Apply:** 3 milestones with tests.
5. **Antigravity changes a JSON format only by editing this file first** and listing the affected chapters in the commit message. The lesson writer then updates those chapters.

---

## 9. Suggested work plan for Antigravity

1. Phase 1 (T1–T17) is done. Merge PR #3 (`phase-1`) into `master` first, so this work starts from the finished platform.
2. **Tier 0** (C0.1–C0.7). RichText first: everything renders through it.
3. **Tier 1** (B1–B10, Q1–Q3, V1–V3), then mark the status ✅. The lesson writer can start **A1 and A2** at this point.
4. **Tier 2** (B11–B13, V4–V7) → lessons for A3–A4. **Tier 3** (V8–V11) → lessons for A5–A6.
5. Phase 2 (Google sign-in), then the **App** features F1–F7.
6. **Tiers 4–5** as the lessons for Parts B–D approach.
