# Phase 1 Notes

Issues, trade-offs, and legacy content errors recorded during Phase 1 (per Rule 5 & Rule 9 of `docs/PHASE_1_PLATFORM_READINESS.md`).

---

## T3: Pre-existing content validation errors in `demo` and `linear-algebra`

Per Rule 5, learning content in `src/content/modules/demo` and `src/content/modules/linear-algebra` is **not edited** during Phase 1. The files below are listed in `KNOWN_BAD_CONTENT` in `src/content/validate-all.ts` so `npm run validate:content` stays green while strictly validating `test-lab` and any newly added chapters. Run `npm run validate:content -- --all` to print them again.

- `demo/chapters/01-ultimate-showcase.json`
  - `stages.practice.tabs.coding.questions.0.tests`: missing required `tests` string
  - `stages.apply.tests`: missing required `tests` string
- `linear-algebra/chapters/01-systems-of-equations.json`
  - `stages.apply.tests`: missing required `tests` string
- `linear-algebra/chapters/02-matrices.json`
  - `stages.practice.tabs.coding.questions.0.tests`: missing required `tests` string
  - `stages.practice.tabs.coding.questions.1.tests`: missing required `tests` string
  - `stages.apply.tests`: missing required `tests` string
- `linear-algebra/chapters/03-gaussian-elimination.json`
  - `stages.apply.tests`: missing required `tests` string
- `linear-algebra/chapters/04-vector-spaces.json`
  - `<file>`: invalid JSON syntax (`Unexpected token '\', ..."formula": \\mathcal{"... is not valid JSON`)
- `linear-algebra/chapters/05-linear-mappings.json`
  - `stages.apply.tests`: missing required `tests` string
- `linear-algebra/chapters/06-affine-spaces.json`
  - `stages.apply.tests`: missing required `tests` string

---

## T5: `prediction-prompt` blocks

`prediction-prompt` blocks in Understand/Reinforce are non-graded self-reflection reveals, so their `data.answer` / `data.explanation` fields are kept in `toPublicChapter` rather than routed through `/api/check-answer`. All graded answers, explanations, reference solutions, and test suites in `practice`, `quiz`, and `apply` are stripped before serialization (except interview/scenario quiz rubrics, which are renamed from `correctAnswer` to `rubric`).

---

## T7: Practice coding test delivery and Pyodide trust boundary

Because coding exercises execute in the browser via Pyodide, the server cannot independently verify code execution without a server-side sandbox (planned for Phase 4):
- Test assert snippets are kept out of initial page props (`toPublicChapter`) and fetched on demand via `POST /api/practice/code-tests` right before running.
- Pass/fail results are reported by the browser to `POST /api/practice/code-result` and persisted as `Submission` rows checked by `advanceStage`.

---

## T8: Apply stage Pyodide milestone tests

Apply milestone tests follow the same browser-side Pyodide pattern as Practice coding:
- Milestone assert snippets are fetched on demand via `POST /api/apply/tests` and executed in Pyodide.
- Milestone pass/fail results and postmortem reflections (>= 50 chars) are submitted via `POST /api/apply/result` and verified by `markChapterComplete`.

---

## T10: Chapter locking scope

Within a module, chapter *n* is locked until chapter *n - 1* has a non-null `completedAt`. The first chapter of each module is always open, and modules themselves are **not** locked against each other (decision for Phase 1). Set `UNLOCK_ALL=true` on the server to preview locked chapters and stages (on Vercel, changing `UNLOCK_ALL` takes effect after a **Redeploy**, with no code change needed).

---

## T14: Playwright E2E browser prerequisite

`tests/e2e/test-chapter.spec.ts` and `playwright.config.ts` are configured to run against `test.db` (`UNLOCK_ALL` unset) via `npm run test:e2e`. Before running E2E locally for the first time, install Playwright's Chromium binary with `npx playwright install chromium`. All 4 API route integration suites in `tests/api/routes.test.ts` run under `npm test` with no browser required.

---

## T16: CI lint and Google Fonts notes

- `eslint.config.mjs` ignores `scratch/**` and `design/**` and downgrades `@typescript-eslint/no-explicit-any` to `warn` so `npm run lint` in CI blocks on real React/Next/TypeScript errors without failing on ~110 pre-existing `any` annotations in legacy visualizers and tests.
- `next/font/google` fetches `Space Grotesk`, `Inter`, and `JetBrains Mono` at build time. This works on GitHub Actions runners with internet access; offline local builds may fail fetching Google Fonts.
