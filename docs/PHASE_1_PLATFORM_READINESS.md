# Phase 1: Platform Readiness (before any new content)

**Audience:** an AI coding agent (Antigravity) or a developer working through this list task by task.
**Goal:** after this phase, a chapter written as JSON goes through all 5 stages (Understand, Reinforce, Practice, Test, Apply) exactly as designed. The server enforces every gate, no answers leak to the browser, every learner action is graded or recorded for real, and broken content is caught before it reaches the app.
**Not in this phase:** login/signup (Phase 2, Google sign-in), new learning content (Phase 3), deployment and Postgres (Phase 6).

---

## 0. Read this first (rules for the agent)

1. **This is Next.js 16, not the Next.js you know.** Read `AGENTS.md`. Before using any Next.js API, check `node_modules/next/dist/docs/`. In particular, route `params` are a `Promise` and must be awaited.
2. **Work one task at a time, in the order given.** Each task lists what it depends on. Do not start a task before its dependencies are done.
3. **After every task, run the full check** (section 3) and fix everything before moving on. Never leave the build red.
4. **One commit per task**, with the message `phase1(T<number>): <short summary>`, for example `phase1(T4): hide quiz answers from the browser`.
5. **Do not edit learning content** in `src/content/modules/demo` or `src/content/modules/linear-algebra`, except where a task explicitly says so (T3 only moves files, it never rewrites them). The fixture chapter `src/content/modules/test-lab` may be extended when a task needs it.
6. **The server decides; the client only displays.** Never add an API that accepts a score, a `userId`, an expected answer or a "passed" flag from the browser. The current user always comes from `getCurrentUserId()` in `src/lib/auth.ts`.
7. **Keep `getCurrentUserId()` as the only way to find the user.** Phase 2 swaps in Google sign-in behind it, so nothing else should read sessions directly.
8. **Do not change the visual design** (Neo-Brutalist styles, `DESIGN_SYSTEM.md`) beyond what a task needs. New UI must reuse the existing classes.
9. If a task turns out to be impossible or ambiguous, stop. Write the problem in `docs/PHASE_1_NOTES.md` and move to the next independent task. Do not guess.

---

## 1. Where things stand (starting point)

Already done (Phase 0):

- **Database:** SQLite through Prisma 6 (`prisma/schema.prisma`, migration `20261209000000_init`). `DATABASE_URL="file:./dev.db"` creates `prisma/dev.db`.
- **Per-user tables:** `Progress` is one row per (userId, chapterId). `QuizAttempt`, `Submission` and `UserMastery` all belong to a user.
- **Guest account:** until login exists, signed-out visitors share a real `guest-user` row that is created automatically.
- **Server-side gating:** `POST /api/progress/[chapterId]/unlock` decides every stage transition.
  - Understand, Reinforce and Practice advance one step at a time, only from the highest unlocked stage.
  - The quiz is graded on the server from raw answers (`src/lib/quiz-grading.ts`, shared with the client).
  - Apply marks the chapter complete.
  - Skipping ahead returns **403**.
- **Optional Sanity:** the app runs on local JSON content with no Sanity variables set.
- **Fixture chapter:** `src/content/modules/test-lab/chapters/00-pipeline-test.json` (section 4). Visible only outside production.

Known gaps that this phase closes:

| # | Gap | Task |
|---|-----|------|
| 1 | `npx vitest` deletes rows in the **real dev database** | T1 |
| 2 | Modules are a hardcoded list in `content-loader.ts` | T2 |
| 3 | Content schema accepts almost anything (`z.any()` everywhere) | T3 |
| 4 | Duplicate chapter files in `linear-algebra/chapters` | T4 |
| 5 | Quiz/practice answers are sent to the browser inside page props | T5 |
| 6 | Numerical answers need an exact string match ("0.67" vs "0.667") | T6 |
| 7 | Practice is completed by pressing a button; nothing is checked | T7 |
| 8 | Coding exercises have no tests, so code can never be graded | T7 |
| 9 | Apply stage is **simulated**: fake pipeline, random "gauntlet" score | T8 |
| 10 | Server-side Python runner is not sandboxed (arbitrary code execution) | T9 |
| 11 | Chapter locking is switched off (`isChapterLocked` always returns false) | T10 |
| 12 | Streak is hardcoded to 7; `/debug/*` pages are public; mockups sit in the repo root | T11 |
| 13 | Pyodide script loads on every page | T12 |
| 14 | No way to retake a quiz or reset a chapter while testing | T13 |
| 15 | No API or end-to-end tests; no CI | T14, T16 |
| 16 | No missing-content, database-down or Pyodide-failure states | T15 |
| 17 | No authoring guide for whoever writes content in Phase 3 | T17 |

---

## 2. Task list

Each task has: **Why**, **Steps**, **Files**, **Done when** (acceptance checks). A task is finished only when every "Done when" item is true.

### T1: Separate test database

**Depends on:** nothing.
**Why:** `tests/engine*.test.ts` run `deleteMany()` on whatever `DATABASE_URL` points at, which is your real `prisma/dev.db`.

**Steps**
1. Create `.env.test` with `DATABASE_URL="file:./test.db"`. Add `test.db` to `.gitignore` (already covered by `*.db`).
2. Create `tests/setup/global-setup.ts`. It loads `.env.test` and runs `npx prisma migrate reset --force --skip-seed` against that URL once before all tests.
3. In `vitest.config.ts`:
   - set `globalSetup` to that file;
   - set `env: { DATABASE_URL: 'file:./test.db' }`;
   - set `fileParallelism: false`, because the DB tests share one file.
4. Add a guard at the top of every DB test file: throw if `process.env.DATABASE_URL` does not contain `test.db`.
5. Add npm scripts: `"test": "vitest run"` and `"test:watch": "vitest"`.

**Files:** `vitest.config.ts`, `tests/setup/global-setup.ts`, `.env.test`, `package.json`, `tests/engine.test.ts`, `tests/engine-integration.test.ts`.

**Done when**
- `npm test` passes.
- Your `prisma/dev.db` row counts are unchanged afterwards. Check with `npx prisma studio` before and after.
- Running a DB test with `DATABASE_URL=file:./dev.db` throws immediately.

### T2: Discover modules automatically

**Depends on:** nothing.
**Why:** adding a module should only mean adding a folder.

**Steps**
1. In `src/lib/content-loader.ts`, replace the hardcoded `moduleIds` with a scan of `src/content/modules/*/config.json` (use `fs-utils.ts`). Sort by `config.order`.
2. Keep the existing `devOnly` rule. A config with `"devOnly": true` is skipped when `NODE_ENV === 'production'`, unless `NEXT_PUBLIC_SHOW_TEST_CONTENT === 'true'`.
3. Remove the `console.log('CONTENT_ROOT:'...)` in `fs-utils.ts`.
4. Add `getChapterById(chapterId)` next to `getLocalChapterBySlug`, and use it in `src/lib/chapter-source.ts` instead of the manual loop.

**Done when**
- A new folder `src/content/modules/zz-tmp/config.json` appears in the sidebar without code changes. Delete it after checking.
- `NODE_ENV=production` hides Test Lab, and `NEXT_PUBLIC_SHOW_TEST_CONTENT=true` shows it again.
- Unit test `tests/content-loader.test.ts` covers ordering and `devOnly`.

### T3: Strict content schema and `npm run validate:content`

**Depends on:** T2.
**Why:** Phase 3 will produce many JSON chapters, often written by an AI from textbooks. Errors must be caught by a command, not by a learner seeing a blank card.

**Steps**
1. Rewrite `src/content/validation.ts` so the schema describes the **file format** (the shape of the JSON on disk):
   - **Quiz questions:** a discriminated union on `type`.
     - `mcq`, `true-false`, `debugging`, `interpretation`, `model-selection`, `image-analysis`: `options: string[]` (min 2) and `correctAnswer: integer` within `options` range.
     - `numerical`: `correctAnswer: string | number`, plus optional `tolerance: number` (see T6).
     - `interview`, `scenario`: `correctAnswer: string[]` (min 2), the rubric points.
     - `ordering`: `items: string[]` and `correctAnswer: integer[]`, a permutation of the items' indices.
     - All types: `id`, `question`, `explanation` required; `dimension` optional, one of `Theory | Numerical | Coding | Practical | Intuition | Arch`.
   - **Blocks:** `type` must be a key of `BlockRegistry` (`src/components/blocks/index.tsx`). Export the list of keys from a plain `.ts` file so the validator does not import React. For `visualizer` blocks, `data.lens` must be a key of `VisualizerRegistry`.
   - **Practice math questions:** require `id`, `question` and `answer`.
   - **Practice coding questions:** require `id`, `instruction`, `initialCode`, `solution` and **`tests`** (see T7).
   - **Practice concept questions:** require `options` and an integer `correctAnswer`.
   - **Apply:** require `instruction`, at least 1 milestone, and **`tests`** (see T8).
   - **Uniqueness:** ids must be unique across the whole chapter (blocks, questions, milestones).
2. Make sure the chapter `id` and `slug` in each chapter file match the entry in its module's `config.json`.
3. Create `scripts/validate-content.ts`:
   - It validates every module config and chapter.
   - Each error prints as `file → path.to.field: message`.
   - It exits with code 1 if anything fails.
   - Add `"validate:content": "tsx scripts/validate-content.ts"` (add `tsx` as a dev dependency).
4. In development, `getLocalChapterBySlug` keeps logging validation errors. It must also show a visible red "Content error" banner on the chapter page, listing the errors. In production it only logs.
5. Add `tests/content.test.ts`, which runs the validator over all content and expects zero errors.

**Done when**
- `npm run validate:content` passes on `test-lab`.
- Breaking the test chapter on purpose gives a clear error naming the file and field, with exit code 1. Try: set `t-q1.correctAnswer` to `9`, or a block type to `"txt"`.
- Errors in `demo` and `linear-algebra` are listed in `docs/PHASE_1_NOTES.md`, not fixed in the content (rule 5). If they block the build, add them to an explicit `KNOWN_BAD_CONTENT` allowlist in the script, with a comment.

### T4: Remove duplicate chapter files

**Depends on:** T3.
**Why:** `linear-algebra/chapters` has two files each for 01, 02 and 03 (e.g. `01-systems-of-equations.json` and `01-systems-and-matrices.json`). Only the ones listed in `config.json` are used.

**Steps**
1. List the chapter files that are **not** referenced by `linear-algebra/config.json`.
2. Move (do not delete) them to `src/content/_archive/linear-algebra/`. This folder is outside `modules/`, so it is never loaded.
3. Add `src/content/_archive/README.md` explaining what these files are.

**Done when** every file in `src/content/modules/*/chapters` is referenced by its `config.json`, and the validator checks this from now on.

### T5: Keep answers on the server

**Depends on:** T3.
**Why:** today `correctAnswer`, `answer`, `solution` and `expected` are serialized into the chapter page. Anyone can read them in the browser dev tools, and since T7/T8 make Practice and Apply graded, those answers become worth hiding too.

**Steps**
1. Create `src/lib/public-chapter.ts` with `toPublicChapter(chapter)`. It returns a copy with these fields removed:
   - quiz: `correctAnswer` and `explanation`. **Exception:** for `interview` and `scenario`, keep `correctAnswer`. Those are rubric points the learner ticks, so they must be visible after the learner writes their answer. Rename that field `rubric` in the public copy.
   - practice math: `answer` and `expected`;
   - practice coding: `solution` and `tests`;
   - practice concept: `correctAnswer` and `explanation`;
   - apply: `tests`;
   - any block `data.answer` / `data.explanation` under `prediction-prompt`. Reveal these through the same check endpoint, or accept them as non-graded and leave them in. Record which you chose in NOTES.
2. `src/app/chapters/[slug]/page.tsx` passes only `toPublicChapter(topic)` to `TopicFlow`.
3. Create `POST /api/check-answer` with body `{ chapterId, kind: 'quiz' | 'practice-math' | 'practice-concept', questionId, value }`.
   - Grade with the same functions as the final submission (`checkCorrect` in `quiz-grading.ts`; `compareMath` for math).
   - Return `{ correct, explanation, correctAnswer }`. Revealing the answer after an attempt is intended; that is how the UI shows feedback.
   - Record every call as a `Submission` row (stage `TEST` or `PRACTICE`).
4. Change `QuizCell` and `PracticeCell` to call this endpoint for per-question feedback, instead of comparing locally.
   - `QuizCell`'s final "continue" still sends **all answers** to the unlock route. The server grades the whole set there; per-question checks never unlock anything.
5. Add a "Show solution" button for practice coding. It calls `GET /api/solution?chapterId&questionId` and is allowed only after at least one run of that exercise is recorded (see T7).

**Done when**
- View the page source of `/chapters/00-pipeline-test` and search for `"correctAnswer"`, `"answer"`, `"solution"` and `"tests"`. The only matches are the interview rubric (renamed `rubric`).
- The quiz still shows right/wrong and explanations after each answer.
- Passing and failing the test chapter quiz behaves as in section 4.

### T6: Numerical answers with tolerance

**Depends on:** T3.
**Why:** `"0.67"` vs `"0.667"` vs `"2/3"` should all count as correct when the content allows it.

**Steps**
1. In `quiz-grading.ts`, for `numerical`:
   - parse the learner's value (allow a leading `+`/`-`, decimals, and simple fractions `a/b`, using `mathjs` `evaluate` on a whitelisted pattern only);
   - compare with `Math.abs(given - expected) <= tolerance`;
   - `tolerance` comes from the question, with a default of `1e-9`, i.e. exact unless the content says otherwise.
2. The same rule applies to practice math questions that are plain numbers. Symbolic answers keep using `compareMath`.
3. Extend `tests/quiz-grading.test.ts`: `0.67` with tolerance `0.01` accepts `0.666`, `2/3` and `0.67`, and rejects `0.7`. Malformed input such as `"abc"` or `"1/0"` is wrong and does not throw.
4. Add `"tolerance": 0.01` to one test-lab question, and update section 4 if the expected inputs change.

**Done when** the tests above pass, and the README/authoring guide documents `tolerance`.

### T7: Real Practice grading (math on the server, code in Pyodide with tests)

**Depends on:** T5, T6.
**Why:** right now "Practice complete" is a button. The gate is meant to require that the learner actually solved the exercises.

**Rules for completing Practice:**
- **Math:** every math question has at least one `Submission` with `success = true`, recorded through `/api/check-answer`.
- **Concept:** every concept question was answered correctly at least once, also through `/api/check-answer`.
- **Coding:** every coding exercise passed its `tests` in Pyodide. Code runs in the browser, so the server cannot verify this independently. The client reports `POST /api/practice/code-result { chapterId, questionId, passed, stdout }`, and the server stores it as a `Submission`. This is a trust gap; document it in the README "Known limitations".

**Steps**
1. Coding `tests` is a Python snippet of `assert` statements. To run, the client executes the learner's code, then the tests, in the same Pyodide namespace. It counts as passed if no exception is raised. Show the failing assert line and message.
   - **The test source must not reach the browser before submission (T5).** So: the client asks `POST /api/practice/code-tests { chapterId, questionId }`, the server returns the test source, and the client runs it once. This is a pragmatic compromise; note it in NOTES.
2. In `advanceStage` (`learning-engine.ts`), when `fromStage === PRACTICE`, load the chapter (`getChapterById`) and verify the rules above from `Submission` rows. If any are missing, throw `StageLockedError` listing the unsolved question ids.
3. `PracticeCell` shows a per-exercise status (unsolved / solved) and enables the "complete" button only when all are solved. The server is still the authority.
4. Tests: an engine test proving Practice cannot advance until all three kinds are solved, using the test-lab ids.

**Done when** section 4 Practice steps work, and `curl -X POST .../unlock -d '{"currentStage":"PRACTICE"}'` before solving returns 403 with the missing ids.

### T8: Make the Apply stage real

**Depends on:** T7.
**Why:** `ApplyCell.tsx` currently fakes everything. `runPipeline` animates milestones with `setTimeout`, and `startGauntlet` sets `Math.random() * 20 + 75` as a score. The code the learner writes is never run.

**Steps**
1. Content format: `apply.tests` is a Python snippet of asserts, like practice coding. Each milestone may have its own `tests` snippet, so milestones can pass one by one. Add these to the test-lab chapter, matching its three milestones (`add_all` with two vectors, many vectors, `ValueError` on mismatched lengths).
2. Keep the 4 visual steps (Design, Code, Gauntlet, Postmortem) but make them honest:
   - **Design:** the strategy text is saved (store as a `Submission` with stage `APPLY` and `content` = JSON of the design doc).
   - **Code:** "Run" executes the learner's code in Pyodide (`usePyodide`), with real stdout/stderr.
   - **Gauntlet:** runs each milestone's tests in Pyodide. The milestone shows completed only if its tests pass. The "robustness score" becomes `passedTests / totalTests`, never random.
   - **Postmortem:** the reflection text is saved; minimum length 50 characters.
3. The client reports results with `POST /api/apply/result { chapterId, milestoneResults: {id: boolean}[], reflection }`. The server records them, and `markChapterComplete` requires all milestones passed and a reflection present. Same trust gap as T7; document it.
4. Remove the starter code hardcoded in `ApplyCell` (`def solve(): pass`). Use `apply.initialCode` from content, falling back to the current text.

**Done when** section 4 Apply steps work, and there is no `Math.random` or simulated `setTimeout` progress left in `ApplyCell.tsx`.

### T9: Lock down the server-side Python runner

**Depends on:** T7, T8 (they move all code execution to Pyodide).
**Why:** `src/lib/evaluators/python.ts` runs any code on the server. Its blocklist is bypassed by `__import__('os')`.

**Steps**
1. Gate `runPython` behind `ENABLE_SERVER_PYTHON=true`. When it isn't set, it returns `{ error: 'Server-side Python is disabled' }` without spawning anything.
2. `/api/evaluate/apply` returns **501** when it is disabled. Remove the code branch from `/api/evaluate/practice`; it is math only already.
3. Try `python3` first, then `python`, so it works on more systems when enabled.
4. `tests/evaluators.test.ts`: skip the Python block unless `ENABLE_SERVER_PYTHON=true`.
5. README: a clear warning that this flag must never be enabled on a public deployment until a real sandbox exists (Phase 4).

**Done when** with the flag unset, nothing in the app can start a Python process. Check with `grep -rn "spawn(" src`: only `python.ts`, behind the flag.

### T10: Chapter locking (sequential unlock across chapters)

**Depends on:** T2.
**Why:** `isChapterLocked` in `src/lib/progress-utils.ts` returns `false` ("TEMPORARY").

**Steps**
1. Implement the rule: within a module, chapter *n* is locked until chapter *n − 1* has `completedAt`. The first chapter of each module is always open. Modules themselves are not locked (decision for now; record it).
2. Add a dev override: `NEXT_PUBLIC_UNLOCK_ALL=true` disables locking, so content authors can preview everything.
3. Enforce it on the server too:
   - the chapter page shows a "Locked: finish <previous chapter> first" screen instead of the content;
   - `/unlock` and `/check-answer` return 403 for a locked chapter.
4. Unit tests for `isChapterLocked`.

**Done when** in `linear-algebra`, chapter 2 is locked for a fresh user and unlocks after chapter 1 is completed. `test-lab` (one chapter) is always open.

### T11: Remove fake and leftover bits

**Depends on:** nothing.

**Steps**
1. **Streak.** Replace `const streak = 7` in `ProgressContext.tsx` with a real value computed on the server: the number of consecutive days, ending today or yesterday, with at least one `Submission` or `QuizAttempt` for the user. Use the user's local date (Asia/Kolkata by default) and keep the timezone in one constant. Pass it from `layout.tsx` like `progressData`.
2. **Debug pages.** `/debug/*` pages call `notFound()` when `NODE_ENV === 'production'`.
3. **Mockups.** Move `stitch_ml_dashboard/` to `design/mockups/`, and mention it in the README.
4. **Junk files.** Delete `test-sanity.ts` from the repo root (or move it to `scripts/`). Check `GEMINI.md`, `AI_REFERENCE.md` and `plan.txt`, and move planning notes into `docs/`.
5. **Hardcoded mastery.** Remove any leftover `prototype-user-id` and other hardcoded ids: `grep -rn "prototype\|default-user" src` must be empty.
6. **Fake UI timers.** Remove fake `setTimeout` "analysis" delays that pretend work is happening (e.g. `handleRevealChecklist` in `QuizCell` waits 1200 ms for nothing). Delays used purely for animation can stay.

**Done when** each grep above is empty, and the streak shows 0 for a fresh user, then 1 after one answer today.

### T12: Load Pyodide only where it is needed

**Depends on:** nothing.

**Steps**
1. Remove the `<Script src=".../pyodide.js" strategy="beforeInteractive">` from `src/app/layout.tsx`.
2. In `usePyodide.ts`, inject the script on first `initPyodide()` call. Put the version in one constant (`PYODIDE_VERSION = '0.26.1'`) used for both the script and `indexURL`.
3. Show a real loading state ("Loading Python... first time takes ~10 s") and a clear error state if loading fails (offline, CDN blocked).
4. Load `numpy` by default. Load `scikit-learn` only when a chapter's code imports `sklearn` (check with a regex before running).

**Done when** the network tab on the home page shows no Pyodide requests, and the first "Run" on a coding exercise loads it and works.

### T13: Retake quizzes and reset a chapter

**Depends on:** T5.

**Steps**
1. A failed quiz shows "Try again". It resets the quiz UI; the server keeps every `QuizAttempt` (history).
2. Show the best score and the number of attempts on the quiz screen (`GET /api/progress/[chapterId]` returns them).
3. Add `DELETE /api/progress/[chapterId]`. It deletes this user's `Progress`, `Submission` and `QuizAttempt` rows for that chapter, but not mastery. It is allowed only when `NODE_ENV !== 'production'` or the chapter is `devOnly`.
4. Add a small "Reset chapter (dev)" button in the chapter footer, visible only in development.

**Done when** you can run section 4 several times in a row with the reset button, without touching the database by hand.

### T14: API and end-to-end tests

**Depends on:** T1, T5, T7, T8, T13.

**Steps**
1. **API tests** (`tests/api/*.test.ts`). Call the route handlers directly with `new Request(...)` and mock `getCurrentUserId` to return a test user. Cover:
   - unlock: in-order advance works, skipping gives 403, an invalid stage gives 400;
   - the quiz: pass, fail, and that a sent `score` is ignored;
   - `check-answer`: correct and wrong;
   - Practice: completion refused until all exercises are solved;
   - Apply: completion requires milestones and a reflection;
   - two users do not see each other's progress.
2. **End-to-end tests.** Add Playwright (`@playwright/test`) with `tests/e2e/test-chapter.spec.ts`. It starts the dev server on the test DB and walks through **section 4 exactly**, including one failed quiz and a retake. Add `"test:e2e": "playwright test"`.
3. E2E runs against `test.db` with `NEXT_PUBLIC_UNLOCK_ALL` unset.

**Done when** `npm test` and `npm run test:e2e` both pass from a fresh clone, after `npm install`, `cp .env.example .env` and `npx prisma migrate dev`.

### T15: Empty, error and loading states

**Depends on:** T3, T12.

**Steps**
1. `src/app/chapters/[slug]/not-found.tsx`: friendly "Chapter not found", with a link home.
2. **Database unreachable.** Today pages log a warning and show default data silently. Instead, show one small banner ("Progress can't be saved right now") so the learner knows.
3. **Unlock refused (403).** Show the server's message in a toast or inline note. Today it is only logged to the console (`TopicFlow.handleUnlock`).
4. Pyodide load failure (T12).
5. **Chapter with no quiz questions.** Today the client silently shows `DEMO_QUESTIONS`. In development, show a warning banner. In production, the validator (T3) must prevent this.

**Done when** each case can be triggered by hand and shows a clear message. Check for: a bad slug, the DB file renamed, unlock called while still locked, offline mode, and a chapter with an empty quiz.

### T16: Continuous integration

**Depends on:** T1, T3, T14.

**Steps**
1. Add `.github/workflows/ci.yml`: on push and PR, run Node 20, `npm ci`, `npx prisma migrate deploy` (with `DATABASE_URL=file:./ci.db`), `npm run lint`, `npx tsc --noEmit`, `npm run validate:content`, `npm test`, and `npm run build`.
2. E2E in CI is optional for now (Playwright browsers are large). Add it as a separate, manually triggered job.
3. `next/font/google` needs network access at build time. That is fine on GitHub runners; note it if a build fails offline.

**Done when** the workflow is green on a branch.

### T17: Content authoring guide

**Depends on:** T3, T5, T6, T7, T8 (it documents their final formats).
**Why:** Phase 3 turns textbooks into chapters (often via an AI prompt). That needs one precise reference.

**Steps.** Write `docs/CONTENT_GUIDE.md` containing:
1. **Folder layout:** module `config.json` fields (`id`, `slug`, `order`, `title`, `description`, `chapters[]`, `devOnly`) and chapter file naming.
2. **Each stage:** what it is for pedagogically (one line each, from README) and its exact JSON shape.
3. **Every block type** in `BlockRegistry`: purpose, required fields, a minimal JSON example. Copy real examples from `test-lab` and `demo`.
4. **Every visualizer lens** in `VisualizerRegistry`, with its `visualizerData` shape. Read each component's props to get these right.
5. **Every quiz question type:** fields, how it is graded, what `correctAnswer` means, `tolerance`, `dimension` values and how they feed mastery.
6. **Practice and Apply `tests`:** how to write the assert snippets, and that they run after the learner's code in the same namespace.
7. **Rules:** unique ids, LaTeX escaping in JSON (`\\frac`), image URLs, and keeping explanations short.
8. **Checking a chapter:** run `npm run validate:content`, then open the chapter with `NEXT_PUBLIC_UNLOCK_ALL=true`.
9. **The AI prompt template:** a ready-to-use prompt that turns a book section into a chapter JSON in this format.

**Done when** someone who has never seen the code could write a valid new chapter from the guide alone. Test it by writing a second fixture chapter `test-lab/01-guide-check.json` from the guide, and checking that it validates and renders.

---

## 3. The full check (run after every task)

```bash
npx tsc --noEmit
npm run lint
npm run validate:content     # from T3 on
npm test                     # uses test.db from T1 on
npm run build
```

Then run `npm run dev` and walk through section 4 by hand, at least for the stages the task touched.

---

## 4. The test chapter: `Test Lab → Pipeline Test: Adding Vectors`

**URL:** `http://localhost:3000/chapters/00-pipeline-test` (dev only)
**Files:** `src/content/modules/test-lab/config.json` and `src/content/modules/test-lab/chapters/00-pipeline-test.json`
**Automated checks:** `tests/test-chapter.test.ts` (schema, loader, grading)

The chapter is deliberately trivial (adding 2D vectors), so every answer is obvious and the test checks the **platform**, not the maths. Each quiz question also states its answer in its text, so you can test quickly.

### What it contains

| Stage | Contents | What it tests |
|-------|----------|---------------|
| Understand | 15 blocks: text (PortableText), story, analogy, mental-model, formula-intuition, visualizer (geometry), worked-example, pitfall, socratic-prompt, prediction-prompt, comparison, counterexample, think-aloud, case-study, pipeline | Every major block type renders; LaTeX renders |
| Reinforce | 1 mental-model block, 1 practice prompt | Reinforce renders and advances |
| Practice | 1 math (`answer: "4"`), 1 coding (`add(a, b)`, with `tests`), 1 concept (`correctAnswer: 1`) | All three tabs; grading from T7 |
| Test (quiz) | 5 questions: mcq, true-false, numerical, debugging, interview | Every graded type; 80% pass mark |
| Apply | `add_all(vectors)` with 3 milestones | Apply flow from T8 |

### Known answers

| Question | Type | Correct input |
|---|---|---|
| Practice math `t-math-1` | math | `4` |
| Practice coding `t-code-1` | code | `return a + b` |
| Practice concept `t-concept-1` | concept | option 2: "(1, 2) and (3, 4)" |
| Quiz `t-q1` | mcq | option 2: "(4, 6)" |
| Quiz `t-q2` | true-false | "True" |
| Quiz `t-q3` | numerical | `5` |
| Quiz `t-q4` | debugging | option 3: "The arrays have different lengths" |
| Quiz `t-q5` | interview | write ≥ 20 characters, then tick all 3 points |

Apply reference solution (for T8 milestone tests):

```python
import numpy as np

def add_all(vectors):
    if len({len(v) for v in vectors}) > 1:
        raise ValueError("all vectors must have the same length")
    total = np.zeros(len(vectors[0]))
    for v in vectors:
        total = total + v
    return total
```

### Manual test script (expected results)

Start from a reset chapter (T13 button, or delete this user's rows).

1. **Open the chapter.** Only Understand is unlocked; the other stages show a lock.
2. **Understand.** All 15 blocks render with no console errors, and the geometry visualizer shows 3 arrows. Press continue: Reinforce unlocks.
3. **Skip test (security).** In the browser console:
   ```js
   await fetch('/api/progress/test-pipeline/unlock', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({currentStage:'PRACTICE'})}).then(r => r.status)
   ```
   → **403**. Then repeat with `{currentStage:'TEST', answers:{}, score: 1}` → **403** (TEST isn't unlocked yet; the score is ignored anyway).
4. **Reinforce.** Continue: Practice unlocks.
5. **Practice.**
   - After T7: "Complete" stays disabled until all three exercises are solved. Enter `5` for math: wrong. Enter `4`: correct.
   - Coding: run the starter code. The tests fail on the first assert. Fill in `return a + b` and run: tests pass.
   - Concept: pick option 2: correct.
   - Complete: Test unlocks.
6. **Quiz, failing.** Answer t-q1 wrong (option 1) and t-q5 with only 1 of 3 ticks, everything else right. Score is **60%**: failed. Apply must stay locked, and the page must not move to Apply.
7. **Quiz, retake and pass with exactly 80%.** Answer everything right except t-q1. Score is **80%**: passed, and Apply unlocks.
   - T13: the quiz screen shows 2 attempts and best 80%.
8. **Mastery.** The home dashboard radar shows a Numerical / Theory / Coding / Intuition increase for this user.
9. **Apply** (after T8).
   - Design text saved.
   - Code: paste the reference solution and run it.
   - Gauntlet: all 3 milestones pass, robustness 3/3.
   - Postmortem: ≥ 50 characters.
   - Complete: the chapter shows completed and the home mastery % increases.
10. **Persistence.** Restart `npm run dev` and reload. The chapter is still completed and all stages are unlocked.
11. **Isolation** (after Phase 2, or with two guest-id overrides in a test). A second user sees the chapter fresh.
12. **Answer leak check** (after T5). View source and search for `correctAnswer`. Only the interview `rubric` field is present.

Every step above should also exist as an automated assertion in `tests/e2e/test-chapter.spec.ts` (T14).

---

## 5. Definition of done for Phase 1

- All tasks T1–T17 are complete, or recorded in `docs/PHASE_1_NOTES.md` with a reason.
- Section 3 passes, and CI (T16) is green.
- Section 4 passes by hand and in Playwright.
- `docs/CONTENT_GUIDE.md` exists, and the guide-check chapter validates.
- The README "Known limitations" is updated. The only expected remaining items are:
  - code results are reported by the browser (Pyodide);
  - the code-test source is fetched just before running;
  - all signed-out visitors share the guest account (fixed in Phase 2).

---

## 6. Phase 2 preview: Google sign-in (do NOT build in this phase)

Recorded here so that Phase 1 work does not make it harder:

- **Provider:** NextAuth v4 `GoogleProvider` (already compatible with `PrismaAdapter`; the `Account` table exists). Needs `GOOGLE_CLIENT_ID` / `GOOGLE_CLIENT_SECRET` from Google Cloud Console, and the redirect URI `http://localhost:3000/api/auth/callback/google`.
- **Plan:** Google only. Remove the credentials provider, `bcrypt` and `User.password`. This means no password storage, reset emails or brute-force protection to build.
- **Session strategy:** keep `jwt`. `src/lib/auth.ts` already copies `token.sub` into `session.user.id`.
- **Guest progress merge:** on first sign-in, move the `guest-user` rows (Progress, QuizAttempt, Submission, UserMastery) to the new user, inside a transaction. Where both have a row for the same chapter, keep the higher `highestStage`.
  - Because all guests share one row today, Phase 2 should first give each browser its own guest user (a random id in a cookie), so one person's merge does not take another's progress.
- **Entry point:** nothing outside `getCurrentUserId()` and `src/lib/auth.ts` should need to change.
