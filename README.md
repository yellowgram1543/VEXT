# ML Cognitive Coach

An intelligent, state-driven Machine Learning Cognitive Coach that enforces active learning through a gated, multi-stage flow.

## 🚀 Core Value
This platform prioritizes deep understanding and practical application over passive content consumption. Progression is strictly controlled by a gated stage system, ensuring mastery before moving forward.

## 🧠 Learning Flow
Every topic follows a 5-stage mastery path:
1. **Understand (Content)**: High-signal theoretical foundation.
2. **Reinforce (Example)**: Socratic prompts and detailed examples.
3. **Practice (Exercise)**: Interactive coding (Python) or math validation.
4. **Test (Quiz)**: Scenario-based and visual-analysis assessment (80% gate).
5. **Apply (Project)**: Hands-on implementation in a laboratory environment.

## 🛠️ Technical Stack
- **Framework**: Next.js 15 (App Router, TypeScript)
- **State Machine**: Prisma + SQLite - per-user progress, quiz attempts and mastery. The server decides every stage unlock.
- **Content Layer**: Local JSON in `src/content/modules` (primary). Sanity CMS is optional.
- **Execution Engine**: Node.js `child_process` for Python and `mathjs` for symbolic evaluation.
- **UI/UX**: Neo-Brutalist Design (Tailwind CSS, Space Grotesk, Inter).

## 🏁 Getting Started

### 1. Install Dependencies
```bash
npm install
```

### 2. Environment
```bash
cp .env.example .env
```
Set `NEXTAUTH_SECRET` to any long random string. The Sanity variables can stay empty: the app then uses local JSON content only.

### 3. Database Setup (SQLite)
```bash
npx prisma migrate dev
```
This creates `prisma/dev.db` (ignored by git) from `prisma/migrations`. To start over: `npx prisma migrate reset`.

Until login pages exist, visitors who are not signed in share a `guest-user` account, which the app creates automatically.

### 4. Run Development Server
```bash
npm run dev
```

## 🗺️ Roadmap & Authoring
- Phase 1 readiness plan: [`docs/PHASE_1_PLATFORM_READINESS.md`](docs/PHASE_1_PLATFORM_READINESS.md) (notes in [`docs/PHASE_1_NOTES.md`](docs/PHASE_1_NOTES.md)).
- Content authoring reference: [`docs/CONTENT_GUIDE.md`](docs/CONTENT_GUIDE.md) (validate chapters with `npm run validate:content`).
- What makes the lessons good, what works already and what is planned (real datasets, projects, baselines): [`docs/LEARNING_EXPERIENCE.md`](docs/LEARNING_EXPERIENCE.md).
- Full lesson map (modules, chapters, subtopics): [`docs/CURRICULUM.md`](docs/CURRICULUM.md).
- Every teaching component and its JSON format, in build order: [`docs/COMPONENTS.md`](docs/COMPONENTS.md).
- Fixture chapters with known answers live in `test-lab` (`/chapters/00-pipeline-test` and `/chapters/01-guide-check`, dev only).
- Number answers can be exact, have a `tolerance`, or be a **range** such as `"0.85..0.95"`, in every stage. Learners may type `2/3`, `1,200`, `1e-5` or `97%`. Rules: [Number Answers](docs/CONTENT_GUIDE.md#number-answers-ranges-and-rounding).
- UI reference mockups are stored in [`design/mockups/`](design/mockups/).

## 🧪 Testing
Run the test suites for the learning engine and evaluators (after step 3, so the database exists):
```bash
npx vitest
```
`tests/evaluators.test.ts` also needs `python` on your PATH.

## 🔒 Known limitations
- Practice coding exercises and Apply milestone tests run in the browser (Pyodide); test source is fetched just before running (`/api/practice/code-tests`, `/api/apply/tests`) and pass/fail results are reported by the browser (`/api/practice/code-result`, `/api/apply/result`). Math and concept exercises and quizzes are graded on the server. Full server-side sandboxed code grading is planned for Phase 4.
- All signed-out visitors currently share a single `guest-user` account (per-user Google sign-in is planned for Phase 2).
- **Server-side Python runner is disabled by default.** Setting `ENABLE_SERVER_PYTHON=true` re-enables `/api/evaluate/apply` and `runPython`, which are **not sandboxed** — **never** enable `ENABLE_SERVER_PYTHON=true` on a public deployment until a real container/sandbox exists (Phase 4).

---
*Built with technical playfulness and high-contrast signal.*
