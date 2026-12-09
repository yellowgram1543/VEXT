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

## 🗺️ Roadmap
The current phase is documented task by task in [`docs/PHASE_1_PLATFORM_READINESS.md`](docs/PHASE_1_PLATFORM_READINESS.md).
A fixture chapter with known answers lives at `/chapters/00-pipeline-test` (dev only).
Numerical quiz and math practice questions support an optional `tolerance` field (defaults to `1e-9`) and accept signed decimals and simple fractions such as `2/3`.

## 🧪 Testing
Run the test suites for the learning engine and evaluators (after step 3, so the database exists):
```bash
npx vitest
```
`tests/evaluators.test.ts` also needs `python` on your PATH.

## 🔒 Known limitations
- Practice code runs in the browser (Pyodide), so the server trusts the client when Practice is finished. Planned for Phase 4.
- Quiz answers are still sent to the browser with the page, so a determined user can read them. The server grades every submission, but hiding the answers is a later step.
- The server-side Python runner (`/api/evaluate/*`) is not sandboxed. Do not deploy it publicly.

---
*Built with technical playfulness and high-contrast signal.*
