# UI Polish: Layout, Spacing and Readability

**Audience:** Antigravity.
**Goal:** keep the Neo-Brutalist look (thick borders, hard shadows, brand colours) but make every page calm, spacious and readable at every screen size. Lessons are about to be written, and learners will spend hours reading in this layout.
**Not in scope:** new features, new components, colour or font changes.

Reference screenshots of the current state are in `docs/ui/before/` (taken at 390, 1366 and 1920 px wide). Fonts in those shots are fallbacks because Google Fonts was blocked where they were taken; the layout problems are real.

---

## 0. What is wrong today (diagnosis)

| # | Problem | Where it shows | Cause in code |
|---|---------|----------------|---------------|
| 1 | **Phone is unusable.** The sidebar opens by default and takes ~65% of a 390 px screen; banners wrap to one word per line; the top bar overflows. | `before/phone-chapter.png` | `Sidebar.tsx` has no mobile drawer mode; TopNav has no small-screen layout. |
| 2 | **Huge empty margins on wide screens, cramped content in the middle.** At 1920 px the lesson column is ~560 px wide. | `before/xl-chapter.png`, user screenshot 2 | Two nested `max-w-[1000px]` containers (`layout.tsx:89` and `TopicFlow.tsx:399`), each with padding, and the outline rail inside the same 1000 px. |
| 3 | **Boxes inside boxes inside boxes.** Stage panel card → block card → inner bordered box (e.g. "Intuition"), each with its own border and shadow. Everything looks the same weight, so nothing stands out. | `before/laptop-norms-mid.png` | Every component draws its own `border-3 … shadow-[…]`. |
| 4 | **Tiny text.** Many labels are 9–10 px uppercase with wide letter-spacing ("GLOBAL MASTERY", "STAGE PROGRESS", "CALCULATION"). | All pages | `text-[9px]`, `text-[10px]` used widely. |
| 5 | **Wrong and inconsistent names.** The stage header says "MODULE 03 PRACTICE": it is stage 3, not module 3. Stages are called Content / Example / Practice / Quiz / Apply in the UI, but Understand / Reinforce / Practice / Test / Apply everywhere else. Apply steps say "Phase 01". | `TopicFlow.tsx:224`, `constants.ts` `STAGE_LABELS`, `ApplyCell.tsx:258` | — |
| 6 | **Stage stepper wraps** onto two lines at ~850 px (APPLY drops below). | User screenshot 1 | Fixed-size pills with `gap`, no compact mode. |
| 7 | **Top bar is crowded and truncates early.** The topic title is cut at 180 px even when there is space; "Stage progress" duplicates the stepper; the Global Mastery bar has no number; labels overlap on narrow widths. | `TopNav.tsx:50,67` | — |
| 8 | **Duplicate banners.** The "Progress can't be saved" banner renders twice (layout and chapter page). | `before/xl-chapter.png` | `src/app/layout.tsx` and `src/app/chapters/[slug]/page.tsx` both render it. |
| 9 | **Sidebar wastes space.** Chapter names truncate at ~20 characters; seven Study Tools buttons take ~200 px of height and squeeze the module list; collapsed mode shows unexplained "M0 / M1" circles. | `before/laptop-home.png`, user screenshot 1 | `Sidebar.tsx` |
| 10 | **Home dashboard repeats empty radar charts:** one per module card plus a global one. | `before/laptop-home.png` | `ModuleCard.tsx` |
| 11 | **Visualizer details.** Geometry arrowheads are large black triangles instead of the vector's colour; point labels overlap arrows. | `before/laptop-norms-mid2.png` | `GeometryVisualizer.tsx` markers |
| 12 | Next.js dev indicator ("N" / "Issues") sits on top of the sidebar's Search button. | All pages (dev only) | `next.config.ts` |

---

## 1. Layout system (do this first; most problems disappear)

### U1. One layout grid with fixed widths

Define these once as CSS variables in `globals.css` and use them everywhere. Do not add new `max-w-[…]` values in components.

```css
:root {
  --sidebar-w: 280px;          /* expanded */
  --sidebar-w-collapsed: 72px;
  --topnav-h: 64px;
  --reading-w: 720px;          /* prose column: ~70 characters per line */
  --wide-w: 1040px;            /* visualizers, tables, code, quiz */
  --rail-w: 240px;             /* outline */
  --page-pad: clamp(16px, 4vw, 48px);
  --block-gap: 32px;           /* space between blocks */
}
```

Chapter page structure (≥ 1440 px):

```
┌ sidebar 280 ┬──────────── main ────────────────────────────┬ rail 240 ┐
│             │  stepper (centred, max --wide-w)              │ outline  │
│             │  stage header                                 │ (sticky) │
│             │  blocks: prose max --reading-w, centred;      │          │
│             │          "wide" blocks max --wide-w, centred  │          │
└─────────────┴───────────────────────────────────────────────┴──────────┘
```

- Remove the inner `max-w-[1000px]` in `layout.tsx:89` and `TopicFlow.tsx:399`. Main gets only `padding-inline: var(--page-pad)`.
- **Block widths.** Text-like blocks (`text`, `story`, `analogy`, `callout`, `mental-model`, `pitfall`, `summary`, `think-aloud`…) are limited to `--reading-w`. These are `wide` (limited to `--wide-w`): `visualizer`, `comparison`, `runnable-code`, `code-trace`, `matrix`-input questions, `figure` with `maxWidth > 720`, every Practice / Test / Apply cell. Put this list in one place (`src/components/blocks/layout.ts`), not in each component.
- **Outline rail.** At ≥ 1440 px it is a sticky right column outside the content. Below 1440 px it becomes a collapsed "On this page ▾" button at the top of the Understand stage. It must never take width from the reading column.

**Done when** at 1366 × 768 with the sidebar expanded, the reading column is 680–720 px, and at 1920 × 1080 the reading column is 720 px with balanced margins (no side over 2× the other, excluding the sidebar and rail).

### U2. Mobile and tablet

| Width | Sidebar | Top bar | Outline |
|-------|---------|---------|---------|
| < 768 px | Off-canvas drawer, **closed by default**, opened by a ☰ button in the top bar; overlay behind it; closes on navigation, overlay tap and Esc. | ☰ · topic title (truncated) · streak icon + number · avatar | "On this page" dropdown |
| 768–1279 px | Collapsed (72 px icon rail) by default; can be expanded as an overlay. | Full, without the mastery bar | Dropdown |
| ≥ 1280 px | Expanded by default; the user's choice is remembered in `localStorage` (wrapped in try/catch). | Full | Rail at ≥ 1440 px |

- Body text never sits closer than 16 px to the screen edge.
- **No horizontal page scroll at 360 px.** Wide blocks scroll horizontally *inside* themselves (tables, code, matrices), with a fade on the overflowing edge.
- Tap targets are at least 44 × 44 px.

**Done when** the 390 px screenshots of home, chapter (Understand), Practice and Quiz show no overflow, no one-word-per-line text, and the drawer works.

---

## 2. Components of the shell

### U3. Top bar

- **Left:** topic title. It takes the free space (`flex: 1; min-width: 0`), truncates with an ellipsis and has a `title` attribute with the full name. Remove `max-w-[180px]`.
- **Middle:** stage chip "Stage 3 of 5 · Practice". Remove the separate "Stage progress" bar (the stepper already shows progress).
- **Right:** Global mastery as a bar **with the number** ("Mastery 12%", label 12 px), then the streak, then the avatar.
- Height `--topnav-h` (64 px). Labels at least 12 px. Nothing overlaps from 360 px to 1920 px.

### U4. Stage names (one source of truth)

- Set `STAGE_LABELS` to **Understand, Reinforce, Practice, Test, Apply**. These match all docs and content. Use them in the stepper, top bar, footer buttons and headers.
- Stage header: replace "MODULE 0{n}" with **"Stage {n} of 5"**. The big title is the stage name; the subtitle comes from a new `STAGE_DESCRIPTIONS` map (e.g. Practice → "Solve every exercise to unlock the test").
- `ApplyCell` "Phase 0{n}" → "Step {n} of 4: Design / Code / Gauntlet / Postmortem".
- Footer buttons: "Prev module" / "Next block" → **"← Previous stage"** / **"Next stage →"** (or "Continue to Reinforce →" when the stage is complete, as now).

### U5. Stage stepper never wraps

- ≥ 900 px: the current pills in one row; the connectors shrink first.
- < 900 px: compact mode. Five numbered circles (✓ done, filled current, lock for locked) joined by a line, and the current stage name under the row. Tapping a circle navigates, if unlocked.
- Sticky under the top bar while scrolling a stage (`position: sticky; top: var(--topnav-h)`), with a white background and a bottom border, at a reduced height of 48 px.

### U6. Banners

- One `<StatusBanners/>` in the layout renders all global notices (database unreachable, 403 unlock messages, offline Pyodide). Remove the copy in `chapters/[slug]/page.tsx`.
- Each banner is dismissible for the session and at most 2 lines on desktop.
- Dev-only "Content error" banners: collapsed to one line ("Content errors (3) ▸") that expands on click.

### U7. Sidebar

- **Width** 280 px; resizable (as now) between 240 and 360 px.
- **Chapter rows:**
  - number + title ("1.3 Gaussian elimination"), wrapping to 2 lines instead of truncating;
  - a status icon on the right (✓ completed, ● in progress, 🔒 locked);
  - the current chapter highlighted as now.
- **Module headers:** "A1 · Linear Algebra" plus a small "2/8" progress count. Expanded only for the current module by default; others collapsed.
- **Study tools:** one row of 7 icon buttons (36 px) with tooltips, in a collapsible "Study tools" section pinned to the bottom (≤ 56 px tall when collapsed). The module list gets the rest of the height.
- **Collapsed (72 px) mode:** one icon per module showing its short code ("A1") with a tooltip of the full name; clicking expands the sidebar to that module. Remove the "M0 / M1" circles.
- Hide `devOnly` modules behind a "Dev" divider at the bottom in development.

---

## 3. Content area

### U8. Fewer boxes: one level of card

Rule: **only one level of bordered, shadowed card is visible at a time.**

- The stage panel (`TopicFlow` stage wrapper) loses its outer border and shadow. It becomes plain page content with a stage header.
- Top-level blocks keep the Neo-Brutalist card (`border-3`, hard shadow), but the shadow is reduced to `4px 4px` (from 6–12 px).
- **Anything inside a block card** (intuition notes, formula boxes, worked-example steps, hints, option buttons) uses a **flat** style: a tinted background (`bg-brand-light/40`) and/or a 3 px left border. **No** outer border and **no** shadow. Example: `formula-intuition`'s "Intuition" box today is a second bordered box under the formula box; it becomes a tinted strip inside the same card.
- Not every block needs a card. `text` and `think-aloud` render as plain prose with no card, so the page reads like a lesson, not a dashboard. Cards are for things that stand out: callouts, visualizers, interactive blocks, worked examples, summaries.

### U9. Vertical rhythm

- Space between blocks: `var(--block-gap)` (32 px). Between the stage header and the first block: 40 px.
- Inside cards: 24 px padding on desktop, 16 px on phones (currently up to 48 px in places).
- Remove empty spacer divs and fixed heights that create gaps (e.g. the large blank area above the first block in `before/xl-chapter.png`).

### U10. Typography

- **Minimum font size 12 px anywhere** (replace every `text-[9px]`, `text-[10px]`, `text-[11px]`).
- **Reading text:** 17 px, line-height 1.7, colour `brand-dark` at 85% opacity; paragraphs spaced 0.9 em.
- **Uppercase + wide letter-spacing** only for small badges and eyebrow labels (≤ 3 words, 12 px, `tracking-[0.12em]`), never for sentences or headings longer than 4 words.
- **Heading scale:** stage title 32 px; block title 22 px; sub-labels 14 px.
- **KaTeX:** inline maths at 1.05 em; display maths centred with 16 px vertical margin; long display equations scroll horizontally inside their container instead of overflowing.

### U11. Practice, Test and Apply cells

- Use `--wide-w`. Question text at reading size (17 px), not bold.
- Answer input and "Check answer" button on one row ≥ 640 px, stacked below that. The button is disabled with a visible reason ("Type an answer first"), not just faded.
- The status chip ("Unsolved / Solved") sits top-right of the card; the hint button sits below the question, left-aligned.
- Practice tab bar: equal-width tabs, each with a solved count ("Math 2/4").

### U12. Visualizer polish (GeometryVisualizer)

- Arrowheads use the vector's own colour and are scaled to the stroke width (one SVG `<marker>` per colour, or draw heads as polygons).
- Labels: placed at the arrow tip, offset away from the arrow direction; a white halo (`paint-order: stroke; stroke: white; stroke-width: 4px`) so they stay readable over grid lines; simple collision avoidance (nudge down 14 px if two labels overlap).
- SVG height is capped at 480 px on desktop and keeps its aspect ratio on phones.

### U13. Home dashboard

- Module cards: title, one-line description, a progress bar with "3/8 chapters · 12% mastery", and a "Continue →" button. **Remove the per-module radar charts.** Keep one global Cognitive Profile radar.
- Layout at ≥ 1280 px: module cards in a 2-column grid on the left (8/12), with the profile, the reviews-due card and "Continue where you left off" stacked on the right (4/12). At < 1280 px: one column, with "Continue where you left off" first.
- Remove the faint "MACHINE LEARNING LAB" ghost title in the top bar on the home page (use the same top bar as everywhere, with the page title "Dashboard").

### U14. Dev indicator

- In `next.config.ts`, set `devIndicators: { position: 'bottom-right' }` so it doesn't cover the sidebar.

---

## 4. Checking the result

### U15. Screenshot script

Add `scripts/ui-screens.ts` (Playwright, already a dependency):

1. Start from a running dev server (`BASE_URL`, default `http://localhost:3000`) with `NEXT_PUBLIC_UNLOCK_ALL=true`.
2. Capture: `/`, `/chapters/01-norms` (Understand, top and scrolled ~1500 px), its Practice and Test stages, `/debug/components`, `/review` and `/map`.
3. Do this at **390 × 844, 768 × 1024, 1366 × 768 and 1920 × 1080**.
4. Save to `docs/ui/after/<width>-<page>.png`.
5. Add `"ui:screens": "tsx scripts/ui-screens.ts"`.

Also add an automated check, `tests/e2e/layout.spec.ts`. On each page and width above:

- `document.documentElement.scrollWidth <= window.innerWidth` (no horizontal scroll);
- no visible text element has a computed `font-size` below 12 px;
- exactly 0 or 1 element with `role="status"` banner text "Progress can't be saved";
- the stepper's bounding box height is ≤ 72 px (it never wraps).

### Definition of done

- [ ] U1–U14 are implemented.
- [ ] `docs/ui/after/` is committed, and each "before" problem in section 0 is visibly fixed in the matching "after" shot.
- [ ] `tests/e2e/layout.spec.ts` passes.
- [ ] Section 3 of `PHASE_1_PLATFORM_READINESS.md` (the full check) still passes.
- [ ] No component outside `globals.css` introduces a new `max-w-[…]`, `text-[9px]` or `text-[10px]` (check with `grep -rn` before committing).
- [ ] One commit per task: `ui(U3): top bar layout`.
