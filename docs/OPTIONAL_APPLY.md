# Optional Apply Stage

**Audience:** Antigravity.
**Why:** not every chapter has a natural project. In A1, *Vector Spaces* (A1.4) and *Affine Spaces* (A1.8) are conceptual, and a forced Apply project would be filler. Those chapters should end at the Test: pass the quiz and the chapter is complete.
**Rule:** a chapter **without** a `stages.apply` object has 4 stages (Understand → Reinforce → Practice → Test). A chapter **with** one works exactly as today.
**Not in scope:** any change for chapters that have Apply.

Do this before chapter A1.4 is added; A1.1–A1.3 all have Apply.

---

## A1. Schema

`src/content/validation.ts`:
- In `ChapterSchema.stages`, make `apply: ApplyStageSchema.optional()`.
- The rest of the Apply rules (milestones, tests) apply unchanged **when** `apply` is present.
- Unique-id registration does **not** skip a missing `apply`: the `superRefine` in `ChapterSchema` calls `chapter.stages.apply.milestones.forEach(...)` (around line 1562) and **crashes** with "Cannot read properties of undefined" for a chapter without Apply. Guard it: `(chapter.stages.apply?.milestones ?? []).forEach(...)`. Found while testing A1.4: with this guard, the schema change and the loader change (A2.1), all 8 current chapters validate.

`docs/CONTENT_GUIDE.md` section 2: say that `apply` is optional, and that leaving it out makes the chapter complete when the Test is passed.

## A2. One helper for "which stages does this chapter have?"

Add to `src/lib/constants.ts` (no React, no server imports, so client and server can share it):

```ts
export function stagesFor(chapter: { apply?: unknown } | { stages?: { apply?: unknown } }): StageType[]
```

It returns `STAGE_ORDER` without `APPLY` when the chapter has no apply section, and `STAGE_ORDER` otherwise. Accept both the raw chapter shape (`stages.apply`) and the loader's flattened `Topic` shape (`apply`), whichever the callers use.

From now on, **every** place that loops over stages uses `stagesFor(chapter)` instead of `STAGE_ORDER`: TopicFlow (stepper, footer dots, previous/next buttons, "Stage n of N" text), TopicStepper, MasteryBreadcrumbs, and any progress percentage.

### A2.1 The content loader must not invent an Apply stage

`getLocalChapterBySlug()` in `src/lib/content-loader.ts` currently builds an `apply` object for **every** chapter, with a default instruction ("Implement the system.") when the JSON has none. Then `stagesFor()` would always see an Apply stage. Change the loader so `topic.apply` is `undefined` when `stages.apply` is missing, and update its type to `apply?: …`. Check `toPublicChapter()` (already guarded with `if (chapter.apply)`) and every `topic.apply.…` access for the undefined case.

The first real chapter without Apply is `linear-algebra/04-vector-spaces` (A1.4). Use it in the A5 tests alongside the Test Lab fixture.

## A3. Server: completion on passing the Test

In `src/lib/learning-engine.ts`:

1. `submitQuiz(userId, topicId, questions, answers)` gets one more input: whether the chapter has Apply. The caller loads the chapter anyway, so pass `hasApply: boolean`.
2. When the quiz is **passed** and `hasApply` is false:
   - keep `highestStage = TEST` (do **not** raise to APPLY, since that stage doesn't exist for this chapter);
   - set `completedAt = now` if it isn't set yet;
   - update mastery exactly as now.
3. When `hasApply` is true: unchanged (raise to APPLY).
4. `markChapterComplete` and the Apply routes (`/api/apply/*`, unlock route with `currentStage: "APPLY"`): for a chapter without Apply, return **400** "This chapter has no Apply stage".
5. The quiz response (`/api/progress/[chapterId]/unlock` with TEST, and `/api/evaluate/quiz`) adds `chapterCompleted: boolean`, so the client knows to show the completion screen.

Everything that reads completion (`completedAt`) is already correct: chapter locking (`isChapterLocked`), module progress, the skill map, streaks and the dashboard need no change. Check each with a test.

## A4. Client

1. **Stepper and footer** show 4 steps for no-Apply chapters (via `stagesFor`). There must be no locked "Apply" pill.
2. **After passing the Test** in a no-Apply chapter, the quiz results screen replaces "Proceed to Apply" with a **Chapter complete** panel containing:
   - "Chapter complete ✓" and the score;
   - a **Next chapter →** button linking to the next chapter in the module (or the next module's first chapter), or "Back to dashboard" if it was the last one;
   - a secondary "Review this chapter" link that goes back to Understand.
3. A failed Test behaves exactly as now (retry).
4. Revisiting a completed no-Apply chapter: all 4 stages are open, and the Test shows the attempt history as now.

## A5. Tests

1. **Fixture chapter** `src/content/modules/test-lab/chapters/03-no-apply.json`: copy `00-pipeline-test.json`, give it new ids (`test-no-apply`, slug `03-no-apply`), and **delete the `apply` section**. Add it to `test-lab/config.json`.
2. **Unit:** `stagesFor` returns 4 or 5 stages for each shape.
3. **Engine** (`tests/engine.test.ts`): for a no-Apply chapter, a passed quiz sets `completedAt` and leaves `highestStage = TEST`; a failed quiz sets neither.
4. **API:** `currentStage: "APPLY"` on a no-Apply chapter returns 400; `/api/apply/result` returns 400.
5. **Validator:** a chapter with no `apply` validates; a chapter with an `apply` missing `milestones` still fails.
6. **E2E** (`tests/e2e`): open `/chapters/03-no-apply`, finish all 4 stages using the known answers from `PHASE_1_PLATFORM_READINESS.md` section 4, check the "Chapter complete" panel appears, and check the next chapter in Test Lab is unlocked.

## A6. Related fix: quiz `ordering` items reveal the answer

Found while writing A1.1. For the quiz `ordering` type, `toPublicChapter()` removes `correctAnswer` but sends `items` **in the order they are written in the JSON**, and the UI shuffles them only on screen. If an author writes the items in the correct order (the natural way), the answer is visible in the page data.

Fix it like the `drag-order` block (C0.7): in `toPublicChapter()`, shuffle quiz `ordering` items with a seed derived from the question id, and map the learner's submitted order back to the original indices before grading. Add a test: the public copy's item order differs from `correctAnswer` order for `00-pipeline-test` and `01-systems-of-equations`.

Until then, authors store ordering items scrambled (A1.1 does this).

## Done when

- [ ] A1–A6 are implemented, one commit each: `apply(A3): complete no-apply chapters on quiz pass`.
- [ ] `npm run validate:content`, `npm test`, `npm run test:e2e` and `npm run build` pass.
- [ ] `02-component-gallery`, `00-pipeline-test` and every real chapter with Apply behave exactly as before.
