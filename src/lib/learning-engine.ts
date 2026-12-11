import { prisma } from "./prisma";
import { StageType } from "@prisma/client";
import { STAGE_ORDER } from "./constants";
import { compareMath } from "./evaluators/math";
import { runPython } from "./evaluators/python";
import { AnswerValue, PASS_MARK, QuizBreakdown, QuizQuestion, checkCorrect, gradeQuiz } from "./quiz-grading";
import { scheduleReviewItem } from "./review-queue";
import { getAllModules, getChapterById } from "./content-loader";
import { getPrerequisiteChapter, isChapterLocked } from "./progress-utils";

/** Thrown when a learner tries to act on a stage they have not unlocked. */
export class StageLockedError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "StageLockedError";
  }
}

/** Thrown when an Apply-only action is called on a chapter without an Apply stage. */
export class NoApplyStageError extends Error {
  constructor(message = "This chapter has no Apply stage") {
    super(message);
    this.name = "NoApplyStageError";
  }
}

const stageIndex = (s: StageType) => STAGE_ORDER.indexOf(s);

/** Server-only temporary dev flag to bypass chapter and stage locks. */
const isUnlockAllEnabled = () => process.env.UNLOCK_ALL === "true";

/**
 * Stages the client may finish on its own by pressing "continue".
 * TEST is not here: it only advances through submitQuiz, which grades on the server.
 * PRACTICE is here for now because code runs in the browser (Pyodide); see README.
 */
const SELF_COMPLETABLE: StageType[] = [StageType.UNDERSTAND, StageType.REINFORCE, StageType.PRACTICE];

/**
 * Pure logic to check if a stage is unlocked given the highest unlocked stage.
 */
export function isStageUnlocked(highestUnlocked: StageType, requested: StageType): boolean {
  return stageIndex(requested) <= stageIndex(highestUnlocked);
}

/**
 * Pure logic to determine what the next stage should be.
 */
export function getNextStage(current: StageType, quizScore?: number): StageType {
  const currentIndex = stageIndex(current);

  if (currentIndex === -1 || currentIndex === STAGE_ORDER.length - 1) {
    return current;
  }

  const next = STAGE_ORDER[currentIndex + 1];

  if (next === StageType.APPLY) {
    if (quizScore !== undefined && quizScore >= PASS_MARK) {
      return StageType.APPLY;
    }
    return current; // Stay at TEST if score is below the pass mark
  }

  return next;
}

/**
 * Throws StageLockedError (403) if the chapter's prerequisite chapter in its
 * module has not been completed by this user.
 */
export async function assertChapterUnlocked(userId: string, chapterId: string) {
  if (isUnlockAllEnabled()) return;

  const modules = getAllModules();
  const progressData = await prisma.progress.findMany({
    where: { userId },
    select: { chapterId: true, completedAt: true },
  });

  if (isChapterLocked(chapterId, modules, progressData)) {
    const prereq = getPrerequisiteChapter(chapterId, modules);
    throw new StageLockedError(
      prereq
        ? `Chapter is locked. Finish "${prereq.title}" first.`
        : "Chapter is locked. Complete the previous chapter first."
    );
  }
}

/**
 * DB: Retrieve or create this user's progress for a chapter, and update lastVisitedAt.
 */
export async function getTopicProgress(userId: string, topicId: string) {
  return prisma.progress.upsert({
    where: { userId_chapterId: { userId, chapterId: topicId } },
    update: { lastVisitedAt: new Date() },
    create: {
      userId,
      chapterId: topicId,
      highestStage: StageType.UNDERSTAND,
    },
  });
}

async function raiseStageTo(userId: string, topicId: string, target: StageType) {
  const progress = await getTopicProgress(userId, topicId);
  if (stageIndex(target) <= stageIndex(progress.highestStage)) return progress;

  return prisma.progress.update({
    where: { userId_chapterId: { userId, chapterId: topicId } },
    data: { highestStage: target },
  });
}

/**
 * Returns the set of practice exercise ids that the user has solved at least once
 * for a given chapter (recorded via /api/check-answer or /api/practice/code-result).
 */
export async function getSolvedPracticeIds(userId: string, topicId: string): Promise<string[]> {
  const rows = await prisma.submission.findMany({
    where: {
      userId,
      topicId,
      stage: StageType.PRACTICE,
      success: true,
    },
    select: { content: true },
  });

  const solved = new Set<string>();
  for (const row of rows) {
    try {
      const parsed = JSON.parse(row.content) as { questionId?: unknown };
      if (typeof parsed.questionId === "string" && parsed.questionId.length > 0) {
        solved.add(parsed.questionId);
      }
    } catch {
      // Ignore legacy non-JSON practice submission rows
    }
  }
  return Array.from(solved);
}

/**
 * DB: The learner finished UNDERSTAND, REINFORCE or PRACTICE; unlock the next stage.
 * Re-finishing an earlier stage is a no-op. Finishing a stage that is still
 * locked, or trying to finish TEST/APPLY this way, is refused.
 *
 * For PRACTICE, verifies that every math, concept, and coding exercise in the
 * chapter has at least one successful Submission row for this user.
 */
export async function advanceStage(userId: string, topicId: string, fromStage: StageType) {
  if (!SELF_COMPLETABLE.includes(fromStage)) {
    throw new StageLockedError(`${fromStage} cannot be completed this way.`);
  }

  const progress = await getTopicProgress(userId, topicId);
  const unlockAll = isUnlockAllEnabled();

  if (!unlockAll && stageIndex(fromStage) > stageIndex(progress.highestStage)) {
    throw new StageLockedError(`${fromStage} is still locked (highest unlocked: ${progress.highestStage}).`);
  }

  if (!unlockAll && fromStage !== progress.highestStage) return progress;

  if (!unlockAll && fromStage === StageType.PRACTICE) {
    const chapter = getChapterById(topicId);
    const requiredIds = (chapter?.practice.exercises ?? [])
      .map((ex) => ex.id)
      .filter((id) => id.length > 0);

    if (requiredIds.length > 0) {
      const solvedSet = new Set(await getSolvedPracticeIds(userId, topicId));
      const missing = requiredIds.filter((id) => !solvedSet.has(id));
      if (missing.length > 0) {
        throw new StageLockedError(
          `Practice is incomplete. Solve all exercises first: ${missing.join(", ")}`
        );
      }
    }
  }

  const targetStage = getNextStage(fromStage);
  if (stageIndex(targetStage) <= stageIndex(progress.highestStage)) return progress;
  return raiseStageTo(userId, topicId, targetStage);
}

const MASTERY_FIELDS: Record<string, string> = {
  Theory: "theoryScore",
  Numerical: "numericalScore",
  Coding: "codingScore",
  Practical: "practicalScore",
  Intuition: "intuitionScore",
  Architecture: "architectureScore",
  Arch: "architectureScore",
};

async function updateMastery(userId: string, breakdown: QuizBreakdown) {
  const increments: Record<string, number> = {};
  for (const [dim, stats] of Object.entries(breakdown)) {
    const field = MASTERY_FIELDS[dim];
    if (field && stats.total > 0) {
      increments[field] = (increments[field] || 0) + ((stats.correct / stats.total) * 100) / 5; // weighted increment
    }
  }
  if (Object.keys(increments).length === 0) return;

  const update = Object.fromEntries(Object.entries(increments).map(([k, v]) => [k, { increment: v }]));
  await prisma.userMastery.upsert({
    where: { userId },
    create: { userId, ...increments },
    update,
  });
}

/**
 * DB: Grade a quiz on the server, record the attempt, and unlock APPLY if passed.
 * `questions` must come from the server's copy of the content, never from the client.
 */
export async function submitQuiz(
  userId: string,
  topicId: string,
  questions: QuizQuestion[],
  answers: Record<string, AnswerValue | undefined>,
  hasApply = true
) {
  const progress = await getTopicProgress(userId, topicId);
  if (!isUnlockAllEnabled() && stageIndex(progress.highestStage) < stageIndex(StageType.TEST)) {
    throw new StageLockedError(`The quiz is still locked (highest unlocked: ${progress.highestStage}).`);
  }

  const { score, passed, breakdown } = gradeQuiz(questions, answers);

  const attempt = await prisma.quizAttempt.create({
    data: { userId, topicId, score, passed },
  });

  // Schedule missed questions for spaced-repetition review (F1) and record for mistake log (F5)
  for (const q of questions) {
    const given = answers[q.id];
    if (!checkCorrect(q, given)) {
      await scheduleReviewItem({
        userId,
        chapterId: topicId,
        itemId: q.id,
        kind: "quiz",
      }).catch((e) => console.warn("Failed to schedule review item:", e));

      await prisma.submission
        .create({
          data: {
            userId,
            topicId,
            stage: StageType.TEST,
            content: JSON.stringify({ kind: "quiz", questionId: q.id, value: given ?? null }),
            result: "Incorrect",
            success: false,
          },
        })
        .catch((e) => console.warn("Failed to record missed quiz submission:", e));
    }
  }

  let updated = progress;
  let chapterCompleted = Boolean(progress.completedAt);
  if (passed) {
    if (hasApply) {
      updated = await raiseStageTo(userId, topicId, StageType.APPLY);
    } else {
      const nextHighest =
        stageIndex(progress.highestStage) < stageIndex(StageType.TEST)
          ? StageType.TEST
          : progress.highestStage;
      updated = await prisma.progress.update({
        where: { userId_chapterId: { userId, chapterId: topicId } },
        data: {
          highestStage: nextHighest,
          completedAt: progress.completedAt ?? new Date(),
        },
      });
      chapterCompleted = true;
    }
    await updateMastery(userId, breakdown);
  }

  return { attempt, score, passed, breakdown, progress: updated, chapterCompleted };
}

/**
 * DB: Evaluate a math practice submission and record it.
 * `expected` must come from the server's copy of the content.
 */
export async function evaluatePractice(
  userId: string,
  topicId: string,
  type: "math",
  submission: string,
  expected: string
) {
  const progress = await getTopicProgress(userId, topicId);
  if (!isUnlockAllEnabled() && !isStageUnlocked(progress.highestStage, StageType.PRACTICE)) {
    throw new StageLockedError("Practice is still locked.");
  }

  const success = type === "math" && compareMath(submission, expected);
  const result = success ? "Correct" : "Incorrect";

  await prisma.submission.create({
    data: { topicId, stage: StageType.PRACTICE, userId, content: submission, result, success },
  });

  if (success && progress.highestStage === StageType.PRACTICE) {
    await raiseStageTo(userId, topicId, StageType.TEST);
  }

  return { success, result };
}

/**
 * DB: Evaluate an apply-stage submission and record it.
 */
export async function evaluateApply(userId: string, topicId: string, submission: string) {
  const progress = await getTopicProgress(userId, topicId);
  if (!isUnlockAllEnabled() && progress.highestStage !== StageType.APPLY) {
    throw new StageLockedError("Apply is still locked. Pass the quiz first.");
  }

  const evalResult = await runPython(submission);
  const result = evalResult.stdout || evalResult.stderr || evalResult.error || "";
  // TODO (Phase 4): grade against hidden tests instead of "it ran without an error".
  const success = !evalResult.error;

  await prisma.submission.create({
    data: { topicId, stage: StageType.APPLY, userId, content: submission, result, success },
  });

  if (success) {
    await markChapterComplete(userId, topicId);
  }

  return { success, result };
}

/**
 * DB: Mark a chapter complete. Only allowed once APPLY is unlocked, and for local
 * chapters with milestones, once all milestones have passed and a >= 50-char
 * postmortem reflection has been recorded via /api/apply/result.
 */
export async function markChapterComplete(userId: string, topicId: string) {
  const chapter = getChapterById(topicId);
  if (chapter && !chapter.apply) {
    throw new NoApplyStageError("This chapter has no Apply stage");
  }

  const progress = await getTopicProgress(userId, topicId);
  if (!isUnlockAllEnabled() && progress.highestStage !== StageType.APPLY) {
    throw new StageLockedError("A chapter can only be completed after passing the quiz.");
  }
  if (progress.completedAt) return progress;

  const requiredMilestones = (chapter?.apply?.milestones as Array<{ id: string }> | undefined)
    ?.map((m) => m.id)
    .filter((id) => id.length > 0) ?? [];

  if (requiredMilestones.length > 0) {
    const submissions = await prisma.submission.findMany({
      where: {
        userId,
        topicId,
        stage: StageType.APPLY,
      },
      orderBy: { createdAt: "desc" },
      select: { content: true },
    });

    let satisfied = false;
    let failureReason = "Complete all Apply milestones and submit a reflection (at least 50 characters) first.";

    for (const row of submissions) {
      try {
        const parsed = JSON.parse(row.content) as {
          kind?: string;
          milestoneResults?: Record<string, boolean>;
          reflection?: string;
        };
        if (parsed.kind !== "apply-result") continue;

        const results = parsed.milestoneResults ?? {};
        const missingMilestones = requiredMilestones.filter((id) => results[id] !== true);
        const reflectionLen = typeof parsed.reflection === "string" ? parsed.reflection.trim().length : 0;

        if (missingMilestones.length === 0 && reflectionLen >= 50) {
          satisfied = true;
          break;
        }
        if (missingMilestones.length > 0) {
          failureReason = `Apply milestones not yet passed: ${missingMilestones.join(", ")}`;
        } else {
          failureReason = "Postmortem reflection must be at least 50 characters.";
        }
        break;
      } catch {
        // Ignore non-JSON apply rows
      }
    }

    if (!satisfied) {
      throw new StageLockedError(failureReason);
    }
  }

  return prisma.progress.update({
    where: { userId_chapterId: { userId, chapterId: topicId } },
    data: { completedAt: new Date() },
  });
}
