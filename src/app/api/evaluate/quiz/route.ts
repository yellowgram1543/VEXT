import { NextResponse } from "next/server";
import { StageType } from "@prisma/client";
import { submitQuiz } from "@/lib/learning-engine";
import { getCurrentUserId } from "@/lib/auth";
import { chapterHasApply, getQuizQuestionsForChapter } from "@/lib/chapter-source";
import { unshuffleQuizAnswers } from "@/lib/quiz-ordering";
import { errorResponse } from "@/lib/api-errors";

/** POST { topicId, answers } -> graded on the server. */
export async function POST(req: Request) {
  try {
    const { topicId, answers } = await req.json();

    if (!topicId || !answers || typeof answers !== "object") {
      return NextResponse.json({ error: "Missing required fields" }, { status: 400 });
    }

    const questions = await getQuizQuestionsForChapter(topicId);
    if (!questions) {
      return NextResponse.json({ error: "Chapter not found" }, { status: 404 });
    }

    const userId = await getCurrentUserId();
    const hasApply = chapterHasApply(topicId);
    const normalizedAnswers = unshuffleQuizAnswers(questions, answers, topicId);
    const result = await submitQuiz(userId, topicId, questions, normalizedAnswers, hasApply);

    return NextResponse.json({
      passed: result.passed,
      score: result.score,
      breakdown: result.breakdown,
      chapterCompleted: result.chapterCompleted,
      nextStage: result.passed ? (hasApply ? StageType.APPLY : StageType.TEST) : StageType.TEST,
    });
  } catch (error) {
    return errorResponse("QUIZ_API_ERROR", error);
  }
}
