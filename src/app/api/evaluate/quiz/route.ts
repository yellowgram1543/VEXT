import { NextResponse } from "next/server";
import { StageType } from "@prisma/client";
import { submitQuiz } from "@/lib/learning-engine";
import { getCurrentUserId } from "@/lib/auth";
import { getQuizQuestionsForChapter } from "@/lib/chapter-source";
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
    const result = await submitQuiz(userId, topicId, questions, answers);

    return NextResponse.json({
      passed: result.passed,
      score: result.score,
      breakdown: result.breakdown,
      nextStage: result.passed ? StageType.APPLY : StageType.TEST,
    });
  } catch (error) {
    return errorResponse("QUIZ_API_ERROR", error);
  }
}
