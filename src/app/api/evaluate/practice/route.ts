import { NextResponse } from "next/server";
import { evaluatePractice } from "@/lib/learning-engine";
import { getCurrentUserId } from "@/lib/auth";
import { getMathPracticeAnswer } from "@/lib/chapter-source";
import { errorResponse } from "@/lib/api-errors";

/**
 * POST { topicId, questionId, submission } -> checks a math practice answer
 * against the server's copy of the content. Code exercises currently run in
 * the browser (Pyodide), so they are not graded here yet.
 */
export async function POST(req: Request) {
  try {
    const { topicId, questionId, submission } = await req.json();

    if (!topicId || !questionId || !submission) {
      return NextResponse.json({ error: "Missing required fields" }, { status: 400 });
    }

    const expected = getMathPracticeAnswer(topicId, questionId);
    if (expected === null) {
      return NextResponse.json({ error: "Question not found" }, { status: 404 });
    }

    const userId = await getCurrentUserId();
    const result = await evaluatePractice(userId, topicId, "math", submission, expected);

    return NextResponse.json({ success: result.success, result: result.result });
  } catch (error) {
    return errorResponse("PRACTICE_API_ERROR", error);
  }
}
