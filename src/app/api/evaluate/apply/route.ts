import { NextResponse } from "next/server";
import { evaluateApply } from "@/lib/learning-engine";
import { isServerPythonEnabled } from "@/lib/evaluators/python";
import { getCurrentUserId } from "@/lib/auth";
import { errorResponse } from "@/lib/api-errors";

export async function POST(req: Request) {
  if (!isServerPythonEnabled()) {
    return NextResponse.json(
      { error: "Server-side Python is disabled. Apply code runs in the browser via Pyodide." },
      { status: 501 }
    );
  }

  try {
    const { topicId, submission } = await req.json();

    if (!topicId || !submission) {
      return NextResponse.json({ error: "Missing required fields" }, { status: 400 });
    }

    const userId = await getCurrentUserId();
    const result = await evaluateApply(userId, topicId, submission);

    return NextResponse.json({
      success: result.success,
      result: result.result,
      completed: result.success,
    });
  } catch (error) {
    return errorResponse("APPLY_API_ERROR", error);
  }
}
