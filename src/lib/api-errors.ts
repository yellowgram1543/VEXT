import { NextResponse } from "next/server";
import { StageLockedError } from "@/lib/learning-engine";

/** Turns engine errors into HTTP responses: locked stages are 403, the rest 500. */
export function errorResponse(tag: string, error: unknown) {
  if (error instanceof StageLockedError) {
    return NextResponse.json({ error: error.message }, { status: 403 });
  }
  console.error(`[${tag}]`, error);
  return NextResponse.json({ error: "Internal server error" }, { status: 500 });
}
