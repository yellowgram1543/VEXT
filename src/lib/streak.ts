import { prisma } from './prisma';

/**
 * Default timezone used for computing daily learning streaks.
 * Kept in one constant so it can be replaced with a per-user preference later.
 */
export const DEFAULT_STREAK_TIMEZONE = 'Asia/Kolkata';

const MS_PER_DAY = 86_400_000;

export function toLocalDateKey(
  date: Date,
  timeZone: string = DEFAULT_STREAK_TIMEZONE
): string {
  return new Intl.DateTimeFormat('en-CA', {
    timeZone,
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
  }).format(date);
}

function previousDateKey(dateKey: string): string {
  const [y, m, d] = dateKey.split('-').map(Number);
  const utcPrev = new Date(Date.UTC(y, m - 1, d) - MS_PER_DAY);
  return utcPrev.toISOString().slice(0, 10);
}

/**
 * Counts consecutive calendar days (in `timeZone`), ending today or yesterday,
 * that contain at least one timestamp.
 */
export function computeStreakFromDates(
  dates: Date[],
  now: Date = new Date(),
  timeZone: string = DEFAULT_STREAK_TIMEZONE
): number {
  if (dates.length === 0) return 0;

  const activeDays = new Set(dates.map((d) => toLocalDateKey(d, timeZone)));
  const todayKey = toLocalDateKey(now, timeZone);
  const yesterdayKey = previousDateKey(todayKey);

  let cursor: string;
  if (activeDays.has(todayKey)) {
    cursor = todayKey;
  } else if (activeDays.has(yesterdayKey)) {
    cursor = yesterdayKey;
  } else {
    return 0;
  }

  let streak = 0;
  while (activeDays.has(cursor)) {
    streak += 1;
    cursor = previousDateKey(cursor);
  }
  return streak;
}

/**
 * Server-only helper: computes the user's daily streak across Submissions and QuizAttempts.
 */
export async function getUserStreak(
  userId: string,
  now: Date = new Date(),
  timeZone: string = DEFAULT_STREAK_TIMEZONE
): Promise<number> {
  const [submissions, attempts] = await Promise.all([
    prisma.submission.findMany({
      where: { userId },
      select: { createdAt: true },
    }),
    prisma.quizAttempt.findMany({
      where: { userId },
      select: { createdAt: true },
    }),
  ]);

  const allDates = [
    ...submissions.map((s) => s.createdAt),
    ...attempts.map((a) => a.createdAt),
  ];
  return computeStreakFromDates(allDates, now, timeZone);
}
