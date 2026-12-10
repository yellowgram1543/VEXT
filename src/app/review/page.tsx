import Link from 'next/link';
import { ArrowLeft, CalendarClock } from 'lucide-react';
import { getCurrentUserId } from '@/lib/auth';
import { getDueReviewItems } from '@/lib/review-queue';
import ReviewSession from '@/components/ReviewSession';

export const dynamic = 'force-dynamic';

export default async function ReviewPage() {
  const userId = await getCurrentUserId();
  const items = await getDueReviewItems(userId);

  return (
    <main className="min-h-screen bg-background py-10 px-4 sm:px-6 lg:px-8">
      <div className="max-w-3xl mx-auto space-y-8">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="space-y-1">
            <div className="flex items-center gap-2 text-xs font-black uppercase tracking-widest text-[#7B287D]">
              <CalendarClock className="w-4 h-4" /> Spaced Repetition Queue
            </div>
            <h1 className="text-3xl sm:text-4xl font-heading font-black text-brand-dark uppercase tracking-tight">
              Daily Review
            </h1>
          </div>
          <Link
            href="/"
            className="px-4 py-2 bg-white border-2 border-brand-dark rounded-neo text-xs font-black uppercase flex items-center gap-1.5 shadow-[3px_3px_0px_0px_#330C2F]"
          >
            <ArrowLeft className="w-3.5 h-3.5" /> Dashboard
          </Link>
        </div>

        <ReviewSession initialItems={items} />
      </div>
    </main>
  );
}
