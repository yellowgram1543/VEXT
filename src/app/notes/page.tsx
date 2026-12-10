import Link from 'next/link';
import { ArrowLeft, StickyNote, ChevronRight } from 'lucide-react';
import { prisma } from '@/lib/prisma';
import { getCurrentUserId } from '@/lib/auth';
import { getChapterById } from '@/lib/content-loader';
import RichText from '@/components/RichText';

export const dynamic = 'force-dynamic';

export default async function NotesPage() {
  const userId = await getCurrentUserId();
  const rows = await prisma.note.findMany({
    where: { userId },
    orderBy: { updatedAt: 'desc' },
  });

  const notes = rows
    .filter((n) => n.content.trim().length > 0)
    .map((n) => {
      const ch = getChapterById(n.chapterId);
      return {
        id: n.id,
        chapterId: n.chapterId,
        title: ch?.title ?? n.chapterId,
        slug: ch?.slug.current ?? null,
        content: n.content,
        updatedAt: n.updatedAt,
      };
    });

  return (
    <main className="min-h-screen bg-background py-10 px-4 sm:px-6 lg:px-8">
      <div className="max-w-4xl mx-auto space-y-8">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="space-y-1">
            <div className="flex items-center gap-2 text-xs font-black uppercase tracking-widest text-[#7B287D]">
              <StickyNote className="w-4 h-4" /> Study Notebook
            </div>
            <h1 className="text-3xl sm:text-4xl font-heading font-black text-brand-dark uppercase tracking-tight">
              Your Notes
            </h1>
          </div>
          <Link
            href="/"
            className="px-4 py-2 bg-white border-2 border-brand-dark rounded-neo text-xs font-black uppercase flex items-center gap-1.5 shadow-[3px_3px_0px_0px_#330C2F]"
          >
            <ArrowLeft className="w-3.5 h-3.5" /> Dashboard
          </Link>
        </div>

        {notes.length === 0 ? (
          <div className="bg-white border-3 border-brand-dark rounded-neo p-10 text-center shadow-[6px_6px_0px_0px_#330C2F] space-y-3">
            <p className="text-lg font-black text-brand-dark">No saved notes yet</p>
            <p className="text-sm text-slate-600">
              Open the <strong>Notes</strong> drawer on any chapter page to jot down formulas,
              intuitions, and reminders.
            </p>
          </div>
        ) : (
          <div className="space-y-5">
            {notes.map((n) => (
              <div
                key={n.id}
                className="bg-white border-3 border-brand-dark rounded-neo p-6 shadow-[6px_6px_0px_0px_#330C2F] space-y-3"
              >
                <div className="flex flex-wrap items-center justify-between gap-2 pb-2 border-b-2 border-brand-dark/15">
                  <h2 className="font-heading font-black text-lg text-brand-dark">{n.title}</h2>
                  {n.slug && (
                    <Link
                      href={`/chapters/${n.slug}`}
                      className="text-xs font-black uppercase text-[#7B287D] hover:underline flex items-center gap-1"
                    >
                      Open Chapter <ChevronRight className="w-3.5 h-3.5" />
                    </Link>
                  )}
                </div>
                <div className="text-sm text-brand-dark/85">
                  <RichText text={n.content} />
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </main>
  );
}
