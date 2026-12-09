import Link from 'next/link';
import { FileQuestion, ArrowLeft } from 'lucide-react';

export default function ChapterNotFound() {
  return (
    <main className="min-h-screen bg-background flex items-center justify-center p-6">
      <div className="max-w-lg w-full bg-white border-3 border-brand-dark rounded-neo p-10 text-center shadow-[12px_12px_0px_0px_#330C2F] space-y-6">
        <div className="w-16 h-16 mx-auto rounded-full bg-[#FFC8DD] border-3 border-brand-dark flex items-center justify-center">
          <FileQuestion className="w-8 h-8 text-brand-dark" />
        </div>
        <div className="space-y-2">
          <p className="text-[10px] font-black uppercase tracking-[0.25em] text-brand-dark/40">
            404 — Not Found
          </p>
          <h1 className="text-3xl font-heading font-black uppercase tracking-tight text-brand-dark">
            Chapter not found
          </h1>
          <p className="text-sm font-bold text-brand-dark/70">
            We couldn&apos;t find a chapter at that URL. It may have been moved or does not exist
            yet.
          </p>
        </div>
        <div className="pt-2">
          <Link
            href="/"
            className="inline-flex items-center gap-2 px-6 py-3 bg-[#7B287D] text-white border-3 border-brand-dark rounded-neo font-heading font-black uppercase text-xs tracking-widest shadow-[4px_4px_0px_0px_#330C2F] hover:translate-x-0.5 hover:translate-y-0.5 hover:shadow-none transition-all"
          >
            <ArrowLeft className="w-4 h-4" /> Return Home
          </Link>
        </div>
      </div>
    </main>
  );
}
