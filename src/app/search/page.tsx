import Link from 'next/link';
import { ArrowLeft, Search } from 'lucide-react';
import { buildSearchDocuments } from '@/lib/search-index';
import SearchClient from '@/components/SearchClient';

export default function SearchPage() {
  const documents = buildSearchDocuments();

  return (
    <main className="min-h-screen bg-background py-10 px-4 sm:px-6 lg:px-8">
      <div className="max-w-4xl mx-auto space-y-8">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="space-y-1">
            <div className="flex items-center gap-2 text-xs font-black uppercase tracking-widest text-[#7B287D]">
              <Search className="w-4 h-4" /> Curriculum Index ({documents.length} items)
            </div>
            <h1 className="text-3xl sm:text-4xl font-heading font-black text-brand-dark uppercase tracking-tight">
              Search
            </h1>
          </div>
          <Link
            href="/"
            className="px-4 py-2 bg-white border-2 border-brand-dark rounded-neo text-xs font-black uppercase flex items-center gap-1.5 shadow-[3px_3px_0px_0px_#330C2F]"
          >
            <ArrowLeft className="w-3.5 h-3.5" /> Dashboard
          </Link>
        </div>

        <SearchClient documents={documents} />
      </div>
    </main>
  );
}
