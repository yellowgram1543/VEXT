'use client';

import React, { createContext, useContext, useMemo } from 'react';

export interface GlossaryEntry {
  term: string;
  definition: string;
  latex?: string;
}

const GlossaryContext = createContext<Map<string, GlossaryEntry>>(new Map());

export function GlossaryProvider({
  terms = [],
  fallbackTerms = [],
  children,
}: {
  terms?: GlossaryEntry[];
  fallbackTerms?: GlossaryEntry[];
  children: React.ReactNode;
}) {
  const map = useMemo(() => {
    const m = new Map<string, GlossaryEntry>();
    for (const entry of fallbackTerms) {
      if (entry?.term) {
        const key = entry.term.toLowerCase().trim();
        if (!m.has(key)) m.set(key, entry);
      }
    }
    for (const entry of terms) {
      if (entry?.term) {
        m.set(entry.term.toLowerCase().trim(), entry);
      }
    }
    return m;
  }, [terms, fallbackTerms]);

  return <GlossaryContext.Provider value={map}>{children}</GlossaryContext.Provider>;
}

export function useGlossaryLookup(term: string): GlossaryEntry | undefined {
  const map = useContext(GlossaryContext);
  return map.get(term.toLowerCase().trim());
}
